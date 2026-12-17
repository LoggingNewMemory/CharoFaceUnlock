// CharoFaceUnlock - Rust based Face Unlock for Linux
// Copyright (C) 2026 Kana Wesley Yamada
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

//! Event-driven V4L2 camera pre-warmer triggered by `systemd-logind` D-Bus signals
//! (`LockedHint=true`, `Session.Lock`, `IdleHint=false`, `PrepareForSleep(false)`).
//!
//! Pre-opens `/dev/video0` and flushes cold dark sensor frames in parallel with the lock
//! screen UI startup so PAM authentication can claim an already-bright camera in ~0 ms.
//! Enforces a strict short TTL (default 4 s) with automatic handle drop so the webcam LED
//! never stays on when nobody unlocks.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use faceunlock_vision::{CameraConfig, V4lCamera};
use tracing::{debug, info, warn};
use zbus::fdo::DBusProxy;
use zbus::zvariant::OwnedValue;
use zbus::{Connection, MatchRule, MessageStream};

/// Maximum time a pre-warmed camera handle may sit unclaimed before being dropped automatically.
pub const DEFAULT_PREWARM_TTL: Duration = Duration::from_secs(4);

/// Maximum cold-start dark frames flushed during pre-warming.
const PREWARM_MAX_DARK_FRAMES: usize = 4;

struct WarmedCamera {
    camera: V4lCamera,
    warmed_at: Instant,
    dark_skipped: usize,
}

/// RAII guard preventing pre-warm triggers from contending with an active PAM auth request.
pub struct AuthActiveGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for AuthActiveGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

/// Shared, TTL-bounded pre-warmed camera slot owned by `charoface`.
pub struct CameraPrewarmer {
    device: PathBuf,
    min_luminance: f32,
    ttl: Duration,
    slot: Arc<Mutex<Option<WarmedCamera>>>,
    warming: Arc<AtomicBool>,
    auth_active: Arc<AtomicBool>,
}

impl CameraPrewarmer {
    pub fn new(device: PathBuf, min_luminance: f32, ttl: Duration) -> Arc<Self> {
        Arc::new(Self {
            device,
            min_luminance,
            ttl,
            slot: Arc::new(Mutex::new(None)),
            warming: Arc::new(AtomicBool::new(false)),
            auth_active: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Marks an authentication attempt as active for the lifetime of the returned guard.
    pub fn mark_auth_active(&self) -> AuthActiveGuard {
        self.auth_active.store(true, Ordering::SeqCst);
        AuthActiveGuard {
            flag: Arc::clone(&self.auth_active),
        }
    }

    /// Claims a fresh pre-warmed [`V4lCamera`] if one is available and within TTL.
    ///
    /// Returns `(camera, dark_frames_flushed_during_prewarm)`.
    pub fn take_warmed(&self, poll_timeout: Duration) -> Option<(V4lCamera, usize)> {
        let mut guard = self.slot.lock().ok()?;
        let mut warmed = guard.take()?;
        if warmed.warmed_at.elapsed() > self.ttl {
            debug!("Discarded expired pre-warmed camera handle");
            return None;
        }
        warmed.camera.set_timeout(poll_timeout);
        Some((warmed.camera, warmed.dark_skipped))
    }

    /// Drops any unclaimed pre-warmed camera immediately (e.g. during daemon shutdown).
    pub fn clear(&self) {
        if let Ok(mut guard) = self.slot.lock() {
            let _ = guard.take();
        }
    }

    /// Triggers an asynchronous non-blocking pre-warm of `/dev/video*` on the Tokio runtime.
    pub fn trigger(self: &Arc<Self>, reason: &'static str) {
        if self.auth_active.load(Ordering::SeqCst) {
            debug!(reason, "Skipping camera pre-warm: auth already active");
            return;
        }
        if let Ok(guard) = self.slot.lock()
            && let Some(ref existing) = *guard
            && existing.warmed_at.elapsed() < self.ttl
        {
            debug!(reason, "Skipping camera pre-warm: camera already warm");
            return;
        }
        if self.warming.swap(true, Ordering::SeqCst) {
            debug!(reason, "Skipping camera pre-warm: open already in progress");
            return;
        }

        let this = Arc::clone(self);
        tokio::spawn(async move {
            let open_this = Arc::clone(&this);
            let started = Instant::now();
            let res = tokio::task::spawn_blocking(move || {
                let cfg = CameraConfig::default()
                    .with_device(&open_this.device)
                    .with_warmup_frames(0)
                    .with_timeout(Some(Duration::from_millis(800)));
                let mut cam = V4lCamera::open(&cfg)?;
                let skipped = cam
                    .warmup_until_bright(open_this.min_luminance, PREWARM_MAX_DARK_FRAMES)
                    .unwrap_or(0);
                Ok::<(V4lCamera, usize), faceunlock_vision::VisionError>((cam, skipped))
            })
            .await;

            this.warming.store(false, Ordering::SeqCst);

            match res {
                Ok(Ok((cam, dark_skipped))) => {
                    if this.auth_active.load(Ordering::SeqCst) {
                        debug!(
                            reason,
                            "Auth started while pre-warming; releasing pre-warm handle"
                        );
                        return;
                    }
                    let warmed_at = Instant::now();
                    if let Ok(mut guard) = this.slot.lock() {
                        *guard = Some(WarmedCamera {
                            camera: cam,
                            warmed_at,
                            dark_skipped,
                        });
                    }
                    info!(
                        reason,
                        prewarm_ms = started.elapsed().as_millis(),
                        dark_skipped,
                        ttl_ms = this.ttl.as_millis(),
                        "Pre-warmed V4L2 camera ahead of PAM prompt"
                    );

                    // Strict TTL reaper: drop the camera handle automatically if unclaimed.
                    let reaper = Arc::clone(&this);
                    tokio::spawn(async move {
                        tokio::time::sleep(reaper.ttl).await;
                        if let Ok(mut guard) = reaper.slot.lock()
                            && guard.as_ref().is_some_and(|w| w.warmed_at == warmed_at)
                        {
                            guard.take();
                            debug!(
                                reason,
                                "Released unclaimed pre-warmed V4L2 camera after TTL"
                            );
                        }
                    });
                }
                Ok(Err(err)) => {
                    debug!(reason, error = %err, "Camera pre-warm skipped (device busy or unavailable)");
                }
                Err(err) => {
                    debug!(reason, error = %err, "Camera pre-warm worker join error");
                }
            }
        });
    }
}

/// Spawns a background Tokio task subscribed to `systemd-logind` System D-Bus signals
/// to pre-warm `/dev/video*` right when the screen locks or wakes from idle/sleep.
pub fn spawn_dbus_prewarmer(prewarmer: Arc<CameraPrewarmer>) {
    tokio::spawn(async move {
        if let Err(err) = run_dbus_listener(prewarmer).await {
            warn!(error = %err, "D-Bus camera pre-warmer unavailable; falling back to on-demand camera open");
        }
    });
}

async fn run_dbus_listener(prewarmer: Arc<CameraPrewarmer>) -> Result<(), zbus::Error> {
    let conn = Connection::system().await?;
    let dbus = DBusProxy::new(&conn).await?;

    let rules = [
        "type='signal',sender='org.freedesktop.login1',interface='org.freedesktop.login1.Manager',member='PrepareForSleep'",
        "type='signal',sender='org.freedesktop.login1',interface='org.freedesktop.login1.Session',member='Lock'",
        "type='signal',sender='org.freedesktop.login1',interface='org.freedesktop.DBus.Properties',member='PropertiesChanged',arg0='org.freedesktop.login1.Session'",
    ];

    for rule_str in rules {
        let rule = MatchRule::try_from(rule_str)?;
        dbus.add_match_rule(rule).await?;
    }

    info!(
        device = %prewarmer.device.display(),
        ttl_secs = prewarmer.ttl.as_secs(),
        "D-Bus camera pre-warmer listening on org.freedesktop.login1"
    );

    let mut stream = MessageStream::from(&conn);
    while let Some(msg_res) = futures_next(&mut stream).await {
        let Ok(msg) = msg_res else {
            continue;
        };
        let header = msg.header();
        let iface = header.interface().map(|i| i.as_str());
        let member = header.member().map(|m| m.as_str());

        match (iface, member) {
            (Some("org.freedesktop.login1.Manager"), Some("PrepareForSleep")) => {
                if let Ok(going_to_sleep) = msg.body().deserialize::<bool>()
                    && !going_to_sleep
                {
                    prewarmer.trigger("logind:PrepareForSleep(wake)");
                }
            }
            (Some("org.freedesktop.login1.Session"), Some("Lock")) => {
                prewarmer.trigger("logind:Session.Lock");
            }
            (Some("org.freedesktop.DBus.Properties"), Some("PropertiesChanged")) => {
                if let Ok((prop_iface, changed, _invalidated)) =
                    msg.body()
                        .deserialize::<(String, HashMap<String, OwnedValue>, Vec<String>)>()
                    && prop_iface == "org.freedesktop.login1.Session"
                {
                    if let Some(val) = changed.get("LockedHint")
                        && bool::try_from(val).ok() == Some(true)
                    {
                        prewarmer.trigger("logind:LockedHint=true");
                    } else if let Some(val) = changed.get("IdleHint")
                        && bool::try_from(val).ok() == Some(false)
                    {
                        prewarmer.trigger("logind:IdleHint=false");
                    }
                }
            }
            _ => {}
        }
    }

    Ok(())
}

/// Minimal `Stream::poll_next` adapter avoiding an extra `futures-util` dependency.
async fn futures_next(stream: &mut MessageStream) -> Option<Result<zbus::Message, zbus::Error>> {
    use std::pin::Pin;
    use std::task::Poll;

    std::future::poll_fn(|cx| {
        let pinned = Pin::new(&mut *stream);
        match zbus::export::futures_core::Stream::poll_next(pinned, cx) {
            Poll::Ready(item) => Poll::Ready(item),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_active_guard_toggles_flag_cleanly() {
        let pw = CameraPrewarmer::new(PathBuf::from("/dev/video0"), 40.0, DEFAULT_PREWARM_TTL);
        assert!(!pw.auth_active.load(Ordering::SeqCst));
        {
            let _guard = pw.mark_auth_active();
            assert!(pw.auth_active.load(Ordering::SeqCst));
        }
        assert!(!pw.auth_active.load(Ordering::SeqCst));
    }
}
