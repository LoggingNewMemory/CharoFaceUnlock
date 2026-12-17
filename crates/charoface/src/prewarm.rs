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
//! Uses a synchronized `Mutex<PrewarmState> + Condvar` handoff so if a PAM authentication
//! request arrives while `/dev/video0` is mid-prewarm, `authenticate()` waits briefly on
//! the condvar and claims the exact warmed handle instead of racing on `/dev/video0` (`EBUSY`).
//! Enforces a strict short TTL (default 4 s) with automatic handle drop so the webcam LED
//! never stays on when nobody unlocks.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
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

/// Maximum time `authenticate()` waits for an in-flight pre-warm to finish opening `/dev/video0`.
const MAX_WAIT_FOR_INFLIGHT_PREWARM: Duration = Duration::from_millis(1500);

struct WarmedCamera {
    camera: V4lCamera,
    warmed_at: Instant,
    dark_skipped: usize,
}

enum PrewarmState {
    Idle,
    Warming,
    Ready(WarmedCamera),
}

/// RAII guard preventing new pre-warm triggers from contending with an active PAM auth request.
pub struct AuthActiveGuard {
    flag: Arc<AtomicBool>,
}

impl Drop for AuthActiveGuard {
    fn drop(&mut self) {
        self.flag.store(false, Ordering::SeqCst);
    }
}

/// Shared, race-free, TTL-bounded pre-warmed camera slot owned by `charoface`.
pub struct CameraPrewarmer {
    device: PathBuf,
    min_luminance: f32,
    ttl: Duration,
    state: Arc<(Mutex<PrewarmState>, Condvar)>,
    auth_active: Arc<AtomicBool>,
}

impl CameraPrewarmer {
    pub fn new(device: PathBuf, min_luminance: f32, ttl: Duration) -> Arc<Self> {
        Arc::new(Self {
            device,
            min_luminance,
            ttl,
            state: Arc::new((Mutex::new(PrewarmState::Idle), Condvar::new())),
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

    /// Claims a fresh pre-warmed [`V4lCamera`] if ready, or waits cleanly for an in-flight
    /// pre-warm to finish opening `/dev/video0` so concurrent opens never collide (`EBUSY`).
    ///
    /// Returns `(camera, dark_frames_flushed_during_prewarm)`.
    pub fn take_or_wait(&self, poll_timeout: Duration) -> Option<(V4lCamera, usize)> {
        let (lock, cvar) = &*self.state;
        let mut guard = lock.lock().ok()?;

        // If a pre-warm is currently opening /dev/video0, wait for it to finish instead of
        // racing on the same V4L2 device node and hitting EBUSY.
        if matches!(*guard, PrewarmState::Warming) {
            debug!("PAM auth arrived mid-prewarm; waiting for in-flight V4L2 camera handoff");
            let (next_guard, _) = cvar
                .wait_timeout_while(guard, MAX_WAIT_FOR_INFLIGHT_PREWARM, |s| {
                    matches!(*s, PrewarmState::Warming)
                })
                .ok()?;
            guard = next_guard;
        }

        let current = std::mem::replace(&mut *guard, PrewarmState::Idle);
        match current {
            PrewarmState::Ready(mut warmed) => {
                let age = warmed.warmed_at.elapsed();
                if age > self.ttl {
                    debug!("Discarded expired pre-warmed camera handle");
                    return None;
                }
                warmed.camera.set_timeout(poll_timeout);
                // If the pre-warmed handle sat in the slot for >200 ms while the lock screen
                // loaded, drain 2 already-queued stale MMAP frames (~1 ms) so auth starts live.
                if age > Duration::from_millis(200) {
                    let _ = warmed.camera.warmup(2);
                }
                Some((warmed.camera, warmed.dark_skipped))
            }
            PrewarmState::Warming => {
                // Timed out waiting; restore Warming so the worker still cleans up properly.
                *guard = PrewarmState::Warming;
                None
            }
            PrewarmState::Idle => None,
        }
    }

    /// Drops any unclaimed pre-warmed camera immediately (e.g. during daemon shutdown).
    pub fn clear(&self) {
        let (lock, cvar) = &*self.state;
        if let Ok(mut guard) = lock.lock()
            && matches!(*guard, PrewarmState::Ready(_))
        {
            *guard = PrewarmState::Idle;
            cvar.notify_all();
        }
    }

    /// Triggers an asynchronous non-blocking pre-warm of `/dev/video*` on the Tokio runtime.
    pub fn trigger(self: &Arc<Self>, reason: &'static str) {
        if self.auth_active.load(Ordering::SeqCst) {
            debug!(reason, "Skipping camera pre-warm: auth already active");
            return;
        }

        {
            let (lock, _) = &*self.state;
            let Ok(mut guard) = lock.lock() else {
                return;
            };
            match *guard {
                PrewarmState::Warming => {
                    debug!(reason, "Skipping camera pre-warm: open already in progress");
                    return;
                }
                PrewarmState::Ready(ref existing) if existing.warmed_at.elapsed() < self.ttl => {
                    debug!(reason, "Skipping camera pre-warm: camera already warm");
                    return;
                }
                _ => {
                    *guard = PrewarmState::Warming;
                }
            }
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

            let (lock, cvar) = &*this.state;
            match res {
                Ok(Ok((cam, dark_skipped))) => {
                    let warmed_at = Instant::now();
                    if let Ok(mut guard) = lock.lock() {
                        // Even if auth_active became true while opening, publish Ready and notify
                        // the waiting authenticate() call so it claims this handle cleanly!
                        *guard = PrewarmState::Ready(WarmedCamera {
                            camera: cam,
                            warmed_at,
                            dark_skipped,
                        });
                        cvar.notify_all();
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
                        let (rlock, _) = &*reaper.state;
                        if let Ok(mut guard) = rlock.lock()
                            && matches!(
                                *guard,
                                PrewarmState::Ready(ref w) if w.warmed_at == warmed_at
                            )
                        {
                            *guard = PrewarmState::Idle;
                            debug!(
                                reason,
                                "Released unclaimed pre-warmed V4L2 camera after TTL"
                            );
                        }
                    });
                }
                Ok(Err(err)) => {
                    if let Ok(mut guard) = lock.lock() {
                        *guard = PrewarmState::Idle;
                        cvar.notify_all();
                    }
                    debug!(reason, error = %err, "Camera pre-warm skipped (device busy or unavailable)");
                }
                Err(err) => {
                    if let Ok(mut guard) = lock.lock() {
                        *guard = PrewarmState::Idle;
                        cvar.notify_all();
                    }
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
        "type='signal',sender='org.freedesktop.DBus.Properties',member='PropertiesChanged',arg0='org.freedesktop.login1.Session'",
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

    #[test]
    fn take_or_wait_blocks_until_inflight_warming_completes_without_ebusy_race() {
        let pw = CameraPrewarmer::new(PathBuf::from("/dev/video0"), 40.0, DEFAULT_PREWARM_TTL);
        {
            let (lock, _) = &*pw.state;
            *lock.lock().unwrap() = PrewarmState::Warming;
        }

        let pw_worker = Arc::clone(&pw);
        let worker = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(60));
            let (lock, cvar) = &*pw_worker.state;
            *lock.lock().unwrap() = PrewarmState::Idle;
            cvar.notify_all();
        });

        let start = Instant::now();
        let res = pw.take_or_wait(Duration::from_millis(500));
        assert!(res.is_none());
        assert!(
            start.elapsed() >= Duration::from_millis(50),
            "take_or_wait must wait for in-flight Warming to finish instead of immediately racing"
        );
        worker.join().unwrap();
    }
}
