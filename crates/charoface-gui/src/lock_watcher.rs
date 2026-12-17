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

//! Session D-Bus screen-lock watcher for `charoface-gui`.
//!
//! Subscribes to `org.freedesktop.ScreenSaver.ActiveChanged(bool)` so that if Live Preview
//! is running when the user locks their screen (`Meta+L`), `/dev/video*` is released
//! immediately from this background thread (even while Wayland pauses GUI frame callbacks)
//! and automatically resumed once the screen unlocks.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::thread;

use eframe::egui;
use zbus::MatchRule;
use zbus::blocking::fdo::DBusProxy;
use zbus::blocking::{Connection, MessageIterator};

use crate::system::ActionResult;

/// Spawns a daemon thread listening for `org.freedesktop.ScreenSaver.ActiveChanged(bool)`.
pub fn spawn_screen_lock_watcher(
    camera_running: Arc<AtomicBool>,
    preview_mode_active: Arc<AtomicBool>,
    paused_for_lock: Arc<AtomicBool>,
    tx: Sender<ActionResult>,
    ctx: egui::Context,
) {
    let _ = thread::Builder::new()
        .name("charoface-gui-lock-watcher".into())
        .spawn(move || {
            let _ = run_watcher(
                camera_running,
                preview_mode_active,
                paused_for_lock,
                tx,
                ctx,
            );
        });
}

fn run_watcher(
    camera_running: Arc<AtomicBool>,
    preview_mode_active: Arc<AtomicBool>,
    paused_for_lock: Arc<AtomicBool>,
    tx: Sender<ActionResult>,
    ctx: egui::Context,
) -> Result<(), zbus::Error> {
    let conn = Connection::session()?;
    let dbus = DBusProxy::new(&conn)?;
    let rule = MatchRule::try_from(
        "type='signal',interface='org.freedesktop.ScreenSaver',member='ActiveChanged'",
    )?;
    dbus.add_match_rule(rule)?;

    for msg_res in MessageIterator::from(&conn) {
        let Ok(msg) = msg_res else {
            continue;
        };
        let header = msg.header();
        if header.interface().map(|i| i.as_str()) == Some("org.freedesktop.ScreenSaver")
            && header.member().map(|m| m.as_str()) == Some("ActiveChanged")
            && let Ok(locked) = msg.body().deserialize::<bool>()
        {
            if locked {
                // Immediately release /dev/video* from this background thread so `charoface`
                // can open the camera even while Wayland suspends our GUI repaints.
                if camera_running.load(Ordering::SeqCst) {
                    let was_preview = preview_mode_active.load(Ordering::SeqCst);
                    camera_running.store(false, Ordering::SeqCst);
                    preview_mode_active.store(false, Ordering::SeqCst);
                    if was_preview {
                        paused_for_lock.store(true, Ordering::SeqCst);
                    }
                }
            }
            let _ = tx.send(ActionResult::ScreenLockChanged(locked));
            ctx.request_repaint();
        }
    }

    Ok(())
}
