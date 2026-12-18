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

mod app;
mod camera_preview;
mod lock_watcher;
mod preferences;
mod system;
mod theme;
mod views;

use std::sync::Arc;

use eframe::egui;

use crate::app::CharoGuiApp;
use crate::system::LinuxSystemBackend;
use crate::theme::load_window_icon;

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("Charo Face Unlock")
        .with_app_id("charofaceunlock")
        .with_inner_size([980.0, 600.0])
        .with_min_inner_size([680.0, 480.0]);
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }

    let options = eframe::NativeOptions {
        viewport,
        ..Default::default()
    };

    let backend = Arc::new(LinuxSystemBackend::new());
    eframe::run_native(
        "Charo Face Unlock",
        options,
        Box::new(move |cc| Ok(Box::new(CharoGuiApp::new(cc, backend)))),
    )
}
