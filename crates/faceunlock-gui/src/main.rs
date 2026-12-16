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
mod system;
mod theme;
mod views;

use std::sync::Arc;

use eframe::egui;

use crate::app::CharoGuiApp;
use crate::system::LinuxSystemBackend;

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("CharoFaceUnlock")
            .with_inner_size([1180.0, 720.0])
            .with_min_inner_size([920.0, 560.0]),
        ..Default::default()
    };

    let backend = Arc::new(LinuxSystemBackend::new());
    eframe::run_native(
        "CharoFaceUnlock",
        options,
        Box::new(move |cc| Ok(Box::new(CharoGuiApp::new(cc, backend)))),
    )
}
