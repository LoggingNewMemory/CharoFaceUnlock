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

//! Persistent per-user preferences for the desktop application.

use std::fs;
use std::path::PathBuf;

use crate::theme::ThemeMode;

const CONFIG_DIR_NAME: &str = "charoface";
const CONFIG_FILE_NAME: &str = "gui.conf";

fn config_path() -> Option<PathBuf> {
    let base = std::env::var_os("XDG_CONFIG_HOME")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .filter(|value| !value.is_empty())
                .map(|home| PathBuf::from(home).join(".config"))
        })?;
    Some(base.join(CONFIG_DIR_NAME).join(CONFIG_FILE_NAME))
}

/// Loads the saved theme, defaulting to Light when no preference is stored.
pub fn load_theme() -> ThemeMode {
    let Some(path) = config_path() else {
        return ThemeMode::Light;
    };
    let Ok(contents) = fs::read_to_string(path) else {
        return ThemeMode::Light;
    };
    contents
        .lines()
        .filter_map(|line| line.split_once('='))
        .find_map(|(key, value)| {
            (key.trim() == "theme")
                .then(|| ThemeMode::parse(value))
                .flatten()
        })
        .unwrap_or(ThemeMode::Light)
}

/// Persists the selected theme to the user config file.
pub fn save_theme(mode: ThemeMode) {
    let Some(path) = config_path() else {
        return;
    };
    if let Some(parent) = path.parent()
        && fs::create_dir_all(parent).is_err()
    {
        return;
    }
    let _ = fs::write(path, format!("theme={}\n", mode.key()));
}
