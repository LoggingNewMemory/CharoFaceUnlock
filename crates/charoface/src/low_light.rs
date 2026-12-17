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

//! 3-tier low-light assist manager with smooth backlight ramp-up and guaranteed RAII restore.
//!
//! Uses raw V4L2 `mean_luma` (BT.601 Y channel) to classify ambient light without adding any
//! extra ONNX model:
//! - **Normal (`>= 60.0`)**: Hot path — zero brightness boost, zero screen fill, zero gamma.
//! - **Dim (`25.0 .. 60.0`)**: Moderate smooth backlight ramp (~68% cap) + warm cream fill signal
//!   (`intensity = 0.65`) + gentle gamma (`0.72`) applied strictly to YuNet/MobileFaceNet only.
//! - **Pitch Black (`< 25.0`)**: Stronger smooth backlight ramp (~85% cap — avoids 100% flashbang
//!   glare on glasses) + warm cream fill signal (`intensity = 0.85`) + brief exposure settle pause.
//!
//! Works reliably across desktop Polkit prompts AND KDE Plasma 6 Wayland `kscreenlocker` because
//! `charoface` adjusts `/sys/class/backlight/*` directly as root and always restores original
//! brightness in [`LowLightAssistGuard::drop`].

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::thread;
use std::time::Duration;

use faceunlock_core::LowLightAssistMode;
use tracing::{debug, info, warn};

/// Mean luma at or above which lighting is considered normal (hot path, zero assist).
pub const NORMAL_LUMA_THRESHOLD: f32 = 60.0;

/// Mean luma below which the room is considered pitch black (needs stronger screen fill + boost).
pub const PITCH_BLACK_LUMA_THRESHOLD: f32 = 25.0;

/// Hard minimum post-assist luma below which authentication aborts to password fallback.
pub const POST_ASSIST_MIN_LUMA: f32 = 22.0;

/// Gentle gamma lift applied ONLY to YuNet & MobileFaceNet crops in dim light (never MiniFASNet).
pub const DIM_LIGHT_GAMMA: f32 = 0.72;

/// Target backlight fraction for Dim tier (~68% — illuminates face without flashbang glare).
const DIM_BRIGHTNESS_RATIO: f32 = 0.68;

/// Target backlight fraction for Pitch Black tier (~85% — strong illumination while limiting glare).
const PITCH_BLACK_BRIGHTNESS_RATIO: f32 = 0.85;

/// Default Linux sysfs backlight directory.
const SYSFS_BACKLIGHT_DIR: &str = "/sys/class/backlight";

/// Smooth ramp step count & interval (6 x 24ms ≈ 144ms — gentle on eyes at night).
const RAMP_STEPS: usize = 6;
const RAMP_STEP_DELAY: Duration = Duration::from_millis(24);

/// 3-tier ambient brightness classification derived from V4L2 `mean_luma`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LumaTier {
    /// `mean_luma >= 60.0`: normal lighting, run standard hot path.
    Normal,
    /// `25.0 <= mean_luma < 60.0`: dim room, moderate boost + optional gamma on detection/embedding.
    Dim,
    /// `mean_luma < 25.0`: lights off / pitch black, stronger boost + exposure adaptation settle.
    PitchBlack,
}

impl LumaTier {
    #[inline]
    pub fn classify(mean_luma: f32) -> Self {
        if mean_luma >= NORMAL_LUMA_THRESHOLD {
            Self::Normal
        } else if mean_luma >= PITCH_BLACK_LUMA_THRESHOLD {
            Self::Dim
        } else {
            Self::PitchBlack
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Dim => "dim",
            Self::PitchBlack => "pitch_black",
        }
    }

    /// Suggested warm screen-fill intensity (`0.0..=1.0`) for UI/D-Bus consumers.
    #[inline]
    pub const fn fill_intensity(self) -> f32 {
        match self {
            Self::Normal => 0.0,
            Self::Dim => 0.65,
            Self::PitchBlack => 0.85,
        }
    }

    /// Target display backlight ratio (`0.0..=1.0`).
    #[inline]
    pub const fn brightness_ratio(self) -> f32 {
        match self {
            Self::Normal => 0.0,
            Self::Dim => DIM_BRIGHTNESS_RATIO,
            Self::PitchBlack => PITCH_BLACK_BRIGHTNESS_RATIO,
        }
    }
}

fn encode_mode(mode: LowLightAssistMode) -> u8 {
    match mode {
        LowLightAssistMode::Off => 0,
        LowLightAssistMode::Auto => 1,
        LowLightAssistMode::BrightnessOnly => 2,
    }
}

fn decode_mode(raw: u8) -> LowLightAssistMode {
    match raw {
        0 => LowLightAssistMode::Off,
        2 => LowLightAssistMode::BrightnessOnly,
        _ => LowLightAssistMode::Auto,
    }
}

/// Shared low-light assist coordinator owned by `charoface`.
pub struct LowLightManager {
    mode: AtomicU8,
    assist_active: AtomicBool,
    assist_intensity_bits: AtomicU32,
    state_file: Option<PathBuf>,
    backlight_root: PathBuf,
    ramp_delay: Duration,
}

impl LowLightManager {
    /// Creates a manager backed by `<state_dir>/low_light_mode` and `/sys/class/backlight`.
    pub fn new(state_dir: Option<PathBuf>) -> Arc<Self> {
        let state_file = state_dir.map(|d| d.join("low_light_mode"));
        let initial_mode = state_file
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| LowLightAssistMode::parse(&s))
            .unwrap_or(LowLightAssistMode::Auto);

        Arc::new(Self {
            mode: AtomicU8::new(encode_mode(initial_mode)),
            assist_active: AtomicBool::new(false),
            assist_intensity_bits: AtomicU32::new(0.0f32.to_bits()),
            state_file,
            backlight_root: PathBuf::from(SYSFS_BACKLIGHT_DIR),
            ramp_delay: RAMP_STEP_DELAY,
        })
    }

    #[cfg(test)]
    fn with_paths(
        state_file: Option<PathBuf>,
        backlight_root: PathBuf,
        ramp_delay: Duration,
    ) -> Arc<Self> {
        let initial_mode = state_file
            .as_ref()
            .and_then(|p| fs::read_to_string(p).ok())
            .and_then(|s| LowLightAssistMode::parse(&s))
            .unwrap_or(LowLightAssistMode::Auto);
        Arc::new(Self {
            mode: AtomicU8::new(encode_mode(initial_mode)),
            assist_active: AtomicBool::new(false),
            assist_intensity_bits: AtomicU32::new(0.0f32.to_bits()),
            state_file,
            backlight_root,
            ramp_delay,
        })
    }

    /// Returns the currently active [`LowLightAssistMode`].
    #[inline]
    pub fn mode(&self) -> LowLightAssistMode {
        decode_mode(self.mode.load(Ordering::Relaxed))
    }

    /// Updates and persists the [`LowLightAssistMode`] to disk.
    pub fn set_mode(&self, mode: LowLightAssistMode) {
        self.mode.store(encode_mode(mode), Ordering::Relaxed);
        if let Some(ref path) = self.state_file {
            if let Some(parent) = path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            if let Err(err) = fs::write(path, format!("{}\n", mode.as_str())) {
                warn!(path = %path.display(), error = %err, "Failed to persist low_light_mode");
            }
        }
        info!(mode = mode.as_str(), "Updated low-light screen fill mode");
    }

    /// Returns `(active, intensity)` for live UI/IPC queries.
    #[inline]
    pub fn live_state(&self) -> (bool, f32) {
        let active = self.assist_active.load(Ordering::Relaxed);
        let intensity = f32::from_bits(self.assist_intensity_bits.load(Ordering::Relaxed));
        (active, intensity)
    }

    /// Activates low-light assist for `tier` if permitted by the user's configured mode.
    ///
    /// Returns an RAII [`LowLightAssistGuard`] that **always** smoothly restores the display's
    /// original backlight brightness and clears the warm screen-fill signal when dropped.
    pub fn activate(self: &Arc<Self>, tier: LumaTier) -> Option<LowLightAssistGuard> {
        let mode = self.mode();
        if mode == LowLightAssistMode::Off || tier == LumaTier::Normal {
            return None;
        }

        let fill_intensity = match mode {
            LowLightAssistMode::Auto => tier.fill_intensity(),
            LowLightAssistMode::BrightnessOnly | LowLightAssistMode::Off => 0.0,
        };

        let mut saved_backlight: Option<(PathBuf, u32, u32)> = None;
        if let Some(dev) = find_backlight_device(&self.backlight_root)
            && let (Some(curr), Some(max)) = (
                read_u32(&dev.join("brightness")),
                read_u32(&dev.join("max_brightness")),
            )
            && max > 0
        {
            let target = ((max as f32) * tier.brightness_ratio()).round() as u32;
            let target = target.min(max);
            if target > curr {
                info!(
                    device = %dev.display(),
                    tier = tier.as_str(),
                    from = curr,
                    to = target,
                    max,
                    "Smoothly ramping display backlight for low-light face unlock"
                );
                ramp_brightness(&dev.join("brightness"), curr, target, self.ramp_delay);
                saved_backlight = Some((dev.join("brightness"), curr, target));
            } else {
                debug!(
                    device = %dev.display(),
                    curr,
                    target,
                    "Display backlight already at or above low-light target"
                );
            }
        }

        if fill_intensity > 0.0 {
            self.assist_active.store(true, Ordering::Relaxed);
            self.assist_intensity_bits
                .store(fill_intensity.to_bits(), Ordering::Relaxed);
            emit_dbus_low_light_signal(true, fill_intensity as f64);
        }

        Some(LowLightAssistGuard {
            manager: Arc::clone(self),
            saved_backlight,
            emitted_signal: fill_intensity > 0.0,
            tier,
        })
    }

    /// Escalates an existing guard from `Dim` to `PitchBlack` without losing the original
    /// saved brightness value.
    pub fn escalate(&self, guard: &mut LowLightAssistGuard, new_tier: LumaTier) {
        if new_tier != LumaTier::PitchBlack || guard.tier == LumaTier::PitchBlack {
            return;
        }
        guard.tier = new_tier;

        let mode = self.mode();
        if mode == LowLightAssistMode::Auto {
            let intensity = new_tier.fill_intensity();
            self.assist_active.store(true, Ordering::Relaxed);
            self.assist_intensity_bits
                .store(intensity.to_bits(), Ordering::Relaxed);
            emit_dbus_low_light_signal(true, intensity as f64);
            guard.emitted_signal = true;
        }

        if let Some((ref path, _orig, ref mut current_boosted)) = guard.saved_backlight
            && let Some(parent) = path.parent()
            && let Some(max) = read_u32(&parent.join("max_brightness"))
            && max > 0
        {
            let target = ((max as f32) * new_tier.brightness_ratio()).round() as u32;
            let target = target.min(max);
            if target > *current_boosted {
                ramp_brightness(path, *current_boosted, target, self.ramp_delay);
                *current_boosted = target;
            }
        }
    }
}

/// RAII guard guaranteeing smooth brightness restoration and overlay shutdown on any exit path.
pub struct LowLightAssistGuard {
    manager: Arc<LowLightManager>,
    saved_backlight: Option<(PathBuf, u32, u32)>, // (brightness_path, original, boosted)
    emitted_signal: bool,
    tier: LumaTier,
}

impl LowLightAssistGuard {
    #[inline]
    pub fn tier(&self) -> LumaTier {
        self.tier
    }
}

impl Drop for LowLightAssistGuard {
    fn drop(&mut self) {
        if self.emitted_signal {
            self.manager.assist_active.store(false, Ordering::Relaxed);
            self.manager
                .assist_intensity_bits
                .store(0.0f32.to_bits(), Ordering::Relaxed);
            emit_dbus_low_light_signal(false, 0.0);
        }
        if let Some((ref path, original, boosted)) = self.saved_backlight {
            debug!(
                path = %path.display(),
                from = boosted,
                to = original,
                "Restoring original display backlight after face unlock"
            );
            ramp_brightness(path, boosted, original, self.manager.ramp_delay);
        }
    }
}

fn find_backlight_device(root: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    let mut candidates: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.join("brightness").exists() && p.join("max_brightness").exists())
        .collect();
    if candidates.is_empty() {
        return None;
    }
    // Prefer native GPU backlights (`intel_backlight`, `amdgpu_bl*`) over generic ACPI ones.
    candidates.sort_by_key(|p| {
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase();
        let prio = if name.contains("intel") || name.contains("amdgpu") || name.contains("nvidia") {
            0
        } else if name.contains("acpi") {
            1
        } else {
            2
        };
        (prio, name)
    });
    candidates.into_iter().next()
}

fn read_u32(path: &Path) -> Option<u32> {
    fs::read_to_string(path).ok()?.trim().parse::<u32>().ok()
}

fn ramp_brightness(brightness_path: &Path, from: u32, to: u32, step_delay: Duration) {
    if from == to {
        return;
    }
    for step in 1..=RAMP_STEPS {
        let t = step as f32 / RAMP_STEPS as f32;
        // Smooth ease-out curve so eye adaptation feels gentle.
        let eased = 1.0 - (1.0 - t).powi(2);
        let val = (from as f32 + (to as f32 - from as f32) * eased).round() as u32;
        if let Err(err) = fs::write(brightness_path, val.to_string()) {
            debug!(
                path = %brightness_path.display(),
                error = %err,
                "Could not write sysfs backlight brightness"
            );
            return;
        }
        if step < RAMP_STEPS && !step_delay.is_zero() {
            thread::sleep(step_delay);
        }
    }
}

/// Best-effort system D-Bus signal broadcast (`org.charoface.Daemon.LowLightAssist`) for
/// optional desktop / QML lock-screen components. Never blocks or fails authentication.
fn emit_dbus_low_light_signal(active: bool, intensity: f64) {
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        handle.spawn(async move {
            if let Ok(conn) = zbus::Connection::system().await {
                let _ = conn
                    .emit_signal(
                        Option::<&str>::None,
                        "/org/charoface/Daemon",
                        "org.charoface.Daemon",
                        "LowLightAssist",
                        &(active, intensity),
                    )
                    .await;
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classifies_three_luma_tiers_correctly() {
        assert_eq!(LumaTier::classify(85.0), LumaTier::Normal);
        assert_eq!(LumaTier::classify(60.0), LumaTier::Normal);
        assert_eq!(LumaTier::classify(45.0), LumaTier::Dim);
        assert_eq!(LumaTier::classify(25.0), LumaTier::Dim);
        assert_eq!(LumaTier::classify(24.9), LumaTier::PitchBlack);
        assert_eq!(LumaTier::classify(4.0), LumaTier::PitchBlack);
    }

    #[test]
    fn raii_guard_ramps_backlight_and_always_restores_original_brightness_on_drop() {
        let tmp = std::env::temp_dir().join(format!(
            "charo_backlight_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let dev_dir = tmp.join("intel_backlight");
        fs::create_dir_all(&dev_dir).unwrap();
        fs::write(dev_dir.join("max_brightness"), "1000\n").unwrap();
        fs::write(dev_dir.join("brightness"), "200\n").unwrap();
        let state_file = tmp.join("low_light_mode");

        let mgr =
            LowLightManager::with_paths(Some(state_file.clone()), tmp.clone(), Duration::ZERO);
        assert_eq!(mgr.mode(), LowLightAssistMode::Auto);

        // Normal lighting -> no guard, brightness untouched.
        assert!(mgr.activate(LumaTier::Normal).is_none());
        assert_eq!(read_u32(&dev_dir.join("brightness")), Some(200));

        // Dim lighting -> boosts smoothly to 680 and activates warm fill state.
        {
            let mut guard = mgr.activate(LumaTier::Dim).expect("dim guard active");
            assert_eq!(read_u32(&dev_dir.join("brightness")), Some(680));
            assert_eq!(mgr.live_state(), (true, 0.65));

            // Escalating to PitchBlack raises target to 850 while preserving original=200.
            mgr.escalate(&mut guard, LumaTier::PitchBlack);
            assert_eq!(read_u32(&dev_dir.join("brightness")), Some(850));
            assert_eq!(mgr.live_state(), (true, 0.85));
        }

        // Guard dropped -> brightness MUST be restored to 200 and live assist cleared!
        assert_eq!(read_u32(&dev_dir.join("brightness")), Some(200));
        assert_eq!(mgr.live_state(), (false, 0.0));

        // Off mode -> never boosts or activates assist, and persists across reload.
        mgr.set_mode(LowLightAssistMode::Off);
        assert!(mgr.activate(LumaTier::PitchBlack).is_none());
        assert_eq!(read_u32(&dev_dir.join("brightness")), Some(200));

        let reloaded = LowLightManager::with_paths(Some(state_file), tmp.clone(), Duration::ZERO);
        assert_eq!(reloaded.mode(), LowLightAssistMode::Off);

        let _ = fs::remove_dir_all(&tmp);
    }
}
