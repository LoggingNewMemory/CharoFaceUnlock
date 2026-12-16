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

use std::time::{Duration, Instant};

use faceunlock_core::{FaceMesh468, Point2D};

use crate::traits::EyeOpenProbabilities;

/// Thresholds and anti-jitter parameters for symmetrical per-eye EAR blink verification.
#[derive(Debug, Clone, Copy)]
pub struct BlinkConfig {
    /// Minimum raw per-eye EAR accepted during open-eye baseline calibration (default `0.18`).
    pub min_open_ear: f32,
    /// Number of open frames averaged to establish per-eye baselines (default `2`, ~66ms).
    pub baseline_frames: u8,
    /// EMA smoothing factor `alpha` applied to raw per-eye EAR (default `0.80` for responsive blinks).
    pub ema_alpha: f32,
    /// Both smoothed eyes must be `>= open_ratio * baseline` to count as open (default `0.82`).
    pub open_ratio: f32,
    /// Moderate closure threshold: both eyes `<= close_ratio * baseline` for `min_closed_frames` (default `0.80`).
    pub close_ratio: f32,
    /// Deep symmetrical closure threshold: both eyes `<= deep_close_ratio * baseline` confirms even on a
    /// single 33ms fast-blink frame (default `0.72`, >=28% simultaneous plunge on both eyes).
    pub deep_close_ratio: f32,
    /// Minimum consecutive moderate-closed frames required when closure is shallower than `deep_close_ratio` (default `2`).
    pub min_closed_frames: u8,
    /// Maximum consecutive closed frames before treating as prolonged eye closure and resetting (default `15`).
    pub max_closed_frames: u8,
    /// Maximum mid-reopening transition frames allowed between `close_ratio` and `open_ratio` (default `8`).
    pub max_reopen_frames: u8,
    /// Maximum nose-tip pixel shift between consecutive frames before resetting as head movement (default `15.0`).
    pub max_head_shift_px: f32,
    /// Maximum duration allowed from entering open state to completing a blink (default `5s`).
    pub window: Duration,
}

impl Default for BlinkConfig {
    fn default() -> Self {
        Self {
            min_open_ear: 0.18,
            baseline_frames: 2,
            ema_alpha: 0.80,
            open_ratio: 0.82,
            close_ratio: 0.80,
            deep_close_ratio: 0.72,
            min_closed_frames: 2,
            max_closed_frames: 15,
            max_reopen_frames: 8,
            max_head_shift_px: 15.0,
            window: Duration::from_secs(5),
        }
    }
}

impl BlinkConfig {
    /// Preset tuned for users wearing eyeglasses, where frame rims and lens reflections
    /// partially dampen upper-eyelid EAR drop while still staying well below static-photo floors.
    pub fn for_glasses() -> Self {
        Self {
            min_open_ear: 0.16,
            close_ratio: 0.83,
            deep_close_ratio: 0.77,
            open_ratio: 0.85,
            ..Self::default()
        }
    }
}

/// Current state of the hardened symmetrical blink state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlinkState {
    /// Averaging the first `baseline_frames` clearly open-eye frames per eye.
    Calibrating { samples: u8 },
    /// Calibrated; waiting for both eyes to be steadily open (`>= open_ratio * baseline`).
    WaitingOpen,
    /// Both eyes observed open; waiting for a symmetrical blink (`closed_frames == 0`) or
    /// tracking consecutive symmetrical closed frames (`closed_frames >= 1`).
    EyesClosed { closed_frames: u8 },
    /// Valid closed phase completed (`>= min_closed_frames`), waiting up to `max_reopen_frames`
    /// for both eyelids to finish opening above `open_ratio * baseline`.
    Reopening { closed_frames: u8, frames: u8 },
    /// Symmetrical, stable `Open -> Closed (>=2 frames) -> Open` blink confirmed.
    Verified,
}

impl BlinkState {
    #[inline]
    pub fn is_verified(self) -> bool {
        matches!(self, Self::Verified)
    }
}

/// Per-frame smoothed EAR snapshot returned by [`BlinkVerifier`] for telemetry and logging.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlinkObservation {
    pub state: BlinkState,
    pub ear_left: f32,
    pub ear_right: f32,
    pub baseline_left: f32,
    pub baseline_right: f32,
}

impl BlinkObservation {
    #[inline]
    pub fn average_ear(&self) -> f32 {
        0.5 * (self.ear_left + self.ear_right)
    }

    #[inline]
    pub fn average_baseline(&self) -> Option<f32> {
        if matches!(self.state, BlinkState::Calibrating { .. }) {
            None
        } else {
            Some(0.5 * (self.baseline_left + self.baseline_right))
        }
    }
}

/// Hardened anti-jitter blink verifier enforcing:
/// 1. Head stability check (rejects rapid head nods/turns via nose-tip displacement).
/// 2. Per-eye EMA temporal smoothing (kills 1-frame landmark noise spikes).
/// 3. Symmetrical closure of **both** eyes below `62%` of each eye's own baseline.
/// 4. Multi-frame closure (`>= 2` consecutive closed frames) followed by symmetrical reopen.
#[derive(Debug, Clone)]
pub struct BlinkVerifier {
    config: BlinkConfig,
    state: BlinkState,
    baseline_left: f32,
    baseline_right: f32,
    ema_left: Option<f32>,
    ema_right: Option<f32>,
    last_nose: Option<Point2D>,
    window_start: Option<Instant>,
}

impl BlinkVerifier {
    pub fn new(config: BlinkConfig) -> Self {
        Self {
            config,
            state: BlinkState::Calibrating { samples: 0 },
            baseline_left: 0.0,
            baseline_right: 0.0,
            ema_left: None,
            ema_right: None,
            last_nose: None,
            window_start: None,
        }
    }

    /// Full reset of calibration, EMA smoothing, nose tracking, and blink state.
    pub fn reset(&mut self) {
        self.state = BlinkState::Calibrating { samples: 0 };
        self.baseline_left = 0.0;
        self.baseline_right = 0.0;
        self.ema_left = None;
        self.ema_right = None;
        self.last_nose = None;
        self.window_start = None;
    }

    #[inline]
    pub fn state(&self) -> BlinkState {
        self.state
    }

    #[inline]
    pub fn is_verified(&self) -> bool {
        self.state.is_verified()
    }

    #[inline]
    pub fn baselines(&self) -> Option<(f32, f32)> {
        if matches!(self.state, BlinkState::Calibrating { .. }) {
            None
        } else {
            Some((self.baseline_left, self.baseline_right))
        }
    }

    /// Feeds raw per-eye EAR values and nose-tip coordinates at timestamp `now`.
    pub fn update(
        &mut self,
        raw_left: f32,
        raw_right: f32,
        nose: Point2D,
        now: Instant,
    ) -> BlinkObservation {
        if self.state.is_verified()
            || !raw_left.is_finite()
            || !raw_right.is_finite()
            || !nose.x.is_finite()
            || !nose.y.is_finite()
        {
            return self.observation(
                self.ema_left.unwrap_or(raw_left),
                self.ema_right.unwrap_or(raw_right),
            );
        }

        // 1. Head stability check: rapid nods/turns reset blink progress while keeping calibration.
        let mut head_moved_fast = false;
        if let Some(prev_nose) = self.last_nose
            && prev_nose.distance(nose) > self.config.max_head_shift_px
        {
            head_moved_fast = true;
            if !matches!(self.state, BlinkState::Calibrating { .. }) {
                self.state = BlinkState::WaitingOpen;
                self.window_start = Some(now);
            }
        }
        self.last_nose = Some(nose);

        // 2. Per-eye EMA temporal smoothing (eliminates 1-frame landmark jitter spikes).
        let alpha = self.config.ema_alpha.clamp(0.05, 1.0);
        let ear_l = match self.ema_left {
            Some(prev) => alpha * raw_left + (1.0 - alpha) * prev,
            None => raw_left,
        };
        let ear_r = match self.ema_right {
            Some(prev) => alpha * raw_right + (1.0 - alpha) * prev,
            None => raw_right,
        };
        self.ema_left = Some(ear_l);
        self.ema_right = Some(ear_r);

        // Check blink attempt window expiration (preserve calibrated baselines).
        if let Some(start) = self.window_start
            && now.saturating_duration_since(start) > self.config.window
            && !matches!(self.state, BlinkState::Calibrating { .. })
        {
            self.state = BlinkState::WaitingOpen;
            self.window_start = Some(now);
        }

        // 3. Baseline calibration over the first `baseline_frames` clearly open frames.
        if let BlinkState::Calibrating { samples } = self.state {
            if !head_moved_fast
                && raw_left > self.config.min_open_ear
                && raw_right > self.config.min_open_ear
            {
                let n = samples as f32;
                self.baseline_left = (self.baseline_left * n + raw_left) / (n + 1.0);
                self.baseline_right = (self.baseline_right * n + raw_right) / (n + 1.0);
                let next_samples = samples.saturating_add(1);
                if next_samples >= self.config.baseline_frames.max(1) {
                    // All calibration frames were already open, so arm immediately for blink.
                    self.state = BlinkState::EyesClosed { closed_frames: 0 };
                    self.window_start = Some(now);
                } else {
                    self.state = BlinkState::Calibrating {
                        samples: next_samples,
                    };
                }
            }
            return self.observation(ear_l, ear_r);
        }

        if head_moved_fast {
            return self.observation(ear_l, ear_r);
        }

        // 4. Symmetrical open / closed evaluation per eye.
        let open_l = ear_l >= self.baseline_left * self.config.open_ratio;
        let open_r = ear_r >= self.baseline_right * self.config.open_ratio;
        let closed_l = ear_l <= self.baseline_left * self.config.close_ratio;
        let closed_r = ear_r <= self.baseline_right * self.config.close_ratio;
        let deep_closed_l = ear_l <= self.baseline_left * self.config.deep_close_ratio;
        let deep_closed_r = ear_r <= self.baseline_right * self.config.deep_close_ratio;

        self.state = match self.state {
            BlinkState::Calibrating { .. } => unreachable!(),
            BlinkState::WaitingOpen => {
                if open_l && open_r {
                    self.window_start = Some(now);
                    BlinkState::EyesClosed { closed_frames: 0 }
                } else {
                    BlinkState::WaitingOpen
                }
            }
            BlinkState::EyesClosed { closed_frames } => {
                if closed_l && closed_r {
                    // A deep symmetrical plunge (<= 0.72x on BOTH eyes) immediately satisfies
                    // min_closed_frames so fast 1-frame natural blinks at 30fps aren't missed.
                    let increment = if deep_closed_l && deep_closed_r {
                        self.config.min_closed_frames.max(1)
                    } else {
                        1
                    };
                    let next = closed_frames.saturating_add(increment);
                    if next > self.config.max_closed_frames {
                        BlinkState::WaitingOpen
                    } else {
                        BlinkState::EyesClosed {
                            closed_frames: next,
                        }
                    }
                } else if open_l && open_r && closed_frames >= self.config.min_closed_frames {
                    BlinkState::Verified
                } else if closed_frames == 0 {
                    // Gently adapt baseline while eyes remain relaxed & clearly open so
                    // initial wide-eyed calibration never locks out normal relaxed reopening.
                    if open_l && open_r {
                        self.baseline_left = (self.baseline_left * 0.96 + ear_l * 0.04)
                            .max(self.config.min_open_ear);
                        self.baseline_right = (self.baseline_right * 0.96 + ear_r * 0.04)
                            .max(self.config.min_open_ear);
                    }
                    BlinkState::EyesClosed { closed_frames: 0 }
                } else if closed_frames >= self.config.min_closed_frames
                    && self.config.max_reopen_frames > 0
                {
                    // Eyelids are mid-reopen after a valid closure.
                    BlinkState::Reopening {
                        closed_frames,
                        frames: 1,
                    }
                } else {
                    // Single-frame shallow dip/glitch -> reject and require clean open state again.
                    BlinkState::WaitingOpen
                }
            }
            BlinkState::Reopening {
                closed_frames,
                frames,
            } => {
                if open_l && open_r {
                    BlinkState::Verified
                } else if closed_l && closed_r {
                    let next = closed_frames.saturating_add(1);
                    if next > self.config.max_closed_frames {
                        BlinkState::WaitingOpen
                    } else {
                        BlinkState::EyesClosed {
                            closed_frames: next,
                        }
                    }
                } else if frames < self.config.max_reopen_frames {
                    BlinkState::Reopening {
                        closed_frames,
                        frames: frames + 1,
                    }
                } else {
                    BlinkState::WaitingOpen
                }
            }
            BlinkState::Verified => BlinkState::Verified,
        };

        self.observation(ear_l, ear_r)
    }

    /// Extracts left/right EAR and nose tip from [`FaceMesh468`] and advances state.
    pub fn update_from_landmarks(
        &mut self,
        landmarks: &FaceMesh468,
        now: Instant,
    ) -> BlinkObservation {
        self.update(
            landmarks.left_eye_aspect_ratio(),
            landmarks.right_eye_aspect_ratio(),
            landmarks.nose_tip(),
            now,
        )
    }

    #[inline]
    fn observation(&self, ear_left: f32, ear_right: f32) -> BlinkObservation {
        BlinkObservation {
            state: self.state,
            ear_left,
            ear_right,
            baseline_left: self.baseline_left,
            baseline_right: self.baseline_right,
        }
    }
}

/// Default passive-mode awake/open eye threshold (`0.45`).
///
/// Top-mounted laptop webcams view eyelids from above when looking down at the monitor,
/// making naturally open eyes score ~0.50-0.70 rather than 0.90+. Using `0.45` keeps
/// screen-looking users recognized while still blocking closed/sleeping eyes (`< 0.25`).
pub const PASSIVE_EYES_OPEN_THRESHOLD: f32 = 0.45;

/// Thresholds and hysteresis parameters for probability-based eye-state blink verification
/// backed by [`crate::EyeStateClassifier`] (`eye_state.onnx`).
#[derive(Debug, Clone, Copy)]
pub struct EyeBlinkConfig {
    /// Average `P(open)` at or above which eyes count as open (default `0.45`, allowing
    /// natural downward gaze toward the monitor without staring up into the webcam).
    pub open_threshold: f32,
    /// Minimum per-eye `P(open)` required for the open state so a wink does not arm (default `0.35`).
    pub min_eye_open: f32,
    /// Average `P(open)` at or below which eyes count as fully closed for a blink (default `0.25`).
    pub close_threshold: f32,
    /// Maximum per-eye `P(open)` allowed during closure so **both** eyes close synchronously
    /// (default `0.35`, rejecting single-lens monitor glare or one-eye winks).
    pub max_eye_closed: f32,
    /// Consecutive open frames required before arming for a blink (default `2`, ~66 ms).
    pub min_open_frames: u8,
    /// Minimum consecutive closed frames required (default `1`, captures fast natural blinks at 30 fps).
    pub min_closed_frames: u8,
    /// Maximum consecutive closed frames allowed before resetting as prolonged closure (default `10`, ~330 ms).
    pub max_closed_frames: u8,
    /// Maximum hysteresis-deadband frames allowed while reopening (default `6`).
    pub max_reopen_frames: u8,
    /// Maximum frame-to-frame nose displacement in source pixels before resetting closure (default `20.0`).
    pub max_head_shift_px: f32,
    /// Maximum elapsed time from arming to completing a blink before re-arming (default `5s`).
    pub window: Duration,
}

impl Default for EyeBlinkConfig {
    fn default() -> Self {
        Self {
            open_threshold: PASSIVE_EYES_OPEN_THRESHOLD,
            min_eye_open: 0.35,
            close_threshold: 0.25,
            max_eye_closed: 0.35,
            min_open_frames: 2,
            min_closed_frames: 1,
            max_closed_frames: 10,
            max_reopen_frames: 6,
            max_head_shift_px: 20.0,
            window: Duration::from_secs(5),
        }
    }
}

/// Hysteresis state machine for CNN eye-open probability blink detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EyeBlinkState {
    /// Waiting for `min_open_frames` consecutive clearly open frames (`P(open) >= 0.75`).
    WaitingOpen { open_frames: u8 },
    /// Both eyes confirmed open; armed and waiting for a synchronous bilateral closure (`P(open) <= 0.30`).
    Armed,
    /// Both eyes closed synchronously for `closed_frames` consecutive frames.
    Closed { closed_frames: u8 },
    /// Valid closure detected; eyelids transitioning through the hysteresis deadband `(0.30, 0.75)`.
    Reopening { closed_frames: u8, frames: u8 },
    /// Complete `Open -> Closed (1..=max_closed_frames) -> Open` blink verified.
    Verified,
}

impl EyeBlinkState {
    #[inline]
    pub fn is_verified(self) -> bool {
        matches!(self, Self::Verified)
    }
}

/// Per-frame eye-state probability snapshot emitted by [`EyeBlinkVerifier`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeBlinkObservation {
    pub state: EyeBlinkState,
    pub prob_open_left: f32,
    pub prob_open_right: f32,
}

impl EyeBlinkObservation {
    #[inline]
    pub fn average_open(&self) -> f32 {
        0.5 * (self.prob_open_left + self.prob_open_right)
    }
}

/// Glare-resistant hysteresis blink verifier driven by synchronized `(P_open_left, P_open_right)`
/// probabilities from a single batched `[2, 1, 32, 32]` ONNX eye-state inference pass.
///
/// Enforces:
/// 1. Bilateral open arming (`avg >= 0.75` and each eye `>= 0.55` for `>= 2` frames).
/// 2. Hysteresis closure (`avg <= 0.30` and **both** eyes `<= 0.45` synchronously, rejecting
///    single-lens monitor glare and one-eye winks).
/// 3. Natural blink duration (`1..=10` closed frames) followed by clean bilateral reopen (`>= 0.75`).
/// 4. Nose-tip stability guard to ignore abrupt head nods.
#[derive(Debug, Clone)]
pub struct EyeBlinkVerifier {
    config: EyeBlinkConfig,
    state: EyeBlinkState,
    last_nose: Option<Point2D>,
    window_start: Option<Instant>,
}

impl EyeBlinkVerifier {
    pub fn new(config: EyeBlinkConfig) -> Self {
        Self {
            config,
            state: EyeBlinkState::WaitingOpen { open_frames: 0 },
            last_nose: None,
            window_start: None,
        }
    }

    pub fn reset(&mut self) {
        self.state = EyeBlinkState::WaitingOpen { open_frames: 0 };
        self.last_nose = None;
        self.window_start = None;
    }

    #[inline]
    pub fn state(&self) -> EyeBlinkState {
        self.state
    }

    #[inline]
    pub fn is_verified(&self) -> bool {
        self.state.is_verified()
    }

    /// Advances the hysteresis blink state machine with synchronized per-eye open probabilities
    /// and YuNet nose coordinates at timestamp `now`.
    pub fn update(
        &mut self,
        probs: EyeOpenProbabilities,
        nose: Point2D,
        now: Instant,
    ) -> EyeBlinkObservation {
        let p_l = probs.left();
        let p_r = probs.right();
        let p_avg = probs.average();

        if self.state.is_verified() || !nose.x.is_finite() || !nose.y.is_finite() {
            return self.observation(p_l, p_r);
        }

        // Head-stability guard: abrupt head nods reset an in-progress blink closure.
        let mut head_moved_fast = false;
        if let Some(prev_nose) = self.last_nose
            && prev_nose.distance(nose) > self.config.max_head_shift_px
        {
            head_moved_fast = true;
            self.state = EyeBlinkState::WaitingOpen { open_frames: 0 };
            self.window_start = None;
        }
        self.last_nose = Some(nose);

        if head_moved_fast {
            return self.observation(p_l, p_r);
        }

        if let Some(start) = self.window_start
            && now.saturating_duration_since(start) > self.config.window
        {
            self.state = EyeBlinkState::WaitingOpen { open_frames: 0 };
            self.window_start = None;
        }

        let is_open = p_avg >= self.config.open_threshold
            && p_l >= self.config.min_eye_open
            && p_r >= self.config.min_eye_open;
        let is_closed = p_avg <= self.config.close_threshold
            && p_l <= self.config.max_eye_closed
            && p_r <= self.config.max_eye_closed;

        let min_open = self.config.min_open_frames.max(1);
        let min_closed = self.config.min_closed_frames.max(1);

        self.state = match self.state {
            EyeBlinkState::WaitingOpen { open_frames } => {
                if is_open {
                    let next = open_frames.saturating_add(1);
                    if next >= min_open {
                        self.window_start = Some(now);
                        EyeBlinkState::Armed
                    } else {
                        EyeBlinkState::WaitingOpen { open_frames: next }
                    }
                } else {
                    EyeBlinkState::WaitingOpen { open_frames: 0 }
                }
            }
            EyeBlinkState::Armed => {
                if is_closed {
                    EyeBlinkState::Closed { closed_frames: 1 }
                } else {
                    if is_open {
                        // Refresh blink window while eyes remain steadily open.
                        self.window_start = Some(now);
                    }
                    EyeBlinkState::Armed
                }
            }
            EyeBlinkState::Closed { closed_frames } => {
                if is_closed {
                    let next = closed_frames.saturating_add(1);
                    if next > self.config.max_closed_frames {
                        self.window_start = None;
                        EyeBlinkState::WaitingOpen { open_frames: 0 }
                    } else {
                        EyeBlinkState::Closed {
                            closed_frames: next,
                        }
                    }
                } else if is_open && closed_frames >= min_closed {
                    EyeBlinkState::Verified
                } else if closed_frames >= min_closed && self.config.max_reopen_frames > 0 {
                    // Eyelids transitioning upward through hysteresis deadband (0.30..0.75).
                    EyeBlinkState::Reopening {
                        closed_frames,
                        frames: 1,
                    }
                } else {
                    self.window_start = None;
                    EyeBlinkState::WaitingOpen { open_frames: 0 }
                }
            }
            EyeBlinkState::Reopening {
                closed_frames,
                frames,
            } => {
                if is_open {
                    EyeBlinkState::Verified
                } else if is_closed {
                    let next = closed_frames.saturating_add(1);
                    if next > self.config.max_closed_frames {
                        self.window_start = None;
                        EyeBlinkState::WaitingOpen { open_frames: 0 }
                    } else {
                        EyeBlinkState::Closed {
                            closed_frames: next,
                        }
                    }
                } else if frames < self.config.max_reopen_frames {
                    EyeBlinkState::Reopening {
                        closed_frames,
                        frames: frames + 1,
                    }
                } else {
                    self.window_start = None;
                    EyeBlinkState::WaitingOpen { open_frames: 0 }
                }
            }
            EyeBlinkState::Verified => EyeBlinkState::Verified,
        };

        self.observation(p_l, p_r)
    }

    #[inline]
    fn observation(&self, prob_open_left: f32, prob_open_right: f32) -> EyeBlinkObservation {
        EyeBlinkObservation {
            state: self.state,
            prob_open_left,
            prob_open_right,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calibrate_open(verifier: &mut BlinkVerifier, t0: Instant, ear: f32) {
        let nose = Point2D::new(320.0, 240.0);
        // 2 calibration frames arm immediately for blink
        for i in 0..2 {
            verifier.update(ear, ear, nose, t0 + Duration::from_millis(i * 33));
        }
        assert_eq!(
            verifier.state(),
            BlinkState::EyesClosed { closed_frames: 0 }
        );
    }

    #[test]
    fn fast_deep_single_frame_blink_verifies() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.33);

        // Quick 30fps natural blink: 1 deep closed frame (raw 0.20 -> EMA 0.226 <= 0.72*0.33=0.237)
        let o1 = verifier.update(0.20, 0.20, nose, t0 + Duration::from_millis(100));
        assert_eq!(o1.state, BlinkState::EyesClosed { closed_frames: 2 });

        let final_obs = verifier.update(0.31, 0.31, nose, t0 + Duration::from_millis(133));
        assert_eq!(final_obs.state, BlinkState::Verified);
        assert!(verifier.is_verified());
    }

    #[test]
    fn moderate_two_frame_blink_verifies() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.30);

        // Softer 2-frame blink (raw 0.225 -> EMA 0.240 <= 0.80*0.30, above 0.72*0.30=0.216)
        let o1 = verifier.update(0.225, 0.225, nose, t0 + Duration::from_millis(100));
        assert_eq!(o1.state, BlinkState::EyesClosed { closed_frames: 1 });

        let o2 = verifier.update(0.225, 0.225, nose, t0 + Duration::from_millis(133));
        assert_eq!(o2.state, BlinkState::EyesClosed { closed_frames: 2 });

        let final_obs = verifier.update(0.29, 0.29, nose, t0 + Duration::from_millis(166));
        assert_eq!(final_obs.state, BlinkState::Verified);
    }

    #[test]
    fn single_frame_shallow_glitch_is_rejected() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.30);

        // 1-frame moderate jitter dip (raw 0.225 -> EMA 0.240, NOT deep), then back open -> rejected
        verifier.update(0.225, 0.225, nose, t0 + Duration::from_millis(100));
        let obs = verifier.update(0.30, 0.30, nose, t0 + Duration::from_millis(133));
        assert_eq!(obs.state, BlinkState::WaitingOpen);
        assert!(!verifier.is_verified());
    }

    #[test]
    fn subtle_glance_15_percent_never_triggers_blink() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.30);

        // Subtle glance / photo jitter drops EAR ~15% (0.30 -> 0.255), still above 0.75 * 0.30 = 0.225
        for i in 0..5 {
            verifier.update(0.255, 0.255, nose, t0 + Duration::from_millis(230 + i * 33));
        }
        for i in 0..5 {
            verifier.update(0.30, 0.30, nose, t0 + Duration::from_millis(400 + i * 33));
        }
        assert!(!verifier.is_verified());
    }

    #[test]
    fn asymmetric_one_eye_jitter_never_triggers_blink() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.30);

        // Only left eye drops; right eye stays open
        for i in 0..4 {
            verifier.update(0.08, 0.29, nose, t0 + Duration::from_millis(230 + i * 33));
        }
        verifier.update(0.30, 0.30, nose, t0 + Duration::from_millis(400));
        assert!(!verifier.is_verified());
    }

    #[test]
    fn sudden_head_shift_resets_blink_attempt() {
        let t0 = Instant::now();
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.30);

        // Nose jumps 20px during closure (head nod) -> resets to WaitingOpen
        let obs = verifier.update(
            0.10,
            0.10,
            Point2D::new(320.0, 260.0),
            t0 + Duration::from_millis(230),
        );
        assert_eq!(obs.state, BlinkState::WaitingOpen);
        assert!(!verifier.is_verified());
    }

    fn p(l: f32, r: f32) -> EyeOpenProbabilities {
        EyeOpenProbabilities::new(l, r).unwrap()
    }

    #[test]
    fn eye_blink_hysteresis_verifies_natural_fast_blink_while_looking_at_monitor() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = EyeBlinkVerifier::new(EyeBlinkConfig::default());

        // Looking naturally down at the screen (P(open) ~0.55, below 0.75 but >= 0.45) still arms!
        assert_eq!(
            verifier.update(p(0.56, 0.52), nose, t0).state,
            EyeBlinkState::WaitingOpen { open_frames: 1 }
        );
        assert_eq!(
            verifier
                .update(p(0.58, 0.50), nose, t0 + Duration::from_millis(33))
                .state,
            EyeBlinkState::Armed
        );

        // 1 full closed frame with mild glare on right lens (0.06 & 0.24 -> avg 0.15 <= 0.25, both <= 0.35)
        assert_eq!(
            verifier
                .update(p(0.06, 0.24), nose, t0 + Duration::from_millis(66))
                .state,
            EyeBlinkState::Closed { closed_frames: 1 }
        );

        // 1 reopening frame in deadband (0.35)
        assert_eq!(
            verifier
                .update(p(0.36, 0.34), nose, t0 + Duration::from_millis(99))
                .state,
            EyeBlinkState::Reopening {
                closed_frames: 1,
                frames: 1
            }
        );

        // Reopened back to natural monitor gaze (0.55) -> Verified!
        let final_obs = verifier.update(p(0.57, 0.53), nose, t0 + Duration::from_millis(132));
        assert_eq!(final_obs.state, EyeBlinkState::Verified);
        assert!(verifier.is_verified());
    }

    #[test]
    fn eye_blink_rejects_single_lens_glare_and_deadband_jitter() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = EyeBlinkVerifier::new(EyeBlinkConfig::default());

        verifier.update(p(0.85, 0.85), nose, t0);
        verifier.update(p(0.85, 0.85), nose, t0 + Duration::from_millis(33));
        assert_eq!(verifier.state(), EyeBlinkState::Armed);

        // Glare hits only left lens (0.05) while right stays open (0.88) -> must NOT close
        let o1 = verifier.update(p(0.05, 0.88), nose, t0 + Duration::from_millis(66));
        assert_eq!(o1.state, EyeBlinkState::Armed);

        // Even if avg <= 0.25 (0.04 & 0.42 -> avg 0.23), right > max_eye_closed (0.35) -> rejected
        let o2 = verifier.update(p(0.04, 0.42), nose, t0 + Duration::from_millis(99));
        assert_eq!(o2.state, EyeBlinkState::Armed);

        // Mid-zone jitter / looking slightly lower (0.34, 0.34) never crosses close_threshold (0.25)
        let o3 = verifier.update(p(0.34, 0.34), nose, t0 + Duration::from_millis(132));
        assert_eq!(o3.state, EyeBlinkState::Armed);

        verifier.update(p(0.85, 0.85), nose, t0 + Duration::from_millis(165));
        assert!(!verifier.is_verified());
    }

    #[test]
    fn eye_blink_rejects_prolonged_closure_and_static_photo() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = EyeBlinkVerifier::new(EyeBlinkConfig::default());

        // Static photo stays open forever
        for i in 0..10 {
            verifier.update(p(0.96, 0.95), nose, t0 + Duration::from_millis(i * 33));
        }
        assert!(!verifier.is_verified());

        // Prolonged eye closure (> 10 frames) resets instead of verifying
        for i in 10..22 {
            verifier.update(p(0.05, 0.05), nose, t0 + Duration::from_millis(i * 33));
        }
        assert_eq!(
            verifier.state(),
            EyeBlinkState::WaitingOpen { open_frames: 0 }
        );
        verifier.update(p(0.95, 0.95), nose, t0 + Duration::from_millis(800));
        assert!(!verifier.is_verified());
    }
}
