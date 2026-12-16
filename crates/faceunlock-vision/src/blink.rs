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

/// Thresholds and anti-jitter parameters for symmetrical per-eye EAR blink verification.
#[derive(Debug, Clone, Copy)]
pub struct BlinkConfig {
    /// Minimum raw per-eye EAR accepted during open-eye baseline calibration (default `0.18`).
    pub min_open_ear: f32,
    /// Number of open frames averaged to establish per-eye baselines (default `5`).
    pub baseline_frames: u8,
    /// EMA smoothing factor `alpha` applied to raw per-eye EAR (default `0.6`).
    pub ema_alpha: f32,
    /// Both smoothed eyes must be `>= open_ratio * baseline` to count as open (default `0.85`).
    pub open_ratio: f32,
    /// Both smoothed eyes must drop `<= close_ratio * baseline` to count as closed (default `0.75`, >=25% symmetrical drop).
    pub close_ratio: f32,
    /// Minimum consecutive closed frames required to reject 1-frame landmark glitches (default `2`).
    pub min_closed_frames: u8,
    /// Maximum consecutive closed frames before treating as prolonged eye closure and resetting (default `12`).
    pub max_closed_frames: u8,
    /// Maximum mid-reopening transition frames allowed between `close_ratio` and `open_ratio` (default `8`).
    pub max_reopen_frames: u8,
    /// Maximum nose-tip pixel shift between consecutive frames before resetting as head movement (default `10.0`).
    pub max_head_shift_px: f32,
    /// Maximum duration allowed from entering open state to completing a blink (default `5s`).
    pub window: Duration,
}

impl Default for BlinkConfig {
    fn default() -> Self {
        Self {
            min_open_ear: 0.18,
            baseline_frames: 5,
            ema_alpha: 0.6,
            open_ratio: 0.85,
            close_ratio: 0.75,
            min_closed_frames: 2,
            max_closed_frames: 12,
            max_reopen_frames: 8,
            max_head_shift_px: 10.0,
            window: Duration::from_secs(5),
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
                    self.state = BlinkState::WaitingOpen;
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
                    let next = closed_frames.saturating_add(1);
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
                    // Ready for blink; stay armed while eyes are open or slightly glancing.
                    BlinkState::EyesClosed { closed_frames: 0 }
                } else if closed_frames >= self.config.min_closed_frames
                    && self.config.max_reopen_frames > 0
                {
                    // Eyelids are mid-reopen after a valid multi-frame closure.
                    BlinkState::Reopening {
                        closed_frames,
                        frames: 1,
                    }
                } else {
                    // Single-frame dip/glitch -> reject and require clean open state again.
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

#[cfg(test)]
mod tests {
    use super::*;

    fn calibrate_open(verifier: &mut BlinkVerifier, t0: Instant, ear: f32) {
        let nose = Point2D::new(320.0, 240.0);
        // 5 calibration frames + 1 open arming frame
        for i in 0..6 {
            verifier.update(ear, ear, nose, t0 + Duration::from_millis(i * 33));
        }
        assert_eq!(verifier.state(), BlinkState::EyesClosed { closed_frames: 0 });
    }

    #[test]
    fn symmetrical_multi_frame_blink_verifies() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.30);

        // Two consecutive symmetrical closed frames (~0.10 raw -> EMA drops well below 0.62*0.30=0.186)
        let o1 = verifier.update(0.10, 0.10, nose, t0 + Duration::from_millis(230));
        assert_eq!(o1.state, BlinkState::EyesClosed { closed_frames: 1 });

        let o2 = verifier.update(0.10, 0.10, nose, t0 + Duration::from_millis(263));
        assert_eq!(o2.state, BlinkState::EyesClosed { closed_frames: 2 });

        // Reopening (EMA takes 1–2 frames to cross 0.85 * 0.30 = 0.255)
        verifier.update(0.30, 0.30, nose, t0 + Duration::from_millis(296));
        let final_obs = verifier.update(0.30, 0.30, nose, t0 + Duration::from_millis(329));
        assert_eq!(final_obs.state, BlinkState::Verified);
        assert!(verifier.is_verified());
    }

    #[test]
    fn single_frame_glitch_is_rejected() {
        let t0 = Instant::now();
        let nose = Point2D::new(320.0, 240.0);
        let mut verifier = BlinkVerifier::new(BlinkConfig::default());
        calibrate_open(&mut verifier, t0, 0.30);

        // Only 1 closed frame, then immediately back open -> must NOT verify
        verifier.update(0.08, 0.08, nose, t0 + Duration::from_millis(230));
        let obs = verifier.update(0.30, 0.30, nose, t0 + Duration::from_millis(263));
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
}
