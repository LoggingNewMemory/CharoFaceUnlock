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

//! Temporal anti-spoofing, sliding-window consensus, and adaptive similarity helpers:
//!
//! 1. [`NonRigidParallaxChecker`]: tracks YuNet's 5 facial landmarks over 4 consecutive
//!    frames (~120 ms) to verify organic non-rigid 3D geometry variation (nose-to-eyes
//!    horizontal ratio `d_L / d_R` and nose-to-eye-line vs nose-to-mouth vertical ratio)
//!    and reject completely static tripod photos or flat 2D photos translating rigidly.
//! 2. [`ConsensusTracker`]: `VecDeque` sliding window (default `3 of 5` frames) so a single
//!    missed frame from a blink or glancing across the screen does not wipe progress to zero.
//! 3. [`effective_match_threshold`]: relaxes cosine similarity from the base threshold (e.g.
//!    `0.72`) down to `0.68` when MiniFASNet (`>= 0.93`) + 3D parallax strongly confirm a live
//!    3D human, tolerating natural off-axis monitor viewing.

use std::collections::VecDeque;

use faceunlock_core::{FaceDetection, Point2D};

use crate::traits::LivenessScore;

/// Default sliding window size for [`ConsensusTracker`] (`3 of 5` frames).
pub const DEFAULT_CONSENSUS_WINDOW: usize = 5;

/// Default MiniFASNet real-probability bar above which (combined with confirmed 3D parallax)
/// mild off-axis head pose similarity compensation activates (`0.93`).
pub const HIGH_LIVENESS_COMPENSATION_THRESHOLD: f32 = 0.93;

/// Compensated cosine similarity threshold used when MiniFASNet `>= 0.93` AND 3D parallax
/// both confirm a live human (`0.68`).
pub const HIGH_LIVENESS_MATCH_THRESHOLD: f32 = 0.68;

/// Computes the active cosine similarity threshold for a frame.
///
/// When both passive MiniFASNet (`real >= high_liveness_threshold`) and 4-frame non-rigid 3D
/// parallax (`parallax.is_live()`) confirm a live 3D human with high confidence, relaxes the
/// similarity requirement to `min(base_threshold, relaxed_threshold)` so natural screen-looking
/// head angles are accepted without requiring direct eye contact with the webcam lens.
#[inline]
pub fn effective_match_threshold(
    base_threshold: f32,
    high_liveness_threshold: f32,
    relaxed_threshold: f32,
    liveness: Option<LivenessScore>,
    parallax: ParallaxVerdict,
) -> f32 {
    if parallax.is_live()
        && let Some(score) = liveness
        && score.is_live(high_liveness_threshold)
    {
        return base_threshold.min(relaxed_threshold);
    }
    base_threshold
}

/// Configuration for the 4-frame non-rigid / 3D parallax check.
#[derive(Debug, Clone, Copy)]
pub struct ParallaxConfig {
    /// Number of consecutive frames evaluated in the sliding window (default `4`, ~120 ms).
    pub window_frames: usize,
    /// Minimum combined ratio span (`delta_r_h + delta_r_v`) required to rule out a completely
    /// frozen / static image on a tripod (default `0.002`).
    pub min_micro_change: f32,
    /// Normalized global face center translation (in units of inter-ocular distance) above which
    /// a real 3D head exhibits perspective foreshortening (default `0.06`).
    pub global_shift_threshold: f32,
    /// If global face translation exceeds `global_shift_threshold`, internal ratio span must be at
    /// least this value; otherwise the face is moving as a rigid 2D plane (default `0.010`).
    pub min_ratio_span_under_motion: f32,
    /// Maximum single-frame face center jump (in units of inter-ocular distance) before treating
    /// the detection as a different face track and resetting the parallax window cleanly instead
    /// of mixing two people's landmarks (default `1.20`).
    pub max_inter_frame_jump: f32,
}

impl Default for ParallaxConfig {
    fn default() -> Self {
        Self {
            window_frames: 4,
            min_micro_change: 0.002,
            global_shift_threshold: 0.06,
            min_ratio_span_under_motion: 0.010,
            max_inter_frame_jump: 1.20,
        }
    }
}

/// Verdict emitted by [`NonRigidParallaxChecker`] after inspecting the latest detection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ParallaxVerdict {
    /// Still accumulating the initial consecutive window (`collected < required`).
    Buffering { collected: usize, required: usize },
    /// Suspect static or rigid 2D planar photo: either zero micro-variation at all or global
    /// translation occurred with completely rigid internal landmark ratios.
    RigidStatic {
        internal_span: f32,
        global_shift: f32,
    },
    /// Organic non-rigid / 3D micro-variation observed across the frame window.
    NonRigidLive {
        internal_span: f32,
        global_shift: f32,
    },
}

impl ParallaxVerdict {
    #[inline]
    pub fn is_live(self) -> bool {
        matches!(self, Self::NonRigidLive { .. })
    }

    #[inline]
    pub fn is_rigid_static(self) -> bool {
        matches!(self, Self::RigidStatic { .. })
    }
}

#[derive(Debug, Clone, Copy)]
struct LandmarkRatios {
    /// Horizontal ratio: `dist(nose, left_eye) / dist(nose, right_eye)`.
    horizontal: f32,
    /// Vertical ratio: `dist(nose, eye_midpoint) / dist(nose, mouth_midpoint)`.
    vertical: f32,
    /// Resolution-invariant face center `(cx / iod, cy / iod)`.
    norm_center: (f32, f32),
}

/// Stateful 4-frame non-rigid / 3D parallax checker using YuNet's 5 landmarks.
#[derive(Debug, Clone)]
pub struct NonRigidParallaxChecker {
    config: ParallaxConfig,
    window: VecDeque<LandmarkRatios>,
}

impl NonRigidParallaxChecker {
    pub fn new(config: ParallaxConfig) -> Self {
        let cap = config.window_frames.max(2);
        Self {
            config: ParallaxConfig {
                window_frames: cap,
                ..config
            },
            window: VecDeque::with_capacity(cap),
        }
    }

    /// Clears the sliding window (e.g., when face tracking is lost).
    pub fn reset(&mut self) {
        self.window.clear();
    }

    /// Pushes a new YuNet [`FaceDetection`] and evaluates non-rigid 3D variation across the window.
    pub fn update(&mut self, detection: &FaceDetection) -> ParallaxVerdict {
        let Some(sample) = extract_ratios(detection) else {
            self.reset();
            return ParallaxVerdict::Buffering {
                collected: 0,
                required: self.config.window_frames,
            };
        };

        // Guard against inter-frame subject swap: if the detected face jumped abruptly in a
        // single frame (e.g. switched between foreground user and a bystander), restart the
        // 4-frame window cleanly rather than computing bogus ratios across two different people.
        if let Some(prev) = self.window.back() {
            let jump = (sample.norm_center.0 - prev.norm_center.0)
                .hypot(sample.norm_center.1 - prev.norm_center.1);
            if jump > self.config.max_inter_frame_jump {
                self.window.clear();
            }
        }

        if self.window.len() >= self.config.window_frames {
            self.window.pop_front();
        }
        self.window.push_back(sample);

        if self.window.len() < self.config.window_frames {
            return ParallaxVerdict::Buffering {
                collected: self.window.len(),
                required: self.config.window_frames,
            };
        }

        let (mut min_h, mut max_h) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);

        for s in &self.window {
            min_h = min_h.min(s.horizontal);
            max_h = max_h.max(s.horizontal);
            min_v = min_v.min(s.vertical);
            max_v = max_v.max(s.vertical);
            min_x = min_x.min(s.norm_center.0);
            max_x = max_x.max(s.norm_center.0);
            min_y = min_y.min(s.norm_center.1);
            max_y = max_y.max(s.norm_center.1);
        }

        let internal_span = (max_h - min_h) + (max_v - min_v);
        let global_shift = (max_x - min_x).hypot(max_y - min_y);

        // Reject if either:
        // 1. Completely frozen (zero micro-change across all 4 frames — tripod/static display), OR
        // 2. Significant global 2D translation while internal nose-eye/mouth geometry stayed rigid.
        let frozen = internal_span < self.config.min_micro_change;
        let rigid_translation = global_shift >= self.config.global_shift_threshold
            && internal_span < self.config.min_ratio_span_under_motion;

        if frozen || rigid_translation {
            ParallaxVerdict::RigidStatic {
                internal_span,
                global_shift,
            }
        } else {
            ParallaxVerdict::NonRigidLive {
                internal_span,
                global_shift,
            }
        }
    }
}

fn extract_ratios(det: &FaceDetection) -> Option<LandmarkRatios> {
    let lm = &det.landmarks;
    let iod = dist(lm.left_eye, lm.right_eye);
    if !iod.is_finite() || iod < 4.0 {
        return None;
    }

    let d_left = dist(lm.nose, lm.left_eye);
    let d_right = dist(lm.nose, lm.right_eye);
    if d_right < 1e-3 {
        return None;
    }
    let horizontal = d_left / d_right;

    let eye_mid = midpoint(lm.left_eye, lm.right_eye);
    let mouth_mid = midpoint(lm.left_mouth, lm.right_mouth);
    let d_eye_line = dist(lm.nose, eye_mid);
    let d_mouth_line = dist(lm.nose, mouth_mid);
    if d_mouth_line < 1e-3 {
        return None;
    }
    let vertical = d_eye_line / d_mouth_line;

    if !horizontal.is_finite() || !vertical.is_finite() {
        return None;
    }

    let cx = det.bbox.x + det.bbox.width * 0.5;
    let cy = det.bbox.y + det.bbox.height * 0.5;

    Some(LandmarkRatios {
        horizontal,
        vertical,
        norm_center: (cx / iod, cy / iod),
    })
}

#[inline]
fn dist(a: Point2D, b: Point2D) -> f32 {
    (a.x - b.x).hypot(a.y - b.y)
}

#[inline]
fn midpoint(a: Point2D, b: Point2D) -> Point2D {
    Point2D::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5)
}

/// Sliding-window multi-frame consensus state returned by [`ConsensusTracker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ConsensusStatus {
    /// Still accumulating passing frames inside the sliding window (`streak < required`).
    Pending {
        streak: usize,
        required: usize,
        similarity: f32,
    },
    /// At least `required` frames within the sliding window passed; authentication confirmed.
    Confirmed {
        frames: usize,
        best_similarity: f32,
        mean_similarity: f32,
    },
}

/// Sliding-window consensus tracker (`M` passes out of the last `W` frames, default `3 of 5`).
///
/// Uses a bounded `VecDeque<Option<f32>>` so an occasional missed frame (e.g. mid-blink or
/// glancing across the screen) degrades smoothly instead of resetting progress to zero, while
/// hard security failures (`NoFace`, `SpoofRejected`, `RigidStaticRejected`) still clear the
/// window via [`ConsensusTracker::reset`].
#[derive(Debug, Clone)]
pub struct ConsensusTracker {
    required_frames: usize,
    window_size: usize,
    history: VecDeque<Option<f32>>,
}

impl ConsensusTracker {
    /// Creates a sliding-window tracker requiring `required_frames` passes within a window of
    /// `max(required_frames, 5)` frames (default `3 of 5`).
    pub fn new(required_frames: usize) -> Self {
        let req = required_frames.max(1);
        let window = if req == 1 {
            1
        } else {
            req.max(DEFAULT_CONSENSUS_WINDOW)
        };
        Self::with_window(req, window)
    }

    /// Creates a sliding-window tracker with explicit `required_frames` out of `window_size`.
    pub fn with_window(required_frames: usize, window_size: usize) -> Self {
        let req = required_frames.max(1);
        let win = window_size.max(req);
        Self {
            required_frames: req,
            window_size: win,
            history: VecDeque::with_capacity(win),
        }
    }

    /// Hard-resets the entire sliding window (used on lost face, spoof, or static photo).
    pub fn reset(&mut self) {
        self.history.clear();
    }

    #[inline]
    pub fn required_frames(&self) -> usize {
        self.required_frames
    }

    #[inline]
    pub fn window_size(&self) -> usize {
        self.window_size
    }

    /// Pushes a missed frame (`None`) into the sliding window without wiping prior passing frames.
    pub fn record_miss(&mut self) {
        self.push_entry(None);
    }

    /// Records a frame that passed liveness and identity match with `similarity`.
    pub fn record_pass(&mut self, similarity: f32) -> ConsensusStatus {
        self.push_entry(Some(similarity));

        let mut passes = 0usize;
        let mut sim_sum = 0.0_f32;
        let mut best_sim = 0.0_f32;
        for sim in self.history.iter().flatten() {
            passes += 1;
            sim_sum += *sim;
            best_sim = best_sim.max(*sim);
        }

        if passes >= self.required_frames {
            ConsensusStatus::Confirmed {
                frames: passes,
                best_similarity: best_sim,
                mean_similarity: sim_sum / passes as f32,
            }
        } else {
            ConsensusStatus::Pending {
                streak: passes,
                required: self.required_frames,
                similarity,
            }
        }
    }

    #[inline]
    fn push_entry(&mut self, entry: Option<f32>) {
        if self.history.len() >= self.window_size {
            self.history.pop_front();
        }
        self.history.push_back(entry);
    }
}

#[cfg(test)]
mod tests {
    use faceunlock_core::{BoundingBox, FaceLandmarks5};

    use super::*;

    fn det_with_shift_and_nose(dx: f32, dy: f32, nose_dx: f32, nose_dy: f32) -> FaceDetection {
        FaceDetection {
            bbox: BoundingBox::new(100.0 + dx, 100.0 + dy, 120.0, 150.0),
            score: 0.99,
            landmarks: FaceLandmarks5 {
                left_eye: Point2D::new(135.0 + dx, 145.0 + dy),
                right_eye: Point2D::new(185.0 + dx, 145.0 + dy),
                nose: Point2D::new(160.0 + dx + nose_dx, 175.0 + dy + nose_dy),
                left_mouth: Point2D::new(140.0 + dx, 210.0 + dy),
                right_mouth: Point2D::new(180.0 + dx, 210.0 + dy),
            },
        }
    }

    #[test]
    fn rejects_completely_frozen_tripod_photo() {
        let mut checker = NonRigidParallaxChecker::new(ParallaxConfig::default());
        let static_det = det_with_shift_and_nose(0.0, 0.0, 0.0, 0.0);
        for i in 1..=3 {
            assert_eq!(
                checker.update(&static_det),
                ParallaxVerdict::Buffering {
                    collected: i,
                    required: 4
                }
            );
        }
        assert!(checker.update(&static_det).is_rigid_static());
    }

    #[test]
    fn rejects_rigid_translating_2d_photo() {
        let mut checker = NonRigidParallaxChecker::new(ParallaxConfig::default());
        // Photo moves 12px horizontally across 4 frames (global_shift = 0.24 IOD),
        // but nose-eye and nose-mouth internal geometry is completely rigid.
        let mut last = ParallaxVerdict::Buffering {
            collected: 0,
            required: 4,
        };
        for step in 0..4 {
            let det = det_with_shift_and_nose(step as f32 * 4.0, 0.0, 0.0, 0.0);
            last = checker.update(&det);
        }
        assert!(
            last.is_rigid_static(),
            "expected rigid static, got {last:?}"
        );
    }

    #[test]
    fn accepts_live_face_with_natural_3d_parallax_micro_variation() {
        let mut checker = NonRigidParallaxChecker::new(ParallaxConfig::default());
        // Slight head micro-yaw/pitch shifts nose relative to eyes/mouth by ~1-2px.
        let offsets = [(0.0, 0.0), (0.6, 0.2), (1.3, 0.4), (0.8, -0.3)];
        let mut last = ParallaxVerdict::Buffering {
            collected: 0,
            required: 4,
        };
        for (i, (nx, ny)) in offsets.into_iter().enumerate() {
            let det = det_with_shift_and_nose(i as f32 * 1.5, 0.0, nx, ny);
            last = checker.update(&det);
        }
        assert!(last.is_live(), "expected non-rigid live, got {last:?}");
    }

    #[test]
    fn sliding_window_consensus_allows_single_missed_frame_in_three_of_five() {
        let mut tracker = ConsensusTracker::new(3);
        assert_eq!(tracker.window_size(), 5);

        assert!(matches!(
            tracker.record_pass(0.80),
            ConsensusStatus::Pending {
                streak: 1,
                required: 3,
                ..
            }
        ));
        assert!(matches!(
            tracker.record_pass(0.82),
            ConsensusStatus::Pending {
                streak: 2,
                required: 3,
                ..
            }
        ));
        // A single momentary miss (e.g. glance or blink) does NOT wipe the 2 passes.
        tracker.record_miss();
        match tracker.record_pass(0.86) {
            ConsensusStatus::Confirmed {
                frames,
                best_similarity,
                mean_similarity,
            } => {
                assert_eq!(frames, 3);
                assert!((best_similarity - 0.86).abs() < 1e-6);
                assert!((mean_similarity - (0.80 + 0.82 + 0.86) / 3.0).abs() < 1e-5);
            }
            other => panic!("expected Confirmed on 3-of-5 window, got {other:?}"),
        }

        // Hard reset (e.g. spoof or lost face) clears the entire window.
        tracker.reset();
        assert!(matches!(
            tracker.record_pass(0.85),
            ConsensusStatus::Pending {
                streak: 1,
                required: 3,
                ..
            }
        ));
    }

    #[test]
    fn high_liveness_and_3d_parallax_compensates_similarity_threshold() {
        let live_parallax = ParallaxVerdict::NonRigidLive {
            internal_span: 0.02,
            global_shift: 0.01,
        };
        let buffering = ParallaxVerdict::Buffering {
            collected: 2,
            required: 4,
        };
        let high_live = LivenessScore::from_probabilities(0.02, 0.95, 0.03).unwrap();
        let border_live = LivenessScore::from_probabilities(0.05, 0.91, 0.04).unwrap();

        // High MiniFASNet (>= 0.93) + live 3D parallax -> relaxes 0.72 down to 0.68.
        let relaxed = effective_match_threshold(
            0.72,
            HIGH_LIVENESS_COMPENSATION_THRESHOLD,
            HIGH_LIVENESS_MATCH_THRESHOLD,
            Some(high_live),
            live_parallax,
        );
        assert!((relaxed - 0.68).abs() < 1e-6);

        // Below 0.93 or parallax still buffering -> stays strictly at base threshold 0.72.
        assert!(
            (effective_match_threshold(
                0.72,
                HIGH_LIVENESS_COMPENSATION_THRESHOLD,
                HIGH_LIVENESS_MATCH_THRESHOLD,
                Some(border_live),
                live_parallax,
            ) - 0.72)
                .abs()
                < 1e-6
        );
        assert!(
            (effective_match_threshold(
                0.72,
                HIGH_LIVENESS_COMPENSATION_THRESHOLD,
                HIGH_LIVENESS_MATCH_THRESHOLD,
                Some(high_live),
                buffering,
            ) - 0.72)
                .abs()
                < 1e-6
        );
    }
}
