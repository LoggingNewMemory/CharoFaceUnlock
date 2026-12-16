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

use faceunlock_core::{Appearance, EnrolledEmbedding, FaceDetection, HeadPose, PoseTarget};

use crate::blink::{EyeBlinkConfig, EyeBlinkObservation, EyeBlinkVerifier};
use crate::error::VisionError;
use crate::frame::Frame;
use crate::traits::{
    EyeStateClassifier, FaceDetector, FaceEmbedder, FrameSource, LandmarkDetector,
    LivenessDetector, LivenessScore,
};

/// Configuration for the multi-stage enrollment workflow.
#[derive(Debug, Clone, Copy)]
pub struct EnrollmentConfig {
    /// Minimum average frame luminance `Y` (default `40.0`).
    pub min_luminance: f32,
    /// Require MiniFASNet passive liveness check during framing (default `true`).
    pub require_passive_liveness: bool,
    /// Minimum MiniFASNet ensemble `Real` probability during enrollment (default `0.90`).
    pub min_liveness_real: f32,
    /// Consecutive centered & live framing frames required before starting blink check (default `3`).
    pub framing_stable_frames: usize,
    /// Max normalized distance of face center from frame center (default `0.25`, i.e. middle 50%).
    pub max_center_offset_ratio: f32,
    /// Minimum face box height relative to frame height so face is close enough (default `0.18`).
    pub min_face_height_ratio: f32,
    /// Number of embeddings captured per spatial pose (default `3`, yielding 15 total across 5 poses).
    pub frames_per_pose: usize,
    /// Minimum delay between consecutive embedding captures for the same pose (default `250ms`).
    pub min_sample_interval: Duration,
    /// Appearance tag applied to all embeddings captured in this session (`Standard` or `WithGlasses`).
    pub appearance: Appearance,
    /// Hysteresis eye-state blink verifier configuration used in State 1.
    pub blink: EyeBlinkConfig,
}

impl Default for EnrollmentConfig {
    fn default() -> Self {
        Self {
            min_luminance: 40.0,
            require_passive_liveness: true,
            min_liveness_real: 0.90,
            framing_stable_frames: 3,
            max_center_offset_ratio: 0.25,
            min_face_height_ratio: 0.18,
            frames_per_pose: 3,
            min_sample_interval: Duration::from_millis(250),
            appearance: Appearance::Standard,
            blink: EyeBlinkConfig::default(),
        }
    }
}

/// Active stage of the enrollment state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnrollmentStage {
    /// State 0: Single centered face passing passive anti-spoofing.
    FramingAndLiveness,
    /// State 1: Mandatory symmetrical EAR blink verification.
    BlinkVerification,
    /// State 2: Sequential 5-angle embedding capture (Center, Up, Down, Left, Right).
    PoseCapture {
        pose: PoseTarget,
        pose_index: usize,
        captured_for_pose: usize,
    },
    /// State 3: All 5 angles captured and ready for profile persistence.
    Complete,
}

/// Per-frame feedback emitted by [`EnrollmentSession`] for interactive CLI/UI guidance.
#[derive(Debug, Clone, PartialEq)]
pub enum EnrollmentStep {
    LowLight {
        luminance: f32,
    },
    NoFace,
    MultipleFaces {
        count: usize,
    },
    FaceTooSmall {
        height_ratio: f32,
    },
    FaceNotCentered {
        offset_x_ratio: f32,
        offset_y_ratio: f32,
    },
    SpoofRejected {
        liveness: LivenessScore,
    },
    FramingProgress {
        stable_frames: usize,
        required: usize,
        liveness: Option<LivenessScore>,
    },
    BlinkProgress {
        blink: EyeBlinkObservation,
    },
    BlinkVerified,
    PoseGuide {
        target: PoseTarget,
        current: HeadPose,
        captured: usize,
        required: usize,
        pose_index: usize,
        total_poses: usize,
    },
    PoseSampleCaptured {
        target: PoseTarget,
        current: HeadPose,
        captured: usize,
        required: usize,
        pose_index: usize,
        total_poses: usize,
    },
    Completed {
        entries: Vec<EnrolledEmbedding>,
    },
}

/// Stateful enrollment engine composing detection, anti-spoofing, FaceMesh head-pose
/// landmarks, batched eye-state CNN blink verification, and identity embedding extraction.
pub struct EnrollmentSession<D, L, M, C, E> {
    detector: D,
    liveness: Option<L>,
    landmarks: M,
    eye_state: C,
    embedder: E,
    blink: EyeBlinkVerifier,
    config: EnrollmentConfig,
    stage: EnrollmentStage,
    framing_streak: usize,
    last_capture_at: Option<Instant>,
    entries: Vec<EnrolledEmbedding>,
}

impl<D, L, M, C, E> EnrollmentSession<D, L, M, C, E>
where
    D: FaceDetector,
    L: LivenessDetector,
    M: LandmarkDetector,
    C: EyeStateClassifier,
    E: FaceEmbedder,
{
    pub fn new(
        detector: D,
        liveness: Option<L>,
        landmarks: M,
        eye_state: C,
        embedder: E,
        config: EnrollmentConfig,
    ) -> Self {
        let blink = EyeBlinkVerifier::new(config.blink);
        let capacity = PoseTarget::ALL.len() * config.frames_per_pose.max(1);
        Self {
            detector,
            liveness,
            landmarks,
            eye_state,
            embedder,
            blink,
            config,
            stage: EnrollmentStage::FramingAndLiveness,
            framing_streak: 0,
            last_capture_at: None,
            entries: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn stage(&self) -> EnrollmentStage {
        self.stage
    }

    /// Processes a single RGB [`Frame`] at timestamp `now` and returns interactive guidance.
    pub fn process_frame(
        &mut self,
        frame: &Frame,
        now: Instant,
    ) -> Result<EnrollmentStep, VisionError> {
        if self.stage == EnrollmentStage::Complete {
            return Ok(EnrollmentStep::Completed {
                entries: self.entries.clone(),
            });
        }

        let luminance = frame.mean_luminance();
        if luminance < self.config.min_luminance {
            self.framing_streak = 0;
            return Ok(EnrollmentStep::LowLight { luminance });
        }

        let detections = self.detector.detect(frame)?;
        if detections.is_empty() {
            self.framing_streak = 0;
            return Ok(EnrollmentStep::NoFace);
        }
        if detections.len() > 1 {
            self.framing_streak = 0;
            return Ok(EnrollmentStep::MultipleFaces {
                count: detections.len(),
            });
        }
        let face = detections[0];

        match self.stage {
            EnrollmentStage::FramingAndLiveness => self.step_framing(frame, &face),
            EnrollmentStage::BlinkVerification => self.step_blink(frame, &face, now),
            EnrollmentStage::PoseCapture {
                pose,
                pose_index,
                captured_for_pose,
            } => self.step_pose(frame, &face, pose, pose_index, captured_for_pose, now),
            EnrollmentStage::Complete => Ok(EnrollmentStep::Completed {
                entries: self.entries.clone(),
            }),
        }
    }

    /// Captures the next frame from `source` and advances the enrollment state machine.
    pub fn process_next_frame<S: FrameSource>(
        &mut self,
        source: &mut S,
    ) -> Result<EnrollmentStep, VisionError> {
        let frame = source.capture_frame()?;
        self.process_frame(&frame, Instant::now())
    }

    fn step_framing(
        &mut self,
        frame: &Frame,
        face: &FaceDetection,
    ) -> Result<EnrollmentStep, VisionError> {
        let fw = frame.width() as f32;
        let fh = frame.height() as f32;

        let height_ratio = face.bbox.height / fh;
        if height_ratio < self.config.min_face_height_ratio {
            self.framing_streak = 0;
            return Ok(EnrollmentStep::FaceTooSmall { height_ratio });
        }

        let center = face.bbox.center();
        let offset_x_ratio = (center.x - fw * 0.5) / fw;
        let offset_y_ratio = (center.y - fh * 0.5) / fh;
        if offset_x_ratio.abs() > self.config.max_center_offset_ratio
            || offset_y_ratio.abs() > self.config.max_center_offset_ratio
        {
            self.framing_streak = 0;
            return Ok(EnrollmentStep::FaceNotCentered {
                offset_x_ratio,
                offset_y_ratio,
            });
        }

        let mut passive_score = None;
        if self.config.require_passive_liveness
            && let Some(ref mut liveness) = self.liveness
        {
            let score = liveness.assess(frame, &face.bbox)?;
            if !score.is_live(self.config.min_liveness_real) {
                self.framing_streak = 0;
                return Ok(EnrollmentStep::SpoofRejected { liveness: score });
            }
            passive_score = Some(score);
        }

        self.framing_streak += 1;
        let required = self.config.framing_stable_frames.max(1);
        if self.framing_streak >= required {
            self.blink.reset();
            self.stage = EnrollmentStage::BlinkVerification;
        }

        Ok(EnrollmentStep::FramingProgress {
            stable_frames: self.framing_streak,
            required,
            liveness: passive_score,
        })
    }

    fn step_blink(
        &mut self,
        frame: &Frame,
        face: &FaceDetection,
        now: Instant,
    ) -> Result<EnrollmentStep, VisionError> {
        let aligned = frame.align_face_112(face)?;
        let probs = self.eye_state.classify_aligned(&aligned)?;
        let obs = self.blink.update(probs, face.landmarks.nose, now);
        if obs.state.is_verified() {
            self.stage = EnrollmentStage::PoseCapture {
                pose: PoseTarget::ALL[0],
                pose_index: 0,
                captured_for_pose: 0,
            };
            self.last_capture_at = None;
            return Ok(EnrollmentStep::BlinkVerified);
        }
        Ok(EnrollmentStep::BlinkProgress { blink: obs })
    }

    fn step_pose(
        &mut self,
        frame: &Frame,
        face: &FaceDetection,
        target: PoseTarget,
        pose_index: usize,
        captured_for_pose: usize,
        now: Instant,
    ) -> Result<EnrollmentStep, VisionError> {
        let mesh = self.landmarks.detect_landmarks(frame, face)?;
        let current = mesh.estimate_head_pose();
        let required = self.config.frames_per_pose.max(1);
        let total_poses = PoseTarget::ALL.len();

        let interval_ok = self.last_capture_at.is_none_or(|prev| {
            now.saturating_duration_since(prev) >= self.config.min_sample_interval
        });

        if !target.matches(current) || !interval_ok {
            return Ok(EnrollmentStep::PoseGuide {
                target,
                current,
                captured: captured_for_pose,
                required,
                pose_index,
                total_poses,
            });
        }

        // Capture L2-normalized 512-d embedding tagged with pose & appearance.
        let aligned = frame.align_face_112(face)?;
        let embedding = self.embedder.extract(&aligned)?;
        self.entries.push(EnrolledEmbedding::with_appearance(
            target,
            self.config.appearance,
            embedding,
        ));
        self.last_capture_at = Some(now);

        let next_captured = captured_for_pose + 1;
        if next_captured >= required {
            let next_pose_index = pose_index + 1;
            if next_pose_index >= total_poses {
                self.stage = EnrollmentStage::Complete;
                return Ok(EnrollmentStep::Completed {
                    entries: self.entries.clone(),
                });
            }
            self.stage = EnrollmentStage::PoseCapture {
                pose: PoseTarget::ALL[next_pose_index],
                pose_index: next_pose_index,
                captured_for_pose: 0,
            };
            self.last_capture_at = None;
        } else {
            self.stage = EnrollmentStage::PoseCapture {
                pose: target,
                pose_index,
                captured_for_pose: next_captured,
            };
        }

        Ok(EnrollmentStep::PoseSampleCaptured {
            target,
            current,
            captured: next_captured,
            required,
            pose_index,
            total_poses,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use faceunlock_core::{
        ARCFACE_REF_112, BoundingBox, Embedding, FACEMESH_LANDMARK_COUNT, FaceLandmarks5,
        FaceMesh468,
    };

    struct StubDetector(Vec<FaceDetection>);

    impl FaceDetector for StubDetector {
        fn detect(&mut self, _frame: &Frame) -> Result<Vec<FaceDetection>, VisionError> {
            Ok(self.0.clone())
        }
    }

    struct StubLiveness(LivenessScore);

    impl LivenessDetector for StubLiveness {
        fn assess(
            &mut self,
            _frame: &Frame,
            _bbox: &BoundingBox,
        ) -> Result<LivenessScore, VisionError> {
            Ok(self.0)
        }
    }

    struct StubEmbedder;

    impl FaceEmbedder for StubEmbedder {
        fn extract(&mut self, _aligned_face: &Frame) -> Result<Embedding, VisionError> {
            Ok(Embedding::from_raw(&[1.0, 2.0, 3.0]).unwrap())
        }
    }

    struct ScriptedEyeState {
        probs: Vec<(f32, f32)>,
        idx: usize,
    }

    impl EyeStateClassifier for ScriptedEyeState {
        fn classify_aligned(
            &mut self,
            _aligned_face: &Frame,
        ) -> Result<crate::traits::EyeOpenProbabilities, VisionError> {
            let (l, r) = self.probs[self.idx.min(self.probs.len() - 1)];
            self.idx += 1;
            crate::traits::EyeOpenProbabilities::new(l, r)
        }
    }

    struct ScriptedMesh {
        frames: Vec<(f32, f32, f32)>, // (eye_opening, yaw_dz, pitch_dz)
        idx: usize,
    }

    impl LandmarkDetector for ScriptedMesh {
        fn detect_landmarks(
            &mut self,
            _frame: &Frame,
            _detection: &FaceDetection,
        ) -> Result<FaceMesh468, VisionError> {
            let (opening, yaw_dz, pitch_dz) = self.frames[self.idx.min(self.frames.len() - 1)];
            self.idx += 1;

            let mut xyz = vec![0.0_f32; FACEMESH_LANDMARK_COUNT * 3];
            let mut set = |idx: usize, x: f32, y: f32, z: f32| {
                xyz[3 * idx] = x;
                xyz[3 * idx + 1] = y;
                xyz[3 * idx + 2] = z;
            };

            // Eyes (width 20 each, outer corners 33 & 263 separated by 100px horizontally)
            set(33, 100.0, 100.0, -yaw_dz * 0.5);
            set(160, 106.0, 100.0 - opening * 0.5, 0.0);
            set(159, 110.0, 100.0 - opening * 0.5, 0.0);
            set(158, 114.0, 100.0 - opening * 0.5, 0.0);
            set(133, 120.0, 100.0, 0.0);
            set(153, 114.0, 100.0 + opening * 0.5, 0.0);
            set(145, 110.0, 100.0 + opening * 0.5, 0.0);
            set(144, 106.0, 100.0 + opening * 0.5, 0.0);

            set(362, 180.0, 100.0, 0.0);
            set(385, 186.0, 100.0 - opening * 0.5, 0.0);
            set(386, 190.0, 100.0 - opening * 0.5, 0.0);
            set(387, 194.0, 100.0 - opening * 0.5, 0.0);
            set(263, 200.0, 100.0, yaw_dz * 0.5);
            set(373, 194.0, 100.0 + opening * 0.5, 0.0);
            set(374, 190.0, 100.0 + opening * 0.5, 0.0);
            set(380, 186.0, 100.0 + opening * 0.5, 0.0);

            // Cheeks (234 & 454 separated by 100px horizontally)
            set(234, 100.0, 120.0, -yaw_dz * 0.5);
            set(454, 200.0, 120.0, yaw_dz * 0.5);

            // Forehead (10) & Chin (152) separated by 100px vertically
            set(10, 150.0, 50.0, -pitch_dz * 0.5);
            set(152, 150.0, 150.0, pitch_dz * 0.5);

            // Nose tip
            set(1, 150.0, 115.0, -30.0);

            Ok(FaceMesh468::from_flat_xyz(&xyz).unwrap())
        }
    }

    fn centered_face() -> FaceDetection {
        FaceDetection {
            bbox: BoundingBox::new(220.0, 120.0, 200.0, 240.0),
            landmarks: FaceLandmarks5::from_array(ARCFACE_REF_112),
            score: 0.98,
        }
    }

    #[test]
    fn full_enrollment_state_machine_walks_all_stages() {
        let frame = Frame::from_rgb(640, 480, vec![160u8; 640 * 480 * 3]).unwrap();

        // Script for 5 poses (2 frames each): Center(0,0), Up(pitch_dz=-45 -> +24°), Down(+45 -> -24°), Left(yaw_dz=+45 -> -24°), Right(yaw_dz=-45 -> +24°)
        let mut script = Vec::new();
        for (yaw_dz, pitch_dz) in [
            (0.0, 0.0),   // Center
            (0.0, -45.0), // Up
            (0.0, 45.0),  // Down
            (45.0, 0.0),  // Left
            (-45.0, 0.0), // Right
        ] {
            script.push((6.0, yaw_dz, pitch_dz));
            script.push((6.0, yaw_dz, pitch_dz));
        }

        let cfg = EnrollmentConfig {
            framing_stable_frames: 2,
            frames_per_pose: 2,
            min_sample_interval: Duration::from_millis(50),
            blink: EyeBlinkConfig::default(),
            ..EnrollmentConfig::default()
        };

        let mut session = EnrollmentSession::new(
            StubDetector(vec![centered_face()]),
            Some(StubLiveness(
                LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap(),
            )),
            ScriptedMesh {
                frames: script,
                idx: 0,
            },
            ScriptedEyeState {
                probs: vec![(0.95, 0.94), (0.94, 0.93), (0.08, 0.12), (0.95, 0.94)],
                idx: 0,
            },
            StubEmbedder,
            cfg,
        );

        let t0 = Instant::now();
        // State 0: 2 framing frames
        assert!(matches!(
            session.process_frame(&frame, t0).unwrap(),
            EnrollmentStep::FramingProgress {
                stable_frames: 1,
                ..
            }
        ));
        assert!(matches!(
            session
                .process_frame(&frame, t0 + Duration::from_millis(33))
                .unwrap(),
            EnrollmentStep::FramingProgress {
                stable_frames: 2,
                ..
            }
        ));
        assert_eq!(session.stage(), EnrollmentStage::BlinkVerification);

        // State 1: Blink
        let mut t = t0 + Duration::from_millis(66);
        let mut blink_done = false;
        for _ in 0..10 {
            if matches!(
                session.process_frame(&frame, t).unwrap(),
                EnrollmentStep::BlinkVerified
            ) {
                blink_done = true;
                break;
            }
            t += Duration::from_millis(33);
        }
        assert!(blink_done, "blink should verify");
        assert!(matches!(
            session.stage(),
            EnrollmentStage::PoseCapture {
                pose: PoseTarget::Center,
                ..
            }
        ));

        // State 2: 5 poses x 2 samples = 10 enrolled embeddings
        let mut completed_entries = None;
        for _ in 0..20 {
            t += Duration::from_millis(100);
            if let EnrollmentStep::Completed { entries } = session.process_frame(&frame, t).unwrap()
            {
                completed_entries = Some(entries);
                break;
            }
        }

        let entries = completed_entries.expect("enrollment should complete");
        assert_eq!(entries.len(), 10);
        assert_eq!(entries[0].pose(), PoseTarget::Center);
        assert_eq!(entries[2].pose(), PoseTarget::Up);
        assert_eq!(entries[4].pose(), PoseTarget::Down);
        assert_eq!(entries[6].pose(), PoseTarget::Left);
        assert_eq!(entries[8].pose(), PoseTarget::Right);
    }
}
