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

use std::time::Instant;

use faceunlock_core::{Embedding, FaceDetection};

use crate::blink::{BlinkConfig, BlinkObservation, BlinkVerifier};
use crate::error::VisionError;
use crate::frame::Frame;
use crate::temporal::{
    ConsensusStatus, ConsensusTracker, NonRigidParallaxChecker, ParallaxConfig, ParallaxVerdict,
};
use crate::traits::{
    FaceDetector, FaceEmbedder, FrameSource, LandmarkDetector, LivenessDetector, LivenessScore,
};

/// Anti-spoofing policy selected for authentication.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LivenessPolicy {
    /// Passive MiniFASNet + 4-frame non-rigid 3D parallax + 3-frame consensus (hands-free).
    #[default]
    Passive,
    /// Active eye-point blink check + 4-frame non-rigid parallax + 3-frame consensus.
    Blink,
    /// Layered protection: MiniFASNet + active blink + 4-frame non-rigid parallax + 3-frame consensus.
    PassiveAndBlink,
}

/// Thresholds governing authentication evaluation.
#[derive(Debug, Clone, Copy)]
pub struct AuthPipelineConfig {
    /// Minimum BT.601 frame luminance `Y` before flagging low light (default `40.0`).
    pub min_luminance: f32,
    /// Minimum MiniFASNet ensemble `Real` probability required before identity matching (default `0.90`).
    pub liveness_threshold: f32,
    /// Minimum cosine similarity against enrolled embeddings required for match (default `0.72`).
    pub match_threshold: f32,
    /// Consecutive passing frames required before unlocking (default `3`, ~90 ms).
    pub consensus_frames: usize,
    /// Enable the 4-frame YuNet 5-landmark non-rigid / 3D parallax check (~120 ms, default `true`).
    pub enable_parallax_check: bool,
    /// Configuration for the 4-frame non-rigid / 3D parallax verifier.
    pub parallax: ParallaxConfig,
    /// Anti-spoofing policy (`Passive`, `Blink`, or `PassiveAndBlink`).
    pub liveness_policy: LivenessPolicy,
    /// EAR thresholds and timeout window used when optional blink verification is enabled.
    pub blink: BlinkConfig,
}

impl Default for AuthPipelineConfig {
    fn default() -> Self {
        Self {
            min_luminance: 40.0,
            liveness_threshold: 0.90,
            match_threshold: 0.72,
            consensus_frames: 3,
            enable_parallax_check: true,
            parallax: ParallaxConfig::default(),
            liveness_policy: LivenessPolicy::Passive,
            blink: BlinkConfig::default(),
        }
    }
}

/// Outcome of evaluating one frame through the anti-spoofing + recognition pipeline.
#[derive(Debug, Clone, PartialEq)]
pub enum FrameAuthOutcome {
    /// Frame average luminance fell below `min_luminance`.
    LowLight { luminance: f32 },
    /// No face was detected in the frame.
    NoFace,
    /// A face was detected but rejected by passive anti-spoofing before identity matching.
    SpoofRejected {
        detection: FaceDetection,
        liveness: LivenessScore,
    },
    /// Rejected by the 4-frame non-rigid / 3D parallax check (static or rigid planar photo).
    RigidStaticRejected {
        detection: FaceDetection,
        internal_span: f32,
        global_shift: f32,
    },
    /// Active blink liveness is enabled and awaiting a symmetrical multi-frame blink.
    AwaitingBlink {
        detection: FaceDetection,
        liveness: Option<LivenessScore>,
        blink: BlinkObservation,
    },
    /// Frame passed liveness and cosine similarity; waiting for multi-frame consensus / 4-frame parallax.
    AwaitingConsensus {
        detection: FaceDetection,
        liveness: Option<LivenessScore>,
        streak: usize,
        required: usize,
        similarity: f32,
        parallax: ParallaxVerdict,
    },
    /// Liveness passed, but no enrolled embedding met `match_threshold`.
    IdentityRejected {
        detection: FaceDetection,
        liveness: Option<LivenessScore>,
        best_similarity: Option<f32>,
    },
    /// Liveness, non-rigid 3D parallax, and 3-frame consecutive identity consensus all passed.
    Authenticated {
        detection: FaceDetection,
        liveness: Option<LivenessScore>,
        best_similarity: f32,
    },
}

impl FrameAuthOutcome {
    #[inline]
    pub fn is_authenticated(&self) -> bool {
        matches!(self, Self::Authenticated { .. })
    }
}

/// Composable passive authentication pipeline enforcing **Anti-Spoofing First**,
/// **4-Frame Non-Rigid 3D Parallax**, and **3-Frame Consecutive Consensus**:
/// `Luminance -> YuNet 5-Landmark Detection -> 4-Frame Parallax -> MiniFASNet (>=0.90) -> 112x112 Alignment -> MobileFaceNet (>=0.72 x 3 frames)`.
pub struct AuthPipeline<D, L, E> {
    detector: D,
    liveness: L,
    embedder: E,
    parallax: NonRigidParallaxChecker,
    consensus: ConsensusTracker,
    config: AuthPipelineConfig,
}

impl<D, L, E> AuthPipeline<D, L, E>
where
    D: FaceDetector,
    L: LivenessDetector,
    E: FaceEmbedder,
{
    pub fn new(detector: D, liveness: L, embedder: E, config: AuthPipelineConfig) -> Self {
        Self {
            detector,
            liveness,
            embedder,
            parallax: NonRigidParallaxChecker::new(config.parallax),
            consensus: ConsensusTracker::new(config.consensus_frames),
            config,
        }
    }

    /// Resets multi-frame parallax and consensus buffers between authentication attempts.
    pub fn reset(&mut self) {
        self.parallax.reset();
        self.consensus.reset();
    }

    /// Evaluates a single RGB [`Frame`] against a user's enrolled embeddings.
    pub fn evaluate_frame(
        &mut self,
        frame: &Frame,
        enrolled: &[Embedding],
    ) -> Result<FrameAuthOutcome, VisionError> {
        let luminance = frame.mean_luminance();
        if luminance < self.config.min_luminance {
            self.consensus.reset();
            return Ok(FrameAuthOutcome::LowLight { luminance });
        }

        let Some(detection) = self.detector.detect_largest(frame)? else {
            self.reset();
            return Ok(FrameAuthOutcome::NoFace);
        };

        // 4-frame non-rigid / 3D parallax check (blocks frozen or rigidly translating photos).
        let parallax_verdict = if self.config.enable_parallax_check {
            let verdict = self.parallax.update(&detection);
            if let ParallaxVerdict::RigidStatic {
                internal_span,
                global_shift,
            } = verdict
            {
                self.consensus.reset();
                return Ok(FrameAuthOutcome::RigidStaticRejected {
                    detection,
                    internal_span,
                    global_shift,
                });
            }
            verdict
        } else {
            ParallaxVerdict::NonRigidLive {
                internal_span: 0.0,
                global_shift: 0.0,
            }
        };

        // Anti-Spoofing First: reject photo/screen replays before identity feature extraction.
        let liveness = self.liveness.assess(frame, &detection.bbox)?;
        if !liveness.is_live(self.config.liveness_threshold) {
            self.consensus.reset();
            return Ok(FrameAuthOutcome::SpoofRejected {
                detection,
                liveness,
            });
        }

        match_with_consensus(
            &mut self.embedder,
            &mut self.consensus,
            frame,
            detection,
            Some(liveness),
            parallax_verdict,
            enrolled,
            self.config.match_threshold,
        )
    }

    /// Captures the next frame from `source` and evaluates it against `enrolled`.
    pub fn evaluate_next_frame<S: FrameSource>(
        &mut self,
        source: &mut S,
        enrolled: &[Embedding],
    ) -> Result<FrameAuthOutcome, VisionError> {
        let frame = source.capture_frame()?;
        self.evaluate_frame(&frame, enrolled)
    }
}

/// Stateful authentication pipeline supporting active blink verification (`Blink` or
/// `PassiveAndBlink`), 4-frame non-rigid 3D parallax, and 3-frame consecutive consensus.
pub struct BlinkAuthPipeline<D, M, E, L> {
    detector: D,
    landmarks: M,
    embedder: E,
    passive: Option<L>,
    blink: BlinkVerifier,
    parallax: NonRigidParallaxChecker,
    consensus: ConsensusTracker,
    config: AuthPipelineConfig,
}

impl<D, M, E, L> BlinkAuthPipeline<D, M, E, L>
where
    D: FaceDetector,
    M: LandmarkDetector,
    E: FaceEmbedder,
    L: LivenessDetector,
{
    /// Creates a blink-capable authentication pipeline.
    ///
    /// Pass `passive = Some(ensemble)` with [`LivenessPolicy::PassiveAndBlink`], or
    /// `passive = None` with [`LivenessPolicy::Blink`].
    pub fn new(
        detector: D,
        landmarks: M,
        embedder: E,
        passive: Option<L>,
        config: AuthPipelineConfig,
    ) -> Self {
        let blink = BlinkVerifier::new(config.blink);
        Self {
            detector,
            landmarks,
            embedder,
            passive,
            blink,
            parallax: NonRigidParallaxChecker::new(config.parallax),
            consensus: ConsensusTracker::new(config.consensus_frames),
            config,
        }
    }

    /// Resets blink, parallax, and consensus state machines between authentication attempts.
    pub fn reset(&mut self) {
        self.blink.reset();
        self.parallax.reset();
        self.consensus.reset();
    }

    /// Evaluates one frame at timestamp `now` against `enrolled`.
    pub fn evaluate_frame(
        &mut self,
        frame: &Frame,
        enrolled: &[Embedding],
        now: Instant,
    ) -> Result<FrameAuthOutcome, VisionError> {
        let luminance = frame.mean_luminance();
        if luminance < self.config.min_luminance {
            self.consensus.reset();
            return Ok(FrameAuthOutcome::LowLight { luminance });
        }

        let Some(detection) = self.detector.detect_largest(frame)? else {
            self.reset();
            return Ok(FrameAuthOutcome::NoFace);
        };

        let parallax_verdict = if self.config.enable_parallax_check {
            let verdict = self.parallax.update(&detection);
            if let ParallaxVerdict::RigidStatic {
                internal_span,
                global_shift,
            } = verdict
            {
                self.consensus.reset();
                return Ok(FrameAuthOutcome::RigidStaticRejected {
                    detection,
                    internal_span,
                    global_shift,
                });
            }
            verdict
        } else {
            ParallaxVerdict::NonRigidLive {
                internal_span: 0.0,
                global_shift: 0.0,
            }
        };

        let mut passive_score = None;
        if matches!(
            self.config.liveness_policy,
            LivenessPolicy::Passive | LivenessPolicy::PassiveAndBlink
        ) && let Some(ref mut liveness) = self.passive
        {
            let score = liveness.assess(frame, &detection.bbox)?;
            if !score.is_live(self.config.liveness_threshold) {
                self.reset();
                return Ok(FrameAuthOutcome::SpoofRejected {
                    detection,
                    liveness: score,
                });
            }
            passive_score = Some(score);
        }

        if matches!(
            self.config.liveness_policy,
            LivenessPolicy::Blink | LivenessPolicy::PassiveAndBlink
        ) {
            let lm = self.landmarks.detect_landmarks(frame, &detection)?;
            let blink = self.blink.update_from_landmarks(&lm, now);
            if !blink.state.is_verified() {
                self.consensus.reset();
                return Ok(FrameAuthOutcome::AwaitingBlink {
                    detection,
                    liveness: passive_score,
                    blink,
                });
            }
        }

        match_with_consensus(
            &mut self.embedder,
            &mut self.consensus,
            frame,
            detection,
            passive_score,
            parallax_verdict,
            enrolled,
            self.config.match_threshold,
        )
    }

    /// Captures the next frame from `source` and evaluates it at `Instant::now()`.
    pub fn evaluate_next_frame<S: FrameSource>(
        &mut self,
        source: &mut S,
        enrolled: &[Embedding],
    ) -> Result<FrameAuthOutcome, VisionError> {
        let frame = source.capture_frame()?;
        self.evaluate_frame(&frame, enrolled, Instant::now())
    }
}

#[allow(clippy::too_many_arguments)]
fn match_with_consensus<E: FaceEmbedder>(
    embedder: &mut E,
    consensus: &mut ConsensusTracker,
    frame: &Frame,
    detection: FaceDetection,
    liveness: Option<LivenessScore>,
    parallax: ParallaxVerdict,
    enrolled: &[Embedding],
    match_threshold: f32,
) -> Result<FrameAuthOutcome, VisionError> {
    let aligned = frame.align_face_112(&detection)?;
    let live_embedding = embedder.extract(&aligned)?;
    let best_similarity = live_embedding.best_match_score(enrolled)?;

    if let Some(sim) = best_similarity
        && sim >= match_threshold
    {
        match consensus.record_pass(sim) {
            ConsensusStatus::Confirmed {
                best_similarity: peak_sim,
                ..
            } if parallax.is_live() => {
                return Ok(FrameAuthOutcome::Authenticated {
                    detection,
                    liveness,
                    best_similarity: peak_sim,
                });
            }
            ConsensusStatus::Confirmed { frames, .. } => {
                return Ok(FrameAuthOutcome::AwaitingConsensus {
                    detection,
                    liveness,
                    streak: frames,
                    required: consensus.required_frames(),
                    similarity: sim,
                    parallax,
                });
            }
            ConsensusStatus::Pending {
                streak, required, ..
            } => {
                return Ok(FrameAuthOutcome::AwaitingConsensus {
                    detection,
                    liveness,
                    streak,
                    required,
                    similarity: sim,
                    parallax,
                });
            }
        }
    }

    consensus.reset();
    Ok(FrameAuthOutcome::IdentityRejected {
        detection,
        liveness,
        best_similarity,
    })
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::blink::BlinkState;
    use faceunlock_core::{
        ARCFACE_REF_112, BoundingBox, FACEMESH_LANDMARK_COUNT, FaceLandmarks5, FaceMesh468,
    };

    struct SequenceDetector {
        detections: Vec<FaceDetection>,
        idx: usize,
    }

    impl SequenceDetector {
        fn static_face(det: FaceDetection) -> Self {
            Self {
                detections: vec![det],
                idx: 0,
            }
        }

        fn live_micro_motion() -> Self {
            let offsets = [
                (0.0, 0.0),
                (0.7, 0.3),
                (1.4, 0.5),
                (0.9, -0.3),
                (0.3, 0.2),
                (1.1, 0.4),
                (0.6, -0.2),
            ];
            let detections = offsets
                .into_iter()
                .map(|(nx, ny)| {
                    let mut pts = ARCFACE_REF_112;
                    pts[2][0] += nx;
                    pts[2][1] += ny;
                    FaceDetection {
                        bbox: BoundingBox::new(50.0, 50.0, 120.0, 120.0),
                        landmarks: FaceLandmarks5::from_array(pts),
                        score: 0.96,
                    }
                })
                .collect();
            Self { detections, idx: 0 }
        }
    }

    impl FaceDetector for SequenceDetector {
        fn detect(&mut self, _frame: &Frame) -> Result<Vec<FaceDetection>, VisionError> {
            let det = self.detections[self.idx.min(self.detections.len() - 1)];
            self.idx += 1;
            Ok(vec![det])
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

    struct SequenceLandmarks {
        openings: Vec<f32>,
        idx: usize,
    }

    impl LandmarkDetector for SequenceLandmarks {
        fn detect_landmarks(
            &mut self,
            _frame: &Frame,
            _detection: &FaceDetection,
        ) -> Result<FaceMesh468, VisionError> {
            let opening = self.openings[self.idx.min(self.openings.len() - 1)];
            self.idx += 1;

            let mut xyz = vec![0.0_f32; FACEMESH_LANDMARK_COUNT * 3];
            let mut set = |idx: usize, x: f32, y: f32| {
                xyz[3 * idx] = x;
                xyz[3 * idx + 1] = y;
            };

            set(33, 10.0, 50.0);
            set(160, 16.0, 50.0 - opening * 0.5);
            set(159, 20.0, 50.0 - opening * 0.5);
            set(158, 24.0, 50.0 - opening * 0.5);
            set(133, 30.0, 50.0);
            set(153, 24.0, 50.0 + opening * 0.5);
            set(145, 20.0, 50.0 + opening * 0.5);
            set(144, 16.0, 50.0 + opening * 0.5);

            set(362, 60.0, 50.0);
            set(385, 66.0, 50.0 - opening * 0.5);
            set(386, 70.0, 50.0 - opening * 0.5);
            set(387, 74.0, 50.0 - opening * 0.5);
            set(263, 80.0, 50.0);
            set(373, 74.0, 50.0 + opening * 0.5);
            set(374, 70.0, 50.0 + opening * 0.5);
            set(380, 66.0, 50.0 + opening * 0.5);

            set(1, 45.0, 80.0);
            Ok(FaceMesh468::from_flat_xyz(&xyz).unwrap())
        }
    }

    struct CountingEmbedder {
        embedding: Embedding,
        calls: usize,
    }

    impl FaceEmbedder for CountingEmbedder {
        fn extract(&mut self, _aligned_face: &Frame) -> Result<Embedding, VisionError> {
            self.calls += 1;
            Ok(self.embedding.clone())
        }
    }

    fn sample_face() -> FaceDetection {
        FaceDetection {
            bbox: BoundingBox::new(50.0, 50.0, 120.0, 120.0),
            landmarks: FaceLandmarks5::from_array(ARCFACE_REF_112),
            score: 0.96,
        }
    }

    #[test]
    fn spoof_rejected_before_embedder_runs() {
        let frame = Frame::from_rgb(320, 240, vec![160u8; 320 * 240 * 3]).unwrap();
        let enrolled = vec![Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap()];

        let detector = SequenceDetector::live_micro_motion();
        let liveness = StubLiveness(LivenessScore::from_probabilities(0.70, 0.20, 0.10).unwrap());
        let embedder = CountingEmbedder {
            embedding: Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap(),
            calls: 0,
        };

        let mut pipeline =
            AuthPipeline::new(detector, liveness, embedder, AuthPipelineConfig::default());
        let outcome = pipeline.evaluate_frame(&frame, &enrolled).unwrap();

        assert!(matches!(outcome, FrameAuthOutcome::SpoofRejected { .. }));
        assert_eq!(
            pipeline.embedder.calls, 0,
            "embedder must never run when anti-spoofing rejects a frame"
        );
    }

    #[test]
    fn frozen_static_photo_is_rejected_on_fourth_frame_even_with_high_liveness() {
        let frame = Frame::from_rgb(320, 240, vec![160u8; 320 * 240 * 3]).unwrap();
        let enrolled = vec![Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap()];

        let detector = SequenceDetector::static_face(sample_face());
        let liveness = StubLiveness(LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap());
        let embedder = CountingEmbedder {
            embedding: Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap(),
            calls: 0,
        };

        let mut pipeline =
            AuthPipeline::new(detector, liveness, embedder, AuthPipelineConfig::default());
        for _ in 0..3 {
            let outcome = pipeline.evaluate_frame(&frame, &enrolled).unwrap();
            assert!(
                matches!(outcome, FrameAuthOutcome::AwaitingConsensus { .. }),
                "must not unlock before 4-frame non-rigid check finishes; got {outcome:?}"
            );
        }
        let fourth = pipeline.evaluate_frame(&frame, &enrolled).unwrap();
        assert!(
            matches!(fourth, FrameAuthOutcome::RigidStaticRejected { .. }),
            "4th static frame must be rejected as RigidStatic, got {fourth:?}"
        );
    }

    #[test]
    fn live_matching_face_authenticates_after_consensus_and_parallax_window() {
        let frame = Frame::from_rgb(320, 240, vec![160u8; 320 * 240 * 3]).unwrap();
        let enrolled = vec![Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap()];

        let detector = SequenceDetector::live_micro_motion();
        let liveness = StubLiveness(LivenessScore::from_probabilities(0.02, 0.96, 0.02).unwrap());
        let embedder = CountingEmbedder {
            embedding: Embedding::from_raw(&[0.98, 0.2, 0.0]).unwrap(),
            calls: 0,
        };

        let mut pipeline =
            AuthPipeline::new(detector, liveness, embedder, AuthPipelineConfig::default());

        // Frames 1..3 build 3-frame consensus while 4-frame parallax is still buffering.
        for _ in 0..3 {
            let out = pipeline.evaluate_frame(&frame, &enrolled).unwrap();
            assert!(!out.is_authenticated());
        }
        // Frame 4 completes the 4-frame non-rigid parallax window with >=3 consecutive matches.
        let outcome = pipeline.evaluate_frame(&frame, &enrolled).unwrap();
        assert!(outcome.is_authenticated());
        assert_eq!(pipeline.embedder.calls, 4);
    }

    #[test]
    fn low_light_frame_short_circuits() {
        let dark = Frame::from_rgb(320, 240, vec![15u8; 320 * 240 * 3]).unwrap();
        let enrolled = vec![Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap()];

        let detector = SequenceDetector::live_micro_motion();
        let liveness = StubLiveness(LivenessScore::from_probabilities(0.0, 1.0, 0.0).unwrap());
        let embedder = CountingEmbedder {
            embedding: Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap(),
            calls: 0,
        };

        let mut pipeline =
            AuthPipeline::new(detector, liveness, embedder, AuthPipelineConfig::default());
        let outcome = pipeline.evaluate_frame(&dark, &enrolled).unwrap();

        assert!(matches!(outcome, FrameAuthOutcome::LowLight { .. }));
        assert_eq!(pipeline.embedder.calls, 0);
    }

    #[test]
    fn blink_auth_blocks_static_photo_and_unlocks_after_blink_plus_consensus() {
        let frame = Frame::from_rgb(320, 240, vec![160u8; 320 * 240 * 3]).unwrap();
        let enrolled = vec![Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap()];

        let cfg = AuthPipelineConfig {
            liveness_policy: LivenessPolicy::Blink,
            blink: BlinkConfig {
                baseline_frames: 2,
                ..BlinkConfig::default()
            },
            ..AuthPipelineConfig::default()
        };
        let mut pipeline = BlinkAuthPipeline::new(
            SequenceDetector::live_micro_motion(),
            SequenceLandmarks {
                // 2 calibration frames + 1 deep closed frame + 3 open frames for consensus
                openings: vec![6.0, 6.0, 2.0, 6.0, 6.0, 6.0],
                idx: 0,
            },
            CountingEmbedder {
                embedding: Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap(),
                calls: 0,
            },
            None::<StubLiveness>,
            cfg,
        );

        let t0 = Instant::now();
        assert!(matches!(
            pipeline.evaluate_frame(&frame, &enrolled, t0).unwrap(),
            FrameAuthOutcome::AwaitingBlink {
                blink: BlinkObservation {
                    state: BlinkState::Calibrating { samples: 1 },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(
            pipeline
                .evaluate_frame(&frame, &enrolled, t0 + Duration::from_millis(33))
                .unwrap(),
            FrameAuthOutcome::AwaitingBlink {
                blink: BlinkObservation {
                    state: BlinkState::EyesClosed { closed_frames: 0 },
                    ..
                },
                ..
            }
        ));
        assert!(matches!(
            pipeline
                .evaluate_frame(&frame, &enrolled, t0 + Duration::from_millis(66))
                .unwrap(),
            FrameAuthOutcome::AwaitingBlink {
                blink: BlinkObservation {
                    state: BlinkState::EyesClosed { closed_frames: 2 },
                    ..
                },
                ..
            }
        ));
        assert_eq!(pipeline.embedder.calls, 0);

        // Frame 4: blink verified -> consensus 1/3
        let f4 = pipeline
            .evaluate_frame(&frame, &enrolled, t0 + Duration::from_millis(100))
            .unwrap();
        assert!(matches!(
            f4,
            FrameAuthOutcome::AwaitingConsensus {
                streak: 1,
                required: 3,
                ..
            }
        ));

        // Frame 5: consensus 2/3
        let f5 = pipeline
            .evaluate_frame(&frame, &enrolled, t0 + Duration::from_millis(133))
            .unwrap();
        assert!(matches!(
            f5,
            FrameAuthOutcome::AwaitingConsensus {
                streak: 2,
                required: 3,
                ..
            }
        ));

        // Frame 6: consensus 3/3 + 4-frame non-rigid parallax live -> Authenticated!
        let f6 = pipeline
            .evaluate_frame(&frame, &enrolled, t0 + Duration::from_millis(166))
            .unwrap();
        assert!(f6.is_authenticated());
        assert_eq!(pipeline.embedder.calls, 3);
    }
}
