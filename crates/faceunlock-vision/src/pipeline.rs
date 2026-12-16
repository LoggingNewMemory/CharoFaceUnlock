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

use faceunlock_core::{Embedding, FaceDetection};

use crate::error::VisionError;
use crate::frame::Frame;
use crate::traits::{FaceDetector, FaceEmbedder, FrameSource, LivenessDetector, LivenessScore};

/// Thresholds governing single-frame authentication evaluation.
#[derive(Debug, Clone, Copy)]
pub struct AuthPipelineConfig {
    /// Minimum BT.601 frame luminance `Y` before flagging low light (default `40.0`).
    pub min_luminance: f32,
    /// Minimum MiniFASNet ensemble `Real` probability required before identity matching (default `0.85`).
    pub liveness_threshold: f32,
    /// Minimum cosine similarity against enrolled embeddings required for match (default `0.60`).
    pub match_threshold: f32,
}

impl Default for AuthPipelineConfig {
    fn default() -> Self {
        Self {
            min_luminance: 40.0,
            liveness_threshold: 0.85,
            match_threshold: 0.60,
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
    /// A face was detected but rejected by anti-spoofing before identity matching.
    SpoofRejected {
        detection: FaceDetection,
        liveness: LivenessScore,
    },
    /// Liveness passed, but no enrolled embedding met `match_threshold`.
    IdentityRejected {
        detection: FaceDetection,
        liveness: LivenessScore,
        best_similarity: Option<f32>,
    },
    /// Both liveness and identity similarity passed their thresholds.
    Authenticated {
        detection: FaceDetection,
        liveness: LivenessScore,
        best_similarity: f32,
    },
}

impl FrameAuthOutcome {
    #[inline]
    pub fn is_authenticated(&self) -> bool {
        matches!(self, Self::Authenticated { .. })
    }
}

/// Composable authentication pipeline enforcing **Anti-Spoofing First**:
/// `Luminance check -> Face detection -> Liveness ensemble -> 112x112 Alignment -> Identity match`.
pub struct AuthPipeline<D, L, E> {
    detector: D,
    liveness: L,
    embedder: E,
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
            config,
        }
    }

    /// Evaluates a single RGB [`Frame`] against a user's enrolled embeddings.
    pub fn evaluate_frame(
        &mut self,
        frame: &Frame,
        enrolled: &[Embedding],
    ) -> Result<FrameAuthOutcome, VisionError> {
        let luminance = frame.mean_luminance();
        if luminance < self.config.min_luminance {
            return Ok(FrameAuthOutcome::LowLight { luminance });
        }

        let Some(detection) = self.detector.detect_largest(frame)? else {
            return Ok(FrameAuthOutcome::NoFace);
        };

        // Anti-Spoofing First: reject photo/screen replays before identity feature extraction.
        let liveness = self.liveness.assess(frame, &detection.bbox)?;
        if !liveness.is_live(self.config.liveness_threshold) {
            return Ok(FrameAuthOutcome::SpoofRejected {
                detection,
                liveness,
            });
        }

        let aligned = frame.align_face_112(&detection)?;
        let live_embedding = self.embedder.extract(&aligned)?;
        let best_similarity = live_embedding.best_match_score(enrolled)?;

        if let Some(sim) = best_similarity
            && sim >= self.config.match_threshold
        {
            return Ok(FrameAuthOutcome::Authenticated {
                detection,
                liveness,
                best_similarity: sim,
            });
        }

        Ok(FrameAuthOutcome::IdentityRejected {
            detection,
            liveness,
            best_similarity,
        })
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

#[cfg(test)]
mod tests {
    use super::*;
    use faceunlock_core::{ARCFACE_REF_112, BoundingBox, FaceLandmarks5};

    struct StubDetector(Option<FaceDetection>);

    impl FaceDetector for StubDetector {
        fn detect(&mut self, _frame: &Frame) -> Result<Vec<FaceDetection>, VisionError> {
            Ok(self.0.into_iter().collect())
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

        let detector = StubDetector(Some(sample_face()));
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
    fn live_matching_face_authenticates() {
        let frame = Frame::from_rgb(320, 240, vec![160u8; 320 * 240 * 3]).unwrap();
        let enrolled = vec![Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap()];

        let detector = StubDetector(Some(sample_face()));
        let liveness = StubLiveness(LivenessScore::from_probabilities(0.02, 0.96, 0.02).unwrap());
        let embedder = CountingEmbedder {
            embedding: Embedding::from_raw(&[0.98, 0.2, 0.0]).unwrap(),
            calls: 0,
        };

        let mut pipeline =
            AuthPipeline::new(detector, liveness, embedder, AuthPipelineConfig::default());
        let outcome = pipeline.evaluate_frame(&frame, &enrolled).unwrap();

        assert!(outcome.is_authenticated());
        assert_eq!(pipeline.embedder.calls, 1);
    }

    #[test]
    fn low_light_frame_short_circuits() {
        let dark = Frame::from_rgb(320, 240, vec![15u8; 320 * 240 * 3]).unwrap();
        let enrolled = vec![Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap()];

        let detector = StubDetector(Some(sample_face()));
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
}
