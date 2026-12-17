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

use faceunlock_core::{BoundingBox, Embedding, FaceDetection, FaceMesh468};

use crate::error::VisionError;
use crate::frame::Frame;

/// Softmax anti-spoofing class probabilities `[Print, Real, Replay]` from MiniFASNet.
///
/// Invariant: probabilities are finite values in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LivenessScore {
    print: f32,
    real: f32,
    replay: f32,
}

impl LivenessScore {
    /// Applies a numerically stable softmax to 3 raw logits `[print, real, replay]`.
    pub fn from_logits(logits: [f32; 3]) -> Result<Self, VisionError> {
        if !logits.iter().all(|v| v.is_finite()) {
            return Err(VisionError::ModelIo(format!(
                "non-finite MiniFASNet logits: {logits:?}"
            )));
        }
        let max_logit = logits[0].max(logits[1]).max(logits[2]);
        let e0 = (logits[0] - max_logit).exp();
        let e1 = (logits[1] - max_logit).exp();
        let e2 = (logits[2] - max_logit).exp();
        let sum = e0 + e1 + e2;

        Ok(Self {
            print: e0 / sum,
            real: e1 / sum,
            replay: e2 / sum,
        })
    }

    /// Constructs a [`LivenessScore`] from validated probabilities in `[0.0, 1.0]`.
    pub fn from_probabilities(print: f32, real: f32, replay: f32) -> Result<Self, VisionError> {
        for (name, val) in [("print", print), ("real", real), ("replay", replay)] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(VisionError::ModelIo(format!(
                    "invalid liveness probability for {name}: {val}"
                )));
            }
        }
        Ok(Self {
            print,
            real,
            replay,
        })
    }

    /// Averages multiple model predictions into a single ensemble [`LivenessScore`].
    pub fn average(scores: &[Self]) -> Result<Self, VisionError> {
        if scores.is_empty() {
            return Err(VisionError::ModelIo(
                "cannot average an empty list of liveness scores".into(),
            ));
        }
        let n = scores.len() as f32;
        let (mut p, mut r, mut rep) = (0.0_f32, 0.0_f32, 0.0_f32);
        for s in scores {
            p += s.print;
            r += s.real;
            rep += s.replay;
        }
        Ok(Self {
            print: p / n,
            real: r / n,
            replay: rep / n,
        })
    }

    /// Returns `true` if the `Real` probability meets or exceeds `threshold`.
    #[inline]
    pub fn is_live(&self, threshold: f32) -> bool {
        self.real >= threshold
    }

    #[inline]
    pub fn print_probability(&self) -> f32 {
        self.print
    }

    #[inline]
    pub fn real_probability(&self) -> f32 {
        self.real
    }

    #[inline]
    pub fn replay_probability(&self) -> f32 {
        self.replay
    }
}

/// Abstraction over any live or synthetic RGB frame producer (e.g., V4L2 webcam, mock source).
pub trait FrameSource {
    /// Captures and returns the next RGB [`Frame`].
    fn capture_frame(&mut self) -> Result<Frame, VisionError>;

    /// Returns the active capture `(width, height)` in pixels.
    fn resolution(&self) -> (u32, u32);
}

/// Abstraction over any 5-landmark face detector (e.g., YuNet ONNX, mock detector).
pub trait FaceDetector {
    /// Detects all faces in `frame`, sorted by confidence descending.
    fn detect(&mut self, frame: &Frame) -> Result<Vec<FaceDetection>, VisionError>;

    /// Detects faces and returns the largest face by bounding-box area, if any.
    fn detect_largest(&mut self, frame: &Frame) -> Result<Option<FaceDetection>, VisionError> {
        let detections = self.detect(frame)?;
        Ok(detections.into_iter().max_by(|a, b| {
            a.bbox
                .area()
                .partial_cmp(&b.bbox.area())
                .unwrap_or(std::cmp::Ordering::Equal)
        }))
    }
}

/// Abstraction over any anti-spoofing / liveness model or ensemble.
pub trait LivenessDetector {
    /// Evaluates whether the face within `bbox` in `frame` is live or spoofed.
    fn assess(&mut self, frame: &Frame, bbox: &BoundingBox) -> Result<LivenessScore, VisionError>;

    /// Evaluates liveness with awareness of whether background bystanders are visible in `frame`.
    /// Multi-scale ensembles (e.g. `2.7x` v2 + `4.0x` v1se) use this to avoid false rejections
    /// when a bystander's face or shoulder bleeds into the wide `4.0x` crop while the tight
    /// `2.7x` crop strongly confirms a live foreground face.
    fn assess_with_context(
        &mut self,
        frame: &Frame,
        bbox: &BoundingBox,
        _bystanders_present: bool,
    ) -> Result<LivenessScore, VisionError> {
        self.assess(frame, bbox)
    }
}

/// Abstraction over any aligned-face identity feature extractor (e.g., MobileFaceNet).
pub trait FaceEmbedder {
    /// Extracts a unit-normalized identity [`Embedding`] from an aligned `112x112` RGB face.
    fn extract(&mut self, aligned_face: &Frame) -> Result<Embedding, VisionError>;
}

/// Abstraction over a 468-point 3D facial landmark detector (MediaPipe FaceMesh).
pub trait LandmarkDetector {
    /// Predicts 468 dense facial keypoints in image pixel coordinates for `detection`.
    fn detect_landmarks(
        &mut self,
        frame: &Frame,
        detection: &FaceDetection,
    ) -> Result<FaceMesh468, VisionError>;
}

/// Synchronized per-eye open probabilities in `[0.0, 1.0]` from a single batched inference pass.
///
/// Invariant: both `left` and `right` are finite values in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EyeOpenProbabilities {
    left: f32,
    right: f32,
}

impl EyeOpenProbabilities {
    /// Constructs validated per-eye open probabilities.
    pub fn new(left: f32, right: f32) -> Result<Self, VisionError> {
        for (name, val) in [("left", left), ("right", right)] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(VisionError::ModelIo(format!(
                    "invalid eye open probability for {name}: {val}"
                )));
            }
        }
        Ok(Self { left, right })
    }

    #[inline]
    pub fn left(&self) -> f32 {
        self.left
    }

    #[inline]
    pub fn right(&self) -> f32 {
        self.right
    }

    #[inline]
    pub fn average(&self) -> f32 {
        0.5 * (self.left + self.right)
    }

    /// Returns `true` when eyes appear awake / looking at the monitor in passive mode
    /// (average `P(open) >= threshold` and neither eye is fully shut below `0.25`).
    #[inline]
    pub fn is_passively_open(&self, threshold: f32) -> bool {
        self.average() >= threshold && self.left >= 0.25 && self.right >= 0.25
    }
}

/// Abstraction over a batched open/closed eye-state classifier operating directly
/// on an aligned `112x112` ArcFace face canvas (zero extra landmark geometry).
pub trait EyeStateClassifier {
    /// Classifies left and right eye openness synchronously from an aligned `112x112` RGB face.
    fn classify_aligned(
        &mut self,
        aligned_face: &Frame,
    ) -> Result<EyeOpenProbabilities, VisionError>;
}

/// Validated facial attribute assessment (`eyeglasses`, `mask`, `sunglasses`) in `[0.0, 1.0]`.
///
/// Invariant: all probabilities are finite values in `[0.0, 1.0]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlassesAssessment {
    eyeglasses: f32,
    mask: f32,
    sunglasses: f32,
}

impl GlassesAssessment {
    /// Constructs a validated [`GlassesAssessment`] from independent `eyeglasses`, `mask`,
    /// and `sunglasses` binary head probabilities.
    pub fn from_attributes(
        eyeglasses: f32,
        mask: f32,
        sunglasses: f32,
    ) -> Result<Self, VisionError> {
        for (name, val) in [
            ("eyeglasses", eyeglasses),
            ("mask", mask),
            ("sunglasses", sunglasses),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(VisionError::ModelIo(format!(
                    "invalid face attribute probability for {name}: {val}"
                )));
            }
        }
        Ok(Self {
            eyeglasses,
            mask,
            sunglasses,
        })
    }

    /// Convenience constructor for tests or single-head classifiers producing only `eyeglasses`.
    pub fn from_probability(probability: f32) -> Result<Self, VisionError> {
        Self::from_attributes(probability, 0.0, 0.0)
    }

    /// Clear/prescription eyeglasses presence probability in `[0.0, 1.0]`.
    #[inline]
    pub fn probability(&self) -> f32 {
        self.eyeglasses
    }

    /// Clear/prescription eyeglasses head probability in `[0.0, 1.0]`.
    #[inline]
    pub fn eyeglasses_probability(&self) -> f32 {
        self.eyeglasses
    }

    /// Face mask head probability in `[0.0, 1.0]`.
    #[inline]
    pub fn mask_probability(&self) -> f32 {
        self.mask
    }

    /// Sunglasses head probability in `[0.0, 1.0]`.
    #[inline]
    pub fn sunglasses_probability(&self) -> f32 {
        self.sunglasses
    }

    /// Returns `true` when clear eyeglasses probability `>= threshold`.
    #[inline]
    pub fn is_wearing_glasses(&self, threshold: f32) -> bool {
        self.eyeglasses >= threshold
    }

    /// Returns `true` when face mask probability `>= threshold`.
    #[inline]
    pub fn is_wearing_mask(&self, threshold: f32) -> bool {
        self.mask >= threshold
    }

    /// Returns `true` when sunglasses probability `>= threshold`.
    #[inline]
    pub fn is_wearing_sunglasses(&self, threshold: f32) -> bool {
        self.sunglasses >= threshold
    }
}

/// Abstraction over a facial eyewear classifier operating on a detected face crop.
pub trait GlassesDetector {
    /// Estimates eyeglasses/sunglasses presence for the face inside `bbox` in `frame`.
    fn assess(
        &mut self,
        frame: &Frame,
        bbox: &BoundingBox,
    ) -> Result<GlassesAssessment, VisionError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn liveness_softmax_and_ensemble_average() {
        let a = LivenessScore::from_logits([-2.0, 4.0, -1.0]).unwrap();
        let sum = a.print_probability() + a.real_probability() + a.replay_probability();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(a.is_live(0.85));

        let b = LivenessScore::from_probabilities(0.1, 0.8, 0.1).unwrap();
        let avg = LivenessScore::average(&[a, b]).unwrap();
        let expected_real = (a.real_probability() + 0.8) * 0.5;
        assert!((avg.real_probability() - expected_real).abs() < 1e-6);
    }
}
