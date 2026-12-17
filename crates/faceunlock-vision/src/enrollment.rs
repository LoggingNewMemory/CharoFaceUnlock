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

use faceunlock_core::{
    Appearance, BoundingBox, Embedding, EnrolledEmbedding, FaceDetection, HeadPose, PoseTarget,
};

use crate::blink::{EyeBlinkConfig, EyeBlinkObservation, EyeBlinkVerifier};
use crate::error::VisionError;
use crate::frame::Frame;
use crate::glasses::{
    DEFAULT_GLASSES_DETECT_THRESHOLD, DEFAULT_GLASSES_REMOVED_THRESHOLD,
    DEFAULT_MASK_REJECT_THRESHOLD, DEFAULT_SUNGLASSES_REJECT_THRESHOLD,
};
use crate::subject::{EnrollmentSubjectSelection, PrimarySubjectConfig, select_enrollment_subject};
use crate::traits::{
    EyeStateClassifier, FaceDetector, FaceEmbedder, FrameSource, GlassesDetector, LandmarkDetector,
    LivenessDetector, LivenessScore,
};

/// Controls whether enrollment runs a single explicit appearance pass or automatically
/// detects eyeglasses and chains `WithGlasses -> remove glasses -> Standard`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnrollmentMode {
    /// Detect automatically during framing:
    /// - If eyeglasses are detected: enroll `WithGlasses`, prompt removal, and automatically
    ///   continue enrolling `Standard` without requiring a second blink or button press.
    /// - If no eyeglasses are detected: enroll `Standard` once and complete immediately.
    AutoDetect,
    /// Explicitly enroll only a single specified appearance (`Standard` or `WithGlasses`).
    Single(Appearance),
}

/// Configuration for the multi-stage enrollment workflow.
#[derive(Debug, Clone, Copy)]
pub struct EnrollmentConfig {
    /// Minimum average frame luminance `Y` (default `40.0`).
    pub min_luminance: f32,
    /// Require MiniFASNet passive liveness check during framing (default `true`).
    pub require_passive_liveness: bool,
    /// Minimum MiniFASNet ensemble `Real` probability during enrollment (default `0.90`).
    pub min_liveness_real: f32,
    /// Consecutive centered & live framing frames required before starting blink check (default `4`).
    pub framing_stable_frames: usize,
    /// Max normalized distance of face center from frame center (default `0.25`, i.e. middle 50%).
    pub max_center_offset_ratio: f32,
    /// Minimum face box height relative to frame height so face is close enough (default `0.18`).
    pub min_face_height_ratio: f32,
    /// Number of embeddings captured per spatial pose (default `3`, yielding 15 total per pass).
    pub frames_per_pose: usize,
    /// Minimum delay between consecutive embedding captures for the same pose (default `250ms`).
    pub min_sample_interval: Duration,
    /// Automatic glasses-detection or explicit single-appearance enrollment mode.
    pub mode: EnrollmentMode,
    /// Glasses probability threshold at/above which the user is classified as wearing glasses.
    pub glasses_detect_threshold: f32,
    /// Glasses probability threshold at/below which glasses are confirmed removed (deep hysteresis).
    pub glasses_removed_threshold: f32,
    /// Face mask probability threshold at/above which enrollment pauses to ask the user to remove it.
    pub mask_reject_threshold: f32,
    /// Sunglasses probability threshold at/above which enrollment pauses to ask the user to remove them.
    pub sunglasses_reject_threshold: f32,
    /// Minimum grace pause after Pass 1 finishes before confirming glasses removal (default `1200ms`)
    /// so turning back from Pose 5 (`Right`) cannot prematurely trigger Pass 2.
    pub min_removal_delay: Duration,
    /// Consecutive centered glasses-off frames required before Pass 2 (`Standard`) starts automatically.
    pub glasses_removal_frames: usize,
    /// Minimum cosine similarity against Pass 1 center embeddings when confirming removal so
    /// a different person cannot hijack the second pass.
    pub same_person_min_similarity: f32,
    /// Minimum cosine similarity against the Step 0 anchor embedding throughout blink and
    /// multi-pose capture (default `0.48`, loose enough for pose turns/glasses while blocking
    /// another person stepping into frame).
    pub anchor_min_similarity: f32,
    /// Foreground subject ranking, minimum size, and ambiguity gate settings.
    pub subject: PrimarySubjectConfig,
    /// Hysteresis eye-state blink verifier configuration used in State 1.
    pub blink: EyeBlinkConfig,
}

impl Default for EnrollmentConfig {
    fn default() -> Self {
        Self {
            min_luminance: 40.0,
            require_passive_liveness: true,
            min_liveness_real: 0.90,
            framing_stable_frames: 4,
            max_center_offset_ratio: 0.25,
            min_face_height_ratio: 0.18,
            frames_per_pose: 3,
            min_sample_interval: Duration::from_millis(250),
            mode: EnrollmentMode::AutoDetect,
            glasses_detect_threshold: DEFAULT_GLASSES_DETECT_THRESHOLD,
            glasses_removed_threshold: DEFAULT_GLASSES_REMOVED_THRESHOLD,
            mask_reject_threshold: DEFAULT_MASK_REJECT_THRESHOLD,
            sunglasses_reject_threshold: DEFAULT_SUNGLASSES_REJECT_THRESHOLD,
            min_removal_delay: Duration::from_millis(1200),
            glasses_removal_frames: 6,
            same_person_min_similarity: 0.55,
            anchor_min_similarity: 0.48,
            subject: PrimarySubjectConfig::for_enrollment(),
            blink: EyeBlinkConfig::default(),
        }
    }
}

/// Active stage of the enrollment state machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnrollmentStage {
    /// State 0: Single centered face passing passive anti-spoofing (and optional glasses detection).
    FramingAndLiveness,
    /// State 1: Mandatory eye-state blink verification (performed once per enrollment).
    BlinkVerification,
    /// State 2: Sequential 5-angle embedding capture (Center, Up, Down, Left, Right).
    PoseCapture {
        appearance: Appearance,
        pose: PoseTarget,
        pose_index: usize,
        captured_for_pose: usize,
    },
    /// State 3 (AutoDetect with glasses only): Waiting for user to take off glasses to auto-continue.
    AwaitGlassesRemoval { clear_frames: usize },
    /// State 4: All required passes captured and ready for profile persistence.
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
    /// A different person stepped in front of the camera mid-enrollment (failed anchor lock).
    AnchorMismatch {
        similarity: f32,
    },
    /// Free guardrail from `FaceAttribNet`: user is wearing a face mask during enrollment.
    MaskDetected {
        probability: f32,
    },
    /// Free guardrail from `FaceAttribNet`: user is wearing sunglasses during enrollment.
    SunglassesDetected {
        probability: f32,
    },
    FramingProgress {
        stable_frames: usize,
        required: usize,
        liveness: Option<LivenessScore>,
        glasses_probability: f32,
        glasses_detected: bool,
    },
    BlinkProgress {
        blink: EyeBlinkObservation,
        appearance: Appearance,
        two_step: bool,
    },
    BlinkVerified {
        appearance: Appearance,
        two_step: bool,
    },
    PoseGuide {
        appearance: Appearance,
        two_step: bool,
        target: PoseTarget,
        current: HeadPose,
        captured: usize,
        required: usize,
        pose_index: usize,
        total_poses: usize,
    },
    PoseSampleCaptured {
        appearance: Appearance,
        two_step: bool,
        target: PoseTarget,
        current: HeadPose,
        captured: usize,
        required: usize,
        pose_index: usize,
        total_poses: usize,
    },
    /// Glasses pass finished; prompt the user to take off their glasses so the standard
    /// pass can continue automatically.
    AwaitGlassesRemoval {
        glasses_probability: f32,
        clear_frames: usize,
        required: usize,
    },
    /// Another face appeared while waiting for glasses removal; identity check held back Pass 2.
    DifferentPersonDuringTransition {
        similarity: f32,
    },
    /// Glasses removal confirmed for the same user; Pass 2 (`Standard`) is starting automatically.
    GlassesRemovalVerified,
    Completed {
        entries: Vec<EnrolledEmbedding>,
    },
}

/// Stateful enrollment engine composing detection, anti-spoofing, FaceMesh head-pose
/// landmarks, batched eye-state CNN blink verification, ONNX eyeglasses classification, and
/// identity embedding extraction.
pub struct EnrollmentSession<D, L, M, C, E, G> {
    detector: D,
    liveness: Option<L>,
    landmarks: M,
    eye_state: C,
    embedder: E,
    glasses: Option<G>,
    blink: EyeBlinkVerifier,
    config: EnrollmentConfig,
    stage: EnrollmentStage,
    framing_streak: usize,
    glasses_prob_sum: f32,
    glasses_prob_count: usize,
    last_glasses_prob: f32,
    active_appearance: Appearance,
    will_chain_standard: bool,
    removal_started_at: Option<Instant>,
    anchor_embedding: Option<Embedding>,
    pass1_center_embeddings: Vec<Embedding>,
    last_face_bbox: Option<BoundingBox>,
    last_capture_at: Option<Instant>,
    entries: Vec<EnrolledEmbedding>,
}

impl<D, L, M, C, E, G> EnrollmentSession<D, L, M, C, E, G>
where
    D: FaceDetector,
    L: LivenessDetector,
    M: LandmarkDetector,
    C: EyeStateClassifier,
    E: FaceEmbedder,
    G: GlassesDetector,
{
    /// Creates an enrollment session with an optional [`GlassesDetector`] (e.g. Qualcomm `FaceAttribNet`).
    ///
    /// When `glasses` is `None`, `EnrollmentMode::AutoDetect` gracefully falls back to a single
    /// `Appearance::Standard` enrollment pass.
    pub fn new(
        detector: D,
        liveness: Option<L>,
        landmarks: M,
        eye_state: C,
        embedder: E,
        glasses: Option<G>,
        config: EnrollmentConfig,
    ) -> Self {
        let blink = EyeBlinkVerifier::new(config.blink);
        let initial_appearance = match config.mode {
            EnrollmentMode::AutoDetect => Appearance::Standard,
            EnrollmentMode::Single(app) => app,
        };
        let capacity = PoseTarget::ALL.len() * config.frames_per_pose.max(1) * 2;
        Self {
            detector,
            liveness,
            landmarks,
            eye_state,
            embedder,
            glasses,
            blink,
            config,
            stage: EnrollmentStage::FramingAndLiveness,
            framing_streak: 0,
            glasses_prob_sum: 0.0,
            glasses_prob_count: 0,
            last_glasses_prob: 0.0,
            active_appearance: initial_appearance,
            will_chain_standard: false,
            removal_started_at: None,
            anchor_embedding: None,
            pass1_center_embeddings: Vec::new(),
            last_face_bbox: None,
            last_capture_at: None,
            entries: Vec::with_capacity(capacity),
        }
    }

    #[inline]
    pub fn stage(&self) -> EnrollmentStage {
        self.stage
    }

    #[inline]
    pub fn active_appearance(&self) -> Appearance {
        self.active_appearance
    }

    #[inline]
    pub fn is_two_step_glasses_flow(&self) -> bool {
        self.will_chain_standard
    }

    /// Returns the most recently detected single-face bounding box (for UI auto-zoom framing).
    #[inline]
    pub fn last_face_bbox(&self) -> Option<BoundingBox> {
        self.last_face_bbox
    }

    /// Allows the caller (GUI skip button or CLI keypress) to finish immediately during
    /// [`EnrollmentStage::AwaitGlassesRemoval`] and keep the already-captured `WithGlasses` pass.
    pub fn skip_glasses_removal(&mut self) -> Option<Vec<EnrolledEmbedding>> {
        if matches!(self.stage, EnrollmentStage::AwaitGlassesRemoval { .. })
            && !self.entries.is_empty()
        {
            self.stage = EnrollmentStage::Complete;
            Some(self.entries.clone())
        } else {
            None
        }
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
            self.last_face_bbox = None;
            self.reset_transient_streaks();
            return Ok(EnrollmentStep::LowLight { luminance });
        }

        let detections = self.detector.detect(frame)?;
        let (face, switched_track, bystanders_present) = match select_enrollment_subject(
            &detections,
            frame.width(),
            frame.height(),
            self.last_face_bbox,
            &self.config.subject,
        ) {
            EnrollmentSubjectSelection::None => {
                self.last_face_bbox = None;
                self.reset_transient_streaks();
                return Ok(EnrollmentStep::NoFace);
            }
            EnrollmentSubjectSelection::TooSmall {
                largest_height_ratio,
            } => {
                self.last_face_bbox = None;
                self.reset_transient_streaks();
                return Ok(EnrollmentStep::FaceTooSmall {
                    height_ratio: largest_height_ratio,
                });
            }
            EnrollmentSubjectSelection::Ambiguous { count } => {
                self.reset_transient_streaks();
                return Ok(EnrollmentStep::MultipleFaces { count });
            }
            EnrollmentSubjectSelection::Selected {
                detection,
                switched_track,
                bystanders_present,
            } => (detection, switched_track, bystanders_present),
        };
        self.last_face_bbox = Some(face.bbox);

        match self.stage {
            EnrollmentStage::FramingAndLiveness => {
                self.step_framing(frame, &face, bystanders_present)
            }
            EnrollmentStage::BlinkVerification => {
                self.step_blink(frame, &face, switched_track, now)
            }
            EnrollmentStage::PoseCapture {
                appearance,
                pose,
                pose_index,
                captured_for_pose,
            } => self.step_pose(
                frame,
                &face,
                appearance,
                pose,
                pose_index,
                captured_for_pose,
                now,
            ),
            EnrollmentStage::AwaitGlassesRemoval { clear_frames } => {
                self.step_await_glasses_removal(frame, &face, clear_frames, bystanders_present, now)
            }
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

    fn reset_transient_streaks(&mut self) {
        self.framing_streak = 0;
        self.glasses_prob_sum = 0.0;
        self.glasses_prob_count = 0;
        if let EnrollmentStage::AwaitGlassesRemoval { clear_frames } = &mut self.stage {
            *clear_frames = 0;
        }
    }

    fn check_framing_geometry(
        &self,
        frame: &Frame,
        face: &FaceDetection,
    ) -> Option<EnrollmentStep> {
        let fw = frame.width() as f32;
        let fh = frame.height() as f32;

        let height_ratio = face.bbox.height / fh;
        if height_ratio < self.config.min_face_height_ratio {
            return Some(EnrollmentStep::FaceTooSmall { height_ratio });
        }

        let center = face.bbox.center();
        let offset_x_ratio = (center.x - fw * 0.5) / fw;
        let offset_y_ratio = (center.y - fh * 0.5) / fh;
        if offset_x_ratio.abs() > self.config.max_center_offset_ratio
            || offset_y_ratio.abs() > self.config.max_center_offset_ratio
        {
            return Some(EnrollmentStep::FaceNotCentered {
                offset_x_ratio,
                offset_y_ratio,
            });
        }
        None
    }

    fn step_framing(
        &mut self,
        frame: &Frame,
        face: &FaceDetection,
        bystanders_present: bool,
    ) -> Result<EnrollmentStep, VisionError> {
        if let Some(geo_step) = self.check_framing_geometry(frame, face) {
            self.reset_transient_streaks();
            return Ok(geo_step);
        }

        let mut passive_score = None;
        if self.config.require_passive_liveness
            && let Some(ref mut liveness) = self.liveness
        {
            let score = liveness.assess_with_context(frame, &face.bbox, bystanders_present)?;
            if !score.is_live(self.config.min_liveness_real) {
                self.reset_transient_streaks();
                return Ok(EnrollmentStep::SpoofRejected { liveness: score });
            }
            passive_score = Some(score);
        }

        // Run FaceAttribNet once per framing frame for BOTH free guardrails (mask & sunglasses)
        // and automatic clear-eyeglasses detection.
        let attrib = if let Some(ref mut glasses) = self.glasses {
            Some(glasses.assess(frame, &face.bbox)?)
        } else {
            None
        };

        if let Some(a) = attrib {
            if a.is_wearing_mask(self.config.mask_reject_threshold) {
                self.reset_transient_streaks();
                return Ok(EnrollmentStep::MaskDetected {
                    probability: a.mask_probability(),
                });
            }
            if a.is_wearing_sunglasses(self.config.sunglasses_reject_threshold) {
                self.reset_transient_streaks();
                return Ok(EnrollmentStep::SunglassesDetected {
                    probability: a.sunglasses_probability(),
                });
            }
        }

        let glasses_prob = match self.config.mode {
            EnrollmentMode::AutoDetect => {
                if let Some(a) = attrib {
                    self.glasses_prob_sum += a.probability();
                    self.glasses_prob_count += 1;
                    self.glasses_prob_sum / self.glasses_prob_count as f32
                } else {
                    0.0
                }
            }
            EnrollmentMode::Single(Appearance::WithGlasses) => 1.0,
            EnrollmentMode::Single(Appearance::Standard) => 0.0,
        };

        self.framing_streak += 1;
        let required = self.config.framing_stable_frames.max(1);
        let glasses_detected = match self.config.mode {
            EnrollmentMode::AutoDetect => {
                self.glasses.is_some() && glasses_prob >= self.config.glasses_detect_threshold
            }
            EnrollmentMode::Single(Appearance::WithGlasses) => true,
            EnrollmentMode::Single(Appearance::Standard) => false,
        };

        if self.framing_streak >= required {
            match self.config.mode {
                EnrollmentMode::AutoDetect => {
                    self.last_glasses_prob = glasses_prob;
                    if glasses_detected {
                        self.active_appearance = Appearance::WithGlasses;
                        self.will_chain_standard = true;
                    } else {
                        self.active_appearance = Appearance::Standard;
                        self.will_chain_standard = false;
                    }
                }
                EnrollmentMode::Single(app) => {
                    self.active_appearance = app;
                    self.will_chain_standard = false;
                }
            }
            // Lock Step 0 anchor embedding in RAM so a bystander leaning in mid-enrollment
            // cannot contaminate subsequent blink, pose, or glasses-removal captures.
            let aligned = frame.align_face_112(face)?;
            self.anchor_embedding = Some(self.embedder.extract(&aligned)?);
            self.blink.reset();
            self.stage = EnrollmentStage::BlinkVerification;
        }

        Ok(EnrollmentStep::FramingProgress {
            stable_frames: self.framing_streak,
            required,
            liveness: passive_score,
            glasses_probability: glasses_prob,
            glasses_detected,
        })
    }

    fn step_blink(
        &mut self,
        frame: &Frame,
        face: &FaceDetection,
        switched_track: bool,
        now: Instant,
    ) -> Result<EnrollmentStep, VisionError> {
        let aligned = frame.align_face_112(face)?;
        if switched_track {
            self.blink.reset();
            if let Some(ref anchor) = self.anchor_embedding {
                let live = self.embedder.extract(&aligned)?;
                let sim = live.similarity(anchor).unwrap_or(0.0);
                if sim < self.config.anchor_min_similarity {
                    return Ok(EnrollmentStep::AnchorMismatch { similarity: sim });
                }
            }
        }
        let probs = self.eye_state.classify_aligned(&aligned)?;
        let obs = self.blink.update(probs, face.landmarks.nose, now);
        if obs.state.is_verified() {
            if let Some(ref anchor) = self.anchor_embedding {
                let live = self.embedder.extract(&aligned)?;
                let sim = live.similarity(anchor).unwrap_or(0.0);
                if sim < self.config.anchor_min_similarity {
                    self.blink.reset();
                    return Ok(EnrollmentStep::AnchorMismatch { similarity: sim });
                }
            }
            self.stage = EnrollmentStage::PoseCapture {
                appearance: self.active_appearance,
                pose: PoseTarget::ALL[0],
                pose_index: 0,
                captured_for_pose: 0,
            };
            self.last_capture_at = None;
            return Ok(EnrollmentStep::BlinkVerified {
                appearance: self.active_appearance,
                two_step: self.will_chain_standard,
            });
        }
        Ok(EnrollmentStep::BlinkProgress {
            blink: obs,
            appearance: self.active_appearance,
            two_step: self.will_chain_standard,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn step_pose(
        &mut self,
        frame: &Frame,
        face: &FaceDetection,
        appearance: Appearance,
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
                appearance,
                two_step: self.will_chain_standard,
                target,
                current,
                captured: captured_for_pose,
                required,
                pose_index,
                total_poses,
            });
        }

        // Capture L2-normalized 512-d embedding tagged with pose & active appearance.
        let aligned = frame.align_face_112(face)?;
        let embedding = self.embedder.extract(&aligned)?;

        // Anchor embedding lock: ensure this capture still belongs to the same person from Step 0
        // so a friend leaning into frame mid-wizard can never pollute the enrolled profile.
        if let Some(ref anchor) = self.anchor_embedding {
            let sim = embedding.similarity(anchor).unwrap_or(0.0);
            if sim < self.config.anchor_min_similarity {
                return Ok(EnrollmentStep::AnchorMismatch { similarity: sim });
            }
        }

        if self.will_chain_standard
            && appearance == Appearance::WithGlasses
            && target == PoseTarget::Center
        {
            self.pass1_center_embeddings.push(embedding.clone());
        }

        self.entries.push(EnrolledEmbedding::with_appearance(
            target, appearance, embedding,
        ));
        self.last_capture_at = Some(now);

        let next_captured = captured_for_pose + 1;
        if next_captured >= required {
            let next_pose_index = pose_index + 1;
            if next_pose_index >= total_poses {
                if self.will_chain_standard && appearance == Appearance::WithGlasses {
                    self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
                    self.removal_started_at = Some(now);
                    self.last_capture_at = None;
                    return Ok(EnrollmentStep::AwaitGlassesRemoval {
                        glasses_probability: self.last_glasses_prob,
                        clear_frames: 0,
                        required: self.config.glasses_removal_frames.max(1),
                    });
                }

                self.stage = EnrollmentStage::Complete;
                return Ok(EnrollmentStep::Completed {
                    entries: self.entries.clone(),
                });
            }
            self.stage = EnrollmentStage::PoseCapture {
                appearance,
                pose: PoseTarget::ALL[next_pose_index],
                pose_index: next_pose_index,
                captured_for_pose: 0,
            };
            self.last_capture_at = None;
        } else {
            self.stage = EnrollmentStage::PoseCapture {
                appearance,
                pose: target,
                pose_index,
                captured_for_pose: next_captured,
            };
        }

        Ok(EnrollmentStep::PoseSampleCaptured {
            appearance,
            two_step: self.will_chain_standard,
            target,
            current,
            captured: next_captured,
            required,
            pose_index,
            total_poses,
        })
    }

    fn step_await_glasses_removal(
        &mut self,
        frame: &Frame,
        face: &FaceDetection,
        clear_frames: usize,
        bystanders_present: bool,
        now: Instant,
    ) -> Result<EnrollmentStep, VisionError> {
        let required = self.config.glasses_removal_frames.max(1);

        if let Some(geo_step) = self.check_framing_geometry(frame, face) {
            self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
            return Ok(geo_step);
        }

        if self.config.require_passive_liveness
            && let Some(ref mut liveness) = self.liveness
        {
            let score = liveness.assess_with_context(frame, &face.bbox, bystanders_present)?;
            if !score.is_live(self.config.min_liveness_real) {
                self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
                return Ok(EnrollmentStep::SpoofRejected { liveness: score });
            }
        }

        let prob = if let Some(ref mut glasses) = self.glasses {
            let a = glasses.assess(frame, &face.bbox)?;
            if a.is_wearing_mask(self.config.mask_reject_threshold) {
                self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
                return Ok(EnrollmentStep::MaskDetected {
                    probability: a.mask_probability(),
                });
            }
            if a.is_wearing_sunglasses(self.config.sunglasses_reject_threshold) {
                self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
                return Ok(EnrollmentStep::SunglassesDetected {
                    probability: a.sunglasses_probability(),
                });
            }
            a.probability()
        } else {
            0.0
        };
        self.last_glasses_prob = prob;

        // 1. Grace settle delay after Pose 5 (`Right`) so turning head back cannot prematurely trigger.
        if let Some(started) = self.removal_started_at
            && now.saturating_duration_since(started) < self.config.min_removal_delay
        {
            self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
            return Ok(EnrollmentStep::AwaitGlassesRemoval {
                glasses_probability: prob,
                clear_frames: 0,
                required,
            });
        }

        // 2. Require head looking straight at Center before evaluating glasses removal
        //    (profile/turned faces distort eyewear visibility).
        let mesh = self.landmarks.detect_landmarks(frame, face)?;
        let pose = mesh.estimate_head_pose();
        if !PoseTarget::Center.matches(pose) {
            self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
            return Ok(EnrollmentStep::AwaitGlassesRemoval {
                glasses_probability: prob,
                clear_frames: 0,
                required,
            });
        }

        // 3. Require FaceAttribNet CNN eyewear probability cleanly below removed threshold.
        if prob > self.config.glasses_removed_threshold {
            self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
            return Ok(EnrollmentStep::AwaitGlassesRemoval {
                glasses_probability: prob,
                clear_frames: 0,
                required,
            });
        }

        // 4. Verify the bare face still belongs to the same subject who just enrolled with glasses.
        let aligned = frame.align_face_112(face)?;
        if !self.pass1_center_embeddings.is_empty() {
            let live_embedding = self.embedder.extract(&aligned)?;
            let best_sim = self
                .pass1_center_embeddings
                .iter()
                .filter_map(|ref_emb| live_embedding.similarity(ref_emb).ok())
                .fold(f32::NEG_INFINITY, f32::max);
            if best_sim < self.config.same_person_min_similarity {
                self.stage = EnrollmentStage::AwaitGlassesRemoval { clear_frames: 0 };
                return Ok(EnrollmentStep::DifferentPersonDuringTransition {
                    similarity: best_sim,
                });
            }
        }

        let next_clear = clear_frames + 1;
        if next_clear >= required {
            self.active_appearance = Appearance::Standard;
            self.stage = EnrollmentStage::PoseCapture {
                appearance: Appearance::Standard,
                pose: PoseTarget::ALL[0],
                pose_index: 0,
                captured_for_pose: 0,
            };
            self.last_capture_at = None;
            return Ok(EnrollmentStep::GlassesRemovalVerified);
        }

        self.stage = EnrollmentStage::AwaitGlassesRemoval {
            clear_frames: next_clear,
        };
        Ok(EnrollmentStep::AwaitGlassesRemoval {
            glasses_probability: prob,
            clear_frames: next_clear,
            required,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::traits::GlassesAssessment;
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

    struct ScriptedEmbedder {
        vectors: Vec<[f32; 3]>,
        idx: usize,
    }

    impl ScriptedEmbedder {
        fn constant(v: [f32; 3]) -> Self {
            Self {
                vectors: vec![v],
                idx: 0,
            }
        }
    }

    impl FaceEmbedder for ScriptedEmbedder {
        fn extract(&mut self, _aligned_face: &Frame) -> Result<Embedding, VisionError> {
            let v = self.vectors[self.idx.min(self.vectors.len() - 1)];
            self.idx += 1;
            Ok(Embedding::from_raw(&v).unwrap())
        }
    }

    struct ScriptedGlasses {
        probs: Vec<f32>,
        idx: usize,
    }

    impl GlassesDetector for ScriptedGlasses {
        fn assess(
            &mut self,
            _frame: &Frame,
            _bbox: &BoundingBox,
        ) -> Result<GlassesAssessment, VisionError> {
            let p = self.probs[self.idx.min(self.probs.len() - 1)];
            self.idx += 1;
            GlassesAssessment::from_probability(p)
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

            set(234, 100.0, 120.0, -yaw_dz * 0.5);
            set(454, 200.0, 120.0, yaw_dz * 0.5);

            set(10, 150.0, 50.0, -pitch_dz * 0.5);
            set(152, 150.0, 150.0, pitch_dz * 0.5);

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

    fn five_pose_script(frames_per_pose: usize) -> Vec<(f32, f32, f32)> {
        let mut script = Vec::new();
        for (yaw_dz, pitch_dz) in [
            (0.0, 0.0),   // Center
            (0.0, -45.0), // Up
            (0.0, 45.0),  // Down
            (45.0, 0.0),  // Left
            (-45.0, 0.0), // Right
        ] {
            for _ in 0..frames_per_pose {
                script.push((6.0, yaw_dz, pitch_dz));
            }
        }
        script
    }

    #[test]
    fn auto_detect_without_glasses_enrolls_standard_only() {
        let frame = Frame::from_rgb(640, 480, vec![160u8; 640 * 480 * 3]).unwrap();
        let cfg = EnrollmentConfig {
            framing_stable_frames: 2,
            frames_per_pose: 2,
            min_sample_interval: Duration::from_millis(50),
            mode: EnrollmentMode::AutoDetect,
            ..EnrollmentConfig::default()
        };

        let mut session = EnrollmentSession::new(
            StubDetector(vec![centered_face()]),
            Some(StubLiveness(
                LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap(),
            )),
            ScriptedMesh {
                frames: five_pose_script(2),
                idx: 0,
            },
            ScriptedEyeState {
                probs: vec![(0.95, 0.94), (0.94, 0.93), (0.08, 0.12), (0.95, 0.94)],
                idx: 0,
            },
            ScriptedEmbedder::constant([1.0, 2.0, 3.0]),
            Some(ScriptedGlasses {
                probs: vec![0.12, 0.15],
                idx: 0,
            }),
            cfg,
        );

        let mut t = Instant::now();
        // Framing (2 frames)
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::FramingProgress {
                glasses_detected: false,
                ..
            }
        ));
        t += Duration::from_millis(33);
        session.process_frame(&frame, t).unwrap();
        assert_eq!(session.stage(), EnrollmentStage::BlinkVerification);
        assert!(!session.is_two_step_glasses_flow());

        // Blink
        let mut blink_done = false;
        for _ in 0..10 {
            t += Duration::from_millis(33);
            if matches!(
                session.process_frame(&frame, t).unwrap(),
                EnrollmentStep::BlinkVerified {
                    appearance: Appearance::Standard,
                    two_step: false,
                }
            ) {
                blink_done = true;
                break;
            }
        }
        assert!(blink_done);

        // Single pass (10 Standard embeddings, completes immediately without removal prompt)
        let mut completed_entries = None;
        for _ in 0..20 {
            t += Duration::from_millis(100);
            if let EnrollmentStep::Completed { entries } = session.process_frame(&frame, t).unwrap()
            {
                completed_entries = Some(entries);
                break;
            }
        }

        let entries = completed_entries.expect("standard enrollment should complete");
        assert_eq!(entries.len(), 10);
        assert!(
            entries
                .iter()
                .all(|e| e.appearance() == Appearance::Standard)
        );
    }

    #[test]
    fn auto_detect_with_glasses_chains_removal_and_standard_pass() {
        let frame = Frame::from_rgb(640, 480, vec![160u8; 640 * 480 * 3]).unwrap();
        let mut mesh_script = five_pose_script(2);
        // During removal: 1 turned-right frame (must NOT advance even if prob is low!),
        // then 4 centered frames (1 still wearing glasses + 3 removed), then Pass 2 (5 poses x 2).
        mesh_script.push((6.0, -45.0, 0.0)); // Turned Right -> blocked by Center gate!
        for _ in 0..4 {
            mesh_script.push((6.0, 0.0, 0.0)); // Centered
        }
        mesh_script.extend(five_pose_script(2));

        let cfg = EnrollmentConfig {
            framing_stable_frames: 2,
            frames_per_pose: 2,
            glasses_removal_frames: 3,
            min_removal_delay: Duration::from_millis(500),
            min_sample_interval: Duration::from_millis(50),
            mode: EnrollmentMode::AutoDetect,
            ..EnrollmentConfig::default()
        };

        // Glasses probs: 2 framing (0.95) + 1 during grace delay (0.05) + 1 turned-right (0.05)
        //              + 1 centered still-on (0.85) + 3 centered removed (0.05)
        let mut session = EnrollmentSession::new(
            StubDetector(vec![centered_face()]),
            Some(StubLiveness(
                LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap(),
            )),
            ScriptedMesh {
                frames: mesh_script,
                idx: 0,
            },
            ScriptedEyeState {
                probs: vec![(0.95, 0.94), (0.94, 0.93), (0.08, 0.12), (0.95, 0.94)],
                idx: 0,
            },
            ScriptedEmbedder::constant([1.0, 2.0, 3.0]),
            Some(ScriptedGlasses {
                probs: vec![0.95, 0.95, 0.05, 0.05, 0.85, 0.05, 0.05, 0.05],
                idx: 0,
            }),
            cfg,
        );

        let mut t = Instant::now();
        // Framing -> detects glasses
        session.process_frame(&frame, t).unwrap();
        t += Duration::from_millis(33);
        session.process_frame(&frame, t).unwrap();
        assert_eq!(session.stage(), EnrollmentStage::BlinkVerification);
        assert!(session.is_two_step_glasses_flow());
        assert_eq!(session.active_appearance(), Appearance::WithGlasses);

        // Blink once
        let mut blink_done = false;
        for _ in 0..10 {
            t += Duration::from_millis(33);
            if matches!(
                session.process_frame(&frame, t).unwrap(),
                EnrollmentStep::BlinkVerified {
                    appearance: Appearance::WithGlasses,
                    two_step: true,
                }
            ) {
                blink_done = true;
                break;
            }
        }
        assert!(blink_done);

        // Pass 1 (WithGlasses) -> ends at AwaitGlassesRemoval
        let mut awaiting_removal = false;
        for _ in 0..20 {
            t += Duration::from_millis(100);
            if matches!(
                session.process_frame(&frame, t).unwrap(),
                EnrollmentStep::AwaitGlassesRemoval {
                    clear_frames: 0,
                    ..
                }
            ) {
                awaiting_removal = true;
                break;
            }
        }
        assert!(awaiting_removal);

        // 1) Within grace delay (100ms < 500ms) -> stays at clear_frames=0 even if prob=0.05!
        t += Duration::from_millis(100);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::AwaitGlassesRemoval {
                clear_frames: 0,
                ..
            }
        ));

        // 2) After grace delay, head still turned Right -> blocked by Center-pose gate!
        t += Duration::from_millis(600);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::AwaitGlassesRemoval {
                clear_frames: 0,
                ..
            }
        ));

        // 3) Centered, still wearing glasses (0.85) -> keeps clear_frames=0
        t += Duration::from_millis(33);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::AwaitGlassesRemoval {
                clear_frames: 0,
                ..
            }
        ));

        // 4) 3 centered frames with glasses removed (0.05) -> auto-verifies and starts Pass 2!
        t += Duration::from_millis(33);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::AwaitGlassesRemoval {
                clear_frames: 1,
                ..
            }
        ));
        t += Duration::from_millis(33);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::AwaitGlassesRemoval {
                clear_frames: 2,
                ..
            }
        ));
        t += Duration::from_millis(33);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::GlassesRemovalVerified
        ));
        assert_eq!(session.active_appearance(), Appearance::Standard);

        // Pass 2 (Standard) -> completes with 10 WithGlasses + 10 Standard = 20 entries!
        let mut completed_entries = None;
        for _ in 0..20 {
            t += Duration::from_millis(100);
            if let EnrollmentStep::Completed { entries } = session.process_frame(&frame, t).unwrap()
            {
                completed_entries = Some(entries);
                break;
            }
        }
        let entries = completed_entries.expect("chained enrollment should complete");
        assert_eq!(entries.len(), 20);
        let glasses_n = entries
            .iter()
            .filter(|e| e.appearance() == Appearance::WithGlasses)
            .count();
        let standard_n = entries
            .iter()
            .filter(|e| e.appearance() == Appearance::Standard)
            .count();
        assert_eq!(glasses_n, 10);
        assert_eq!(standard_n, 10);
    }

    #[test]
    fn skip_glasses_removal_completes_with_glasses_only() {
        let frame = Frame::from_rgb(640, 480, vec![160u8; 640 * 480 * 3]).unwrap();
        let cfg = EnrollmentConfig {
            framing_stable_frames: 1,
            frames_per_pose: 1,
            min_sample_interval: Duration::from_millis(10),
            mode: EnrollmentMode::AutoDetect,
            ..EnrollmentConfig::default()
        };

        let mut session = EnrollmentSession::new(
            StubDetector(vec![centered_face()]),
            Some(StubLiveness(
                LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap(),
            )),
            ScriptedMesh {
                frames: five_pose_script(1),
                idx: 0,
            },
            ScriptedEyeState {
                probs: vec![(0.95, 0.94), (0.94, 0.93), (0.08, 0.12), (0.95, 0.94)],
                idx: 0,
            },
            ScriptedEmbedder::constant([1.0, 2.0, 3.0]),
            Some(ScriptedGlasses {
                probs: vec![0.88],
                idx: 0,
            }),
            cfg,
        );

        let mut t = Instant::now();
        // Framing + Blink + 5 poses
        for _ in 0..25 {
            t += Duration::from_millis(33);
            if matches!(
                session.process_frame(&frame, t).unwrap(),
                EnrollmentStep::AwaitGlassesRemoval { .. }
            ) {
                break;
            }
        }
        let skipped = session
            .skip_glasses_removal()
            .expect("should allow skipping second pass");
        assert_eq!(skipped.len(), 5);
        assert!(
            skipped
                .iter()
                .all(|e| e.appearance() == Appearance::WithGlasses)
        );
        assert_eq!(session.stage(), EnrollmentStage::Complete);
    }

    #[test]
    fn different_person_during_glasses_removal_is_rejected() {
        let frame = Frame::from_rgb(640, 480, vec![160u8; 640 * 480 * 3]).unwrap();
        let mut mesh_script = five_pose_script(1);
        mesh_script.push((6.0, 0.0, 0.0)); // Centered during removal check

        let cfg = EnrollmentConfig {
            framing_stable_frames: 1,
            frames_per_pose: 1,
            glasses_removal_frames: 2,
            min_removal_delay: Duration::from_millis(0),
            min_sample_interval: Duration::from_millis(10),
            mode: EnrollmentMode::AutoDetect,
            ..EnrollmentConfig::default()
        };

        // Pass 1 embeddings = [1, 0, 0] (5 poses), then during removal a totally different face [0, 1, 0] appears
        let mut session = EnrollmentSession::new(
            StubDetector(vec![centered_face()]),
            Some(StubLiveness(
                LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap(),
            )),
            ScriptedMesh {
                frames: mesh_script,
                idx: 0,
            },
            ScriptedEyeState {
                probs: vec![(0.95, 0.94), (0.94, 0.93), (0.08, 0.12), (0.95, 0.94)],
                idx: 0,
            },
            ScriptedEmbedder {
                vectors: vec![
                    [1.0, 0.0, 0.0], // Step 0 anchor
                    [1.0, 0.0, 0.0], // Blink verify anchor check
                    [1.0, 0.0, 0.0], // Pose 1..5
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0], // Different person during removal transition
                ],
                idx: 0,
            },
            Some(ScriptedGlasses {
                probs: vec![0.92, 0.05],
                idx: 0,
            }),
            cfg,
        );

        let mut t = Instant::now();
        for _ in 0..25 {
            t += Duration::from_millis(33);
            if matches!(
                session.process_frame(&frame, t).unwrap(),
                EnrollmentStep::AwaitGlassesRemoval { .. }
            ) {
                break;
            }
        }

        t += Duration::from_millis(33);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::DifferentPersonDuringTransition { .. }
        ));
    }

    #[test]
    fn mask_and_sunglasses_guardrails_pause_framing_until_removed() {
        struct ScriptedAttribs {
            items: Vec<(f32, f32, f32)>, // (eyeglasses, mask, sunglasses)
            idx: usize,
        }

        impl GlassesDetector for ScriptedAttribs {
            fn assess(
                &mut self,
                _frame: &Frame,
                _bbox: &BoundingBox,
            ) -> Result<GlassesAssessment, VisionError> {
                let (e, m, s) = self.items[self.idx.min(self.items.len() - 1)];
                self.idx += 1;
                GlassesAssessment::from_attributes(e, m, s)
            }
        }

        let frame = Frame::from_rgb(640, 480, vec![160u8; 640 * 480 * 3]).unwrap();
        let cfg = EnrollmentConfig {
            framing_stable_frames: 1,
            mode: EnrollmentMode::Single(Appearance::Standard),
            ..EnrollmentConfig::default()
        };

        let mut session = EnrollmentSession::new(
            StubDetector(vec![centered_face()]),
            Some(StubLiveness(
                LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap(),
            )),
            ScriptedMesh {
                frames: five_pose_script(1),
                idx: 0,
            },
            ScriptedEyeState {
                probs: vec![(0.95, 0.94)],
                idx: 0,
            },
            ScriptedEmbedder::constant([1.0, 2.0, 3.0]),
            Some(ScriptedAttribs {
                items: vec![
                    (0.05, 0.91, 0.02), // Wearing face mask -> blocked
                    (0.10, 0.03, 0.88), // Wearing sunglasses -> blocked
                    (0.04, 0.02, 0.01), // Clear bare face -> passes framing!
                ],
                idx: 0,
            }),
            cfg,
        );

        let t0 = Instant::now();
        assert!(matches!(
            session.process_frame(&frame, t0).unwrap(),
            EnrollmentStep::MaskDetected { probability } if probability > 0.85
        ));
        assert_eq!(session.stage(), EnrollmentStage::FramingAndLiveness);

        assert!(matches!(
            session
                .process_frame(&frame, t0 + Duration::from_millis(33))
                .unwrap(),
            EnrollmentStep::SunglassesDetected { probability } if probability > 0.85
        ));
        assert_eq!(session.stage(), EnrollmentStage::FramingAndLiveness);

        assert!(matches!(
            session
                .process_frame(&frame, t0 + Duration::from_millis(66))
                .unwrap(),
            EnrollmentStep::FramingProgress {
                stable_frames: 1,
                ..
            }
        ));
        assert_eq!(session.stage(), EnrollmentStage::BlinkVerification);
    }

    #[test]
    fn enrollment_ignores_background_friend_and_enforces_anchor_embedding_lock() {
        let frame = Frame::from_rgb(640, 480, vec![160u8; 640 * 480 * 3]).unwrap();
        let cfg = EnrollmentConfig {
            framing_stable_frames: 1,
            frames_per_pose: 1,
            min_sample_interval: Duration::from_millis(10),
            mode: EnrollmentMode::Single(Appearance::Standard),
            ..EnrollmentConfig::default()
        };

        // Background friend has higher confidence (0.99) than user (0.95) but smaller area (<16% w).
        let bg_friend = FaceDetection {
            bbox: BoundingBox::new(470.0, 50.0, 85.0, 100.0),
            score: 0.99,
            landmarks: centered_face().landmarks,
        };

        // Embedder script:
        // 0: Step 0 anchor = [1, 0, 0] (user)
        // 1: Blink verify check = [1, 0, 0] (user)
        // 2: Pose 0 Center -> bystander leans in with orthogonal vector [0, 1, 0] -> MUST BE REJECTED!
        // 3..: User returns with [1, 0, 0] -> completes enrollment cleanly with ZERO bystander vectors!
        let mut emb_seq = vec![[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for _ in 0..8 {
            emb_seq.push([1.0, 0.0, 0.0]);
        }

        let mut meshes = vec![(8.0, 0.0, 0.0)]; // Center frame for bystander rejection
        meshes.extend(five_pose_script(1));

        let mut session = EnrollmentSession::new(
            StubDetector(vec![bg_friend, centered_face()]),
            Some(StubLiveness(
                LivenessScore::from_probabilities(0.01, 0.98, 0.01).unwrap(),
            )),
            ScriptedMesh {
                frames: meshes,
                idx: 0,
            },
            ScriptedEyeState {
                probs: vec![(0.95, 0.94), (0.94, 0.93), (0.08, 0.12), (0.95, 0.94)],
                idx: 0,
            },
            ScriptedEmbedder {
                vectors: emb_seq,
                idx: 0,
            },
            None::<ScriptedGlasses>,
            cfg,
        );

        let t0 = Instant::now();
        // Framing succeeds despite background friend in detections!
        assert!(matches!(
            session.process_frame(&frame, t0).unwrap(),
            EnrollmentStep::FramingProgress { .. }
        ));
        assert_eq!(session.stage(), EnrollmentStage::BlinkVerification);

        // Blink completes cleanly
        let mut t = t0;
        let mut blink_ok = false;
        for _ in 0..4 {
            t += Duration::from_millis(40);
            if matches!(
                session.process_frame(&frame, t).unwrap(),
                EnrollmentStep::BlinkVerified { .. }
            ) {
                blink_ok = true;
                break;
            }
        }
        assert!(blink_ok);

        // First pose frame has orthogonal bystander vector -> AnchorMismatch!
        t += Duration::from_millis(50);
        assert!(matches!(
            session.process_frame(&frame, t).unwrap(),
            EnrollmentStep::AnchorMismatch { similarity } if similarity < 0.1
        ));

        // Remaining 5 pose captures belong to user -> completes with ONLY user's embeddings.
        let mut completed = None;
        for _ in 0..10 {
            t += Duration::from_millis(50);
            if let EnrollmentStep::Completed { entries } = session.process_frame(&frame, t).unwrap()
            {
                completed = Some(entries);
                break;
            }
        }
        let entries = completed.expect("enrollment should finish cleanly");
        assert_eq!(entries.len(), 5);
        let user_ref = Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap();
        for e in &entries {
            assert!(
                e.embedding().similarity(&user_ref).unwrap() > 0.99,
                "bystander vector must never be mixed into enrolled profile"
            );
        }
    }
}
