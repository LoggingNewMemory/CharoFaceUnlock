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

pub mod align;
pub mod blink;
pub mod camera;
pub mod enrollment;
pub mod error;
pub mod eye_state;
pub mod facemesh;
pub mod frame;
pub mod glasses;
pub mod liveness;
pub mod pipeline;
pub mod pipewire_camera;
pub mod recognition;
pub mod runtime;
pub mod subject;
pub mod temporal;
pub mod traits;
pub mod yunet;

pub use align::{ARCFACE_IMAGE_SIZE, align_face_112, warp_affine_bilinear};
pub use blink::{
    BlinkConfig, BlinkObservation, BlinkState, BlinkVerifier, EyeBlinkConfig, EyeBlinkObservation,
    EyeBlinkState, EyeBlinkVerifier, PASSIVE_EYES_OPEN_THRESHOLD,
};
pub use camera::{CameraConfig, CapturedFrame, V4lCamera};
pub use enrollment::{
    EnrollmentConfig, EnrollmentMode, EnrollmentSession, EnrollmentStage, EnrollmentStep,
};
pub use error::VisionError;
pub use eye_state::{
    EYE_CROP_SIZE_112, EYE_STATE_INPUT_SIZE, EyeStateConfig, MrlEyeStateClassifier,
};
pub use facemesh::{
    FACEMESH_DEFAULT_MARGIN, FACEMESH_INPUT_SIZE, FaceMeshConfig, FaceMeshDetector,
};
pub use frame::Frame;
pub use glasses::{
    DEFAULT_GLASSES_DETECT_THRESHOLD, DEFAULT_GLASSES_REMOVED_THRESHOLD,
    DEFAULT_MASK_REJECT_THRESHOLD, DEFAULT_SUNGLASSES_REJECT_THRESHOLD, FACE_ATTRIB_INPUT_SIZE,
    FaceAttribConfig, FaceAttribNetGlassesDetector, preprocess_face_attrib_rgb,
};
pub use liveness::{
    MINIFASNET_INPUT_SIZE, MINIFASNET_V1SE_SCALE, MINIFASNET_V2_SCALE, MiniFasNetConfig,
    MiniFasNetEnsemble, MiniFasNetModel,
};
pub use pipeline::{
    AuthPipeline, AuthPipelineConfig, BlinkAuthPipeline, FrameAuthOutcome, LivenessPolicy,
};
pub use pipewire_camera::PipeWireCamera;
pub use recognition::{MobileFaceNetConfig, MobileFaceNetEmbedder};
pub use runtime::{InferenceConfig, OptimizationLevel};
pub use subject::{
    AuthSubjectSelection, EnrollmentSubjectSelection, PrimarySubjectConfig, is_same_tracked_face,
    score_primary_candidate, select_auth_subject, select_enrollment_subject,
};
pub use temporal::{
    ConsensusStatus, ConsensusTracker, DEFAULT_CONSENSUS_WINDOW,
    HIGH_LIVENESS_COMPENSATION_THRESHOLD, HIGH_LIVENESS_MATCH_THRESHOLD, NonRigidParallaxChecker,
    ParallaxConfig, ParallaxVerdict, effective_match_threshold,
};
pub use traits::{
    EyeOpenProbabilities, EyeStateClassifier, FaceDetector, FaceEmbedder, FrameSource,
    GlassesAssessment, GlassesDetector, LandmarkDetector, LivenessDetector, LivenessScore,
};
pub use yunet::{YuNetConfig, YuNetDetector};
