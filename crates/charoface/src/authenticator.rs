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

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use faceunlock_core::{
    Appearance, AuthFailureReason, AuthPolicy, AuthRequest, EnrolledEmbedding, IpcResponse,
    ProfileStore, UserProfile,
};
use faceunlock_vision::{
    CameraConfig, CapturedFrame, ConsensusStatus, ConsensusTracker, EyeBlinkConfig,
    EyeBlinkVerifier, EyeStateClassifier, EyeStateConfig, FaceDetector, FaceEmbedder,
    HIGH_LIVENESS_COMPENSATION_THRESHOLD, HIGH_LIVENESS_MATCH_THRESHOLD, InferenceConfig,
    LivenessDetector, LivenessPolicy, MiniFasNetEnsemble, MobileFaceNetConfig,
    MobileFaceNetEmbedder, MrlEyeStateClassifier, NonRigidParallaxChecker,
    PASSIVE_EYES_OPEN_THRESHOLD, ParallaxConfig, ParallaxVerdict, PipeWireCamera,
    PrimarySubjectConfig, V4lCamera, VisionError, YuNetConfig, YuNetDetector,
    effective_match_threshold, select_auth_subject,
};
use tracing::{debug, info, warn};

use crate::prewarm::CameraPrewarmer;
use crate::profile_cache::ProfileCache;

/// Consecutive low-light frames (after initial cold-sensor ramp-up) required before aborting early.
const LOW_LIGHT_ABORT_FRAMES: usize = 3;

/// Maximum initial dark frames silently skipped while a newly opened V4L2 sensor stabilizes exposure.
const MAX_COLD_SENSOR_DARK_FRAMES: usize = 6;

/// Brief pause before retrying V4L2 open on `EBUSY` so cooperating apps (e.g. `charoface-gui`)
/// finish releasing `/dev/video*` on screen lock before falling back to PipeWire.
const EBUSY_RETRY_DELAY: Duration = Duration::from_millis(150);

enum ActiveCamera {
    V4l(V4lCamera),
    PipeWire(PipeWireCamera),
}

impl ActiveCamera {
    #[inline]
    fn backend_name(&self) -> &'static str {
        match self {
            Self::V4l(_) => "v4l2",
            Self::PipeWire(_) => "pipewire",
        }
    }

    #[inline]
    fn capture_frame_fast_gated(
        &mut self,
        min_luminance: f32,
    ) -> Result<CapturedFrame, VisionError> {
        match self {
            Self::V4l(cam) => cam.capture_frame_fast_gated(min_luminance),
            Self::PipeWire(cam) => cam.capture_frame_fast_gated(min_luminance),
        }
    }
}

fn is_ebusy(err: &VisionError) -> bool {
    matches!(err, VisionError::CameraIo(io_err) if io_err.raw_os_error() == Some(libc::EBUSY))
}

/// Contract decoupling the async IPC server from concrete camera/ONNX inference.
pub trait Authenticator: Send + Sync {
    fn authenticate(&self, request: &AuthRequest) -> IpcResponse;

    /// Returns non-sensitive enrollment metadata for `username`.
    fn profile_info(&self, username: &str) -> IpcResponse {
        IpcResponse::ProfileInfo {
            username: username.to_owned(),
            enrolled: false,
            standard_vectors: 0,
            glasses_vectors: 0,
            total_vectors: 0,
            created_unix_secs: None,
        }
    }

    /// Saves newly enrolled face embeddings for `username` (authorized by a root-issued token).
    fn commit_profile(
        &self,
        _username: &str,
        _entries: Vec<EnrolledEmbedding>,
        _replace_all: bool,
    ) -> IpcResponse {
        IpcResponse::AuthFailed {
            reason: AuthFailureReason::Unauthorized,
        }
    }
}

/// Runtime thresholds for [`VisionAuthenticator`].
#[derive(Debug, Clone)]
pub struct VisionAuthConfig {
    pub camera_device: PathBuf,
    pub policy: LivenessPolicy,
    pub match_threshold: f32,
    pub liveness_threshold: f32,
    pub consensus_frames: usize,
    pub parallax_frames: usize,
    pub min_luminance: f32,
}

struct LoadedModels {
    detector: YuNetDetector,
    embedder: MobileFaceNetEmbedder,
    liveness: Option<MiniFasNetEnsemble>,
    eye_state: Option<MrlEyeStateClassifier>,
}

/// Preloads ONNX models and enrolled user profiles once in RAM, claims a D-Bus pre-warmed
/// `/dev/video*` camera when available (or opens on demand), and logs stage-by-stage latency probes.
pub struct VisionAuthenticator<S> {
    profiles: ProfileCache<S>,
    config: VisionAuthConfig,
    models: Mutex<LoadedModels>,
    prewarmer: Option<Arc<CameraPrewarmer>>,
}

impl<S: ProfileStore + Send + Sync> VisionAuthenticator<S> {
    /// Eager-loads the required ONNX models from `models_dir` and all enrolled profiles into RAM.
    pub fn load(
        store: S,
        data_dir: Option<PathBuf>,
        models_dir: &Path,
        config: VisionAuthConfig,
        prewarmer: Option<Arc<CameraPrewarmer>>,
    ) -> Result<Self, VisionError> {
        let start = Instant::now();
        let profiles = ProfileCache::eager_load(store, data_dir);
        let detector =
            YuNetDetector::from_file(models_dir.join("yunet.onnx"), YuNetConfig::default())?;
        let embedder = MobileFaceNetEmbedder::from_file(
            models_dir.join("mobilefacenet.onnx"),
            MobileFaceNetConfig::default(),
        )?;

        // Preload both passive anti-spoof and eye-state CNN models when present so clients
        // (PAM services / faceunlock-ctl) can choose blink vs no-blink per request.
        let v2_path = models_dir.join("minifasnet_v2.onnx");
        let v1se_path = models_dir.join("minifasnet_v1se.onnx");
        let need_passive = matches!(
            config.policy,
            LivenessPolicy::Passive | LivenessPolicy::PassiveAndBlink
        );
        let liveness = if need_passive || (v2_path.exists() && v1se_path.exists()) {
            Some(MiniFasNetEnsemble::from_files(
                &v2_path,
                &v1se_path,
                InferenceConfig::default(),
            )?)
        } else {
            None
        };

        let eye_state_path = models_dir.join("eye_state.onnx");
        let need_blink = matches!(
            config.policy,
            LivenessPolicy::Blink | LivenessPolicy::PassiveAndBlink
        );
        let eye_state = if need_blink || eye_state_path.exists() {
            Some(MrlEyeStateClassifier::from_file(
                &eye_state_path,
                EyeStateConfig::default(),
            )?)
        } else {
            None
        };

        info!(
            elapsed_ms = start.elapsed().as_millis(),
            default_policy = ?config.policy,
            passive_ready = liveness.is_some(),
            blink_ready = eye_state.is_some(),
            cached_profiles = profiles.cached_count(),
            prewarm_enabled = prewarmer.is_some(),
            "Preloaded ONNX models and enrolled profiles into daemon memory"
        );

        Ok(Self {
            profiles,
            config,
            models: Mutex::new(LoadedModels {
                detector,
                embedder,
                liveness,
                eye_state,
            }),
            prewarmer,
        })
    }
}

impl<S: ProfileStore + Send + Sync> Authenticator for VisionAuthenticator<S> {
    fn profile_info(&self, username: &str) -> IpcResponse {
        match self.profiles.get(username) {
            Ok(profile) => IpcResponse::ProfileInfo {
                username: profile.username().to_owned(),
                enrolled: true,
                standard_vectors: profile.count_for_appearance(Appearance::Standard),
                glasses_vectors: profile.count_for_appearance(Appearance::WithGlasses),
                total_vectors: profile.entries().len(),
                created_unix_secs: Some(profile.created_unix_secs()),
            },
            Err(_) => IpcResponse::ProfileInfo {
                username: username.to_owned(),
                enrolled: false,
                standard_vectors: 0,
                glasses_vectors: 0,
                total_vectors: 0,
                created_unix_secs: None,
            },
        }
    }

    fn commit_profile(
        &self,
        username: &str,
        entries: Vec<EnrolledEmbedding>,
        replace_all: bool,
    ) -> IpcResponse {
        if entries.is_empty() {
            return IpcResponse::AuthFailed {
                reason: AuthFailureReason::InternalError("empty enrollment batch".into()),
            };
        }

        let profile_res = if replace_all {
            UserProfile::new(username, entries)
        } else {
            let mut standard = Vec::new();
            let mut with_glasses = Vec::new();
            for entry in entries {
                match entry.appearance() {
                    Appearance::Standard => standard.push(entry),
                    Appearance::WithGlasses => with_glasses.push(entry),
                }
            }
            match self.profiles.get(username) {
                Ok(existing) => {
                    let mut updated = (*existing).clone();
                    let r1 = if !standard.is_empty() {
                        updated.upsert_appearance(Appearance::Standard, standard)
                    } else {
                        Ok(())
                    };
                    let r2 = if !with_glasses.is_empty() {
                        updated.upsert_appearance(Appearance::WithGlasses, with_glasses)
                    } else {
                        Ok(())
                    };
                    r1.and(r2).map(|()| updated)
                }
                Err(_) => {
                    let mut all = standard;
                    all.extend(with_glasses);
                    UserProfile::new(username, all)
                }
            }
        };

        match profile_res.and_then(|p| self.profiles.save(&p)) {
            Ok(()) => {
                info!(
                    user = username,
                    replace_all, "Saved enrolled face profile via daemon"
                );
                IpcResponse::Ack
            }
            Err(err) => {
                warn!(user = username, error = %err, "Failed to save enrolled face profile");
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::InternalError(err.to_string()),
                }
            }
        }
    }

    fn authenticate(&self, request: &AuthRequest) -> IpcResponse {
        let t_req = Instant::now();
        let username = request.username();

        let profile = match self.profiles.get(username) {
            Ok(p) => p,
            Err(err) => {
                debug!(user = username, error = %err, "User profile not available");
                return IpcResponse::AuthFailed {
                    reason: AuthFailureReason::UserNotEnrolled,
                };
            }
        };
        let t_profile_ms = t_req.elapsed().as_millis() as u64;

        let active_policy = request
            .policy()
            .map(resolve_policy)
            .unwrap_or(self.config.policy);

        let enrolled = profile.embeddings();
        let mut blink = EyeBlinkVerifier::new(EyeBlinkConfig::default());
        let mut parallax = NonRigidParallaxChecker::new(ParallaxConfig {
            window_frames: self.config.parallax_frames.max(2),
            ..ParallaxConfig::default()
        });
        let mut consensus = ConsensusTracker::new(self.config.consensus_frames);

        // Mark auth active so D-Bus pre-warmer won't contend with /dev/video0 during auth.
        let _auth_guard = self.prewarmer.as_ref().map(|pw| pw.mark_auth_active());

        // Lock preloaded models (serializing camera & ONNX access cleanly across concurrent PAM calls).
        let mut models = match self.models.lock() {
            Ok(guard) => guard,
            Err(_) => {
                return IpcResponse::AuthFailed {
                    reason: AuthFailureReason::InternalError("model lock poisoned".into()),
                };
            }
        };

        let deadline = t_req + Duration::from_millis(request.timeout_ms());
        let poll_timeout = Duration::from_millis(request.timeout_ms().min(2000));

        // Claim a D-Bus pre-warmed camera (waiting cleanly if pre-warm is mid-open so we
        // never race on /dev/video0 and hit EBUSY); otherwise open V4L2 on demand, retrying
        // briefly on EBUSY and falling back to shared PipeWire capture if another app holds
        // the webcam through PipeWire.
        let (mut camera, prewarmed, mut dark_skipped) = if let Some(ref pw) = self.prewarmer
            && let Some((cam, skipped)) = pw.take_or_wait(poll_timeout)
        {
            (ActiveCamera::V4l(cam), true, skipped)
        } else {
            let cam_cfg = CameraConfig::default()
                .with_device(&self.config.camera_device)
                .with_warmup_frames(0)
                .with_timeout(Some(poll_timeout));
            match V4lCamera::open(&cam_cfg) {
                Ok(cam) => (ActiveCamera::V4l(cam), false, 0usize),
                Err(err) if is_ebusy(&err) => {
                    debug!(
                        device = %self.config.camera_device.display(),
                        "V4L2 returned EBUSY; retrying briefly before PipeWire shared fallback"
                    );
                    std::thread::sleep(EBUSY_RETRY_DELAY);
                    match V4lCamera::open(&cam_cfg) {
                        Ok(cam) => (ActiveCamera::V4l(cam), false, 0usize),
                        Err(retry_err) if is_ebusy(&retry_err) => {
                            match PipeWireCamera::open_for_user(
                                username,
                                cam_cfg.width,
                                cam_cfg.height,
                                poll_timeout,
                            ) {
                                Ok(pw_cam) => (ActiveCamera::PipeWire(pw_cam), false, 0usize),
                                Err(pw_err) => {
                                    warn!(
                                        device = %self.config.camera_device.display(),
                                        v4l_error = %retry_err,
                                        pipewire_error = %pw_err,
                                        "Camera busy and PipeWire fallback unavailable"
                                    );
                                    return IpcResponse::AuthFailed {
                                        reason: AuthFailureReason::CameraBusy,
                                    };
                                }
                            }
                        }
                        Err(retry_err) => {
                            warn!(device = %self.config.camera_device.display(), error = %retry_err, "Failed to open camera");
                            return IpcResponse::AuthFailed {
                                reason: AuthFailureReason::InternalError(format!(
                                    "camera error: {retry_err}"
                                )),
                            };
                        }
                    }
                }
                Err(err) => {
                    warn!(device = %self.config.camera_device.display(), error = %err, "Failed to open camera");
                    return IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(format!("camera error: {err}")),
                    };
                }
            }
        };
        let t_cam_open_ms = t_req.elapsed().as_millis() as u64;

        let mut t_first_frame_ms: Option<u64> = None;
        let mut t_face_found_ms: Option<u64> = None;
        let mut raw_frame_index = 0usize;
        let mut low_light_streak = 0usize;
        let mut saw_spoof = false;
        let mut tracked_bbox = None;
        let auth_subject_cfg = PrimarySubjectConfig::for_auth();

        while Instant::now() < deadline {
            raw_frame_index += 1;
            let frame = match camera.capture_frame_fast_gated(self.config.min_luminance) {
                Ok(CapturedFrame::DarkSkipped { luminance }) => {
                    dark_skipped += 1;
                    // On cold sensor open, ignore initial dark auto-exposure frames without
                    // triggering LowLight abort or wasting CPU on RGB decode / YuNet.
                    let in_cold_warmup =
                        !prewarmed && raw_frame_index <= MAX_COLD_SENSOR_DARK_FRAMES;
                    if in_cold_warmup {
                        debug!(
                            user = username,
                            frame = raw_frame_index,
                            luminance,
                            "Fast luma gate skipped cold-start dark frame before YuNet"
                        );
                        continue;
                    }
                    low_light_streak += 1;
                    if low_light_streak >= LOW_LIGHT_ABORT_FRAMES {
                        let elapsed_ms = t_req.elapsed().as_millis() as u64;
                        info!(
                            user = username,
                            luminance,
                            prewarmed,
                            t_profile_ms,
                            t_cam_open_ms,
                            dark_skipped,
                            elapsed_ms,
                            "Aborting auth early due to low light"
                        );
                        return IpcResponse::AuthFailed {
                            reason: AuthFailureReason::LowLight,
                        };
                    }
                    continue;
                }
                Ok(CapturedFrame::Ready { frame, .. }) => {
                    if t_first_frame_ms.is_none() {
                        t_first_frame_ms = Some(t_req.elapsed().as_millis() as u64);
                    }
                    low_light_streak = 0;
                    frame
                }
                Err(err) => {
                    warn!(error = %err, "Frame capture error");
                    break;
                }
            };

            let detections = match models.detector.detect(&frame) {
                Ok(dets) => dets,
                Err(err) => {
                    return IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(err.to_string()),
                    };
                }
            };
            let Some(sel) = select_auth_subject(
                &detections,
                frame.width(),
                frame.height(),
                tracked_bbox,
                &auth_subject_cfg,
            ) else {
                tracked_bbox = None;
                blink.reset();
                parallax.reset();
                consensus.reset();
                continue;
            };
            if t_face_found_ms.is_none() {
                t_face_found_ms = Some(t_req.elapsed().as_millis() as u64);
            }
            if sel.switched_track {
                debug!(
                    user = username,
                    "Tracked foreground face changed; resetting parallax and blink window"
                );
                blink.reset();
                parallax.reset();
            }
            let detection = sel.detection;
            tracked_bbox = Some(detection.bbox);

            // Stage 0: 4-frame non-rigid / 3D parallax check using YuNet's 5 landmarks (~120 ms).
            let parallax_verdict = parallax.update(&detection);
            if let ParallaxVerdict::RigidStatic {
                internal_span,
                global_shift,
            } = parallax_verdict
            {
                debug!(
                    user = username,
                    internal_span,
                    global_shift,
                    "Non-rigid 3D parallax check rejected rigid/static face"
                );
                saw_spoof = true;
                consensus.reset();
                continue;
            }

            // Stage 1: Optional passive anti-spoofing first (MiniFASNet >= 0.90), crowd-aware
            // when a background bystander could bleed into the wide 4.0x v1se crop.
            let mut passive_score = None;
            if matches!(
                active_policy,
                LivenessPolicy::Passive | LivenessPolicy::PassiveAndBlink
            ) && let Some(ref mut liveness) = models.liveness
            {
                match liveness.assess_with_context(&frame, &detection.bbox, sel.bystanders_present)
                {
                    Ok(score) if !score.is_live(self.config.liveness_threshold) => {
                        debug!(
                            user = username,
                            real = score.real_probability(),
                            "Passive anti-spoof rejected frame"
                        );
                        saw_spoof = true;
                        blink.reset();
                        consensus.reset();
                        continue;
                    }
                    Ok(score) => {
                        passive_score = Some(score);
                    }
                    Err(err) => {
                        return IpcResponse::AuthFailed {
                            reason: AuthFailureReason::InternalError(err.to_string()),
                        };
                    }
                }
            }

            // Align 112x112 once and reuse for both batched eye-state CNN and MobileFaceNet.
            let aligned = match frame.align_face_112(&detection) {
                Ok(a) => a,
                Err(err) => {
                    return IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(err.to_string()),
                    };
                }
            };

            // Stage 2: Eye-state evaluation — passive awake check (>= 0.45) vs full blink (<= 0.25).
            if let Some(ref mut eye_clf) = models.eye_state {
                let probs = match eye_clf.classify_aligned(&aligned) {
                    Ok(p) => p,
                    Err(err) => {
                        return IpcResponse::AuthFailed {
                            reason: AuthFailureReason::InternalError(err.to_string()),
                        };
                    }
                };

                if matches!(
                    active_policy,
                    LivenessPolicy::Blink | LivenessPolicy::PassiveAndBlink
                ) {
                    let obs = blink.update(probs, detection.landmarks.nose, Instant::now());
                    debug!(
                        user = username,
                        p_open_l = obs.prob_open_left,
                        p_open_r = obs.prob_open_right,
                        state = ?obs.state,
                        "Eye-state blink update"
                    );
                    if !obs.state.is_verified() {
                        consensus.record_miss();
                        continue;
                    }
                } else if !probs.is_passively_open(PASSIVE_EYES_OPEN_THRESHOLD) {
                    // Passive mode: allow looking down at the monitor (>= 0.45) while
                    // skipping eyes-shut frames (< 0.45) without wiping the 3-of-5 window.
                    debug!(
                        user = username,
                        p_open_l = probs.left(),
                        p_open_r = probs.right(),
                        "Passive mode skipped eyes-closed frame"
                    );
                    consensus.record_miss();
                    continue;
                }
            }

            // Stage 3: MobileFaceNet identity comparison on aligned 112x112 + 3-of-5 sliding window.
            let live_emb = match models.embedder.extract(&aligned) {
                Ok(e) => e,
                Err(err) => {
                    return IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(err.to_string()),
                    };
                }
            };

            let active_threshold = effective_match_threshold(
                self.config.match_threshold,
                HIGH_LIVENESS_COMPENSATION_THRESHOLD,
                HIGH_LIVENESS_MATCH_THRESHOLD,
                passive_score,
                parallax_verdict,
            );

            match live_emb.best_match_score(&enrolled) {
                Ok(Some(sim)) if sim >= active_threshold => match consensus.record_pass(sim) {
                    ConsensusStatus::Confirmed {
                        frames,
                        best_similarity,
                        ..
                    } if parallax_verdict.is_live() => {
                        let elapsed_ms = t_req.elapsed().as_millis() as u64;
                        info!(
                            user = username,
                            policy = ?active_policy,
                            camera = camera.backend_name(),
                            similarity = best_similarity,
                            threshold = active_threshold,
                            consensus_frames = frames,
                            prewarmed,
                            t_profile_ms,
                            t_cam_open_ms,
                            t_first_frame_ms = t_first_frame_ms.unwrap_or(elapsed_ms),
                            t_face_found_ms = t_face_found_ms.unwrap_or(elapsed_ms),
                            dark_skipped,
                            elapsed_ms,
                            "Face authentication succeeded"
                        );
                        return IpcResponse::AuthSuccess {
                            username: username.to_owned(),
                            similarity: best_similarity,
                            elapsed_ms,
                        };
                    }
                    ConsensusStatus::Confirmed { frames, .. } => {
                        debug!(
                            user = username,
                            consensus_frames = frames,
                            parallax = ?parallax_verdict,
                            "Consensus reached; waiting for 4-frame non-rigid parallax window"
                        );
                    }
                    ConsensusStatus::Pending {
                        streak, required, ..
                    } => {
                        debug!(
                            user = username,
                            streak,
                            required,
                            sim,
                            threshold = active_threshold,
                            "Building sliding-window consensus"
                        );
                    }
                },
                Ok(best) => {
                    debug!(
                        user = username,
                        best_sim = ?best,
                        threshold = active_threshold,
                        "Frame below similarity threshold; recording sliding-window miss"
                    );
                    consensus.record_miss();
                }
                Err(err) => {
                    return IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(err.to_string()),
                    };
                }
            }
        }

        let elapsed_ms = t_req.elapsed().as_millis() as u64;
        let reason = if saw_spoof {
            AuthFailureReason::SpoofDetected
        } else {
            AuthFailureReason::Timeout
        };
        info!(
            user = username,
            policy = ?active_policy,
            camera = camera.backend_name(),
            reason = ?reason,
            prewarmed,
            t_profile_ms,
            t_cam_open_ms,
            t_first_frame_ms = ?t_first_frame_ms,
            t_face_found_ms = ?t_face_found_ms,
            dark_skipped,
            elapsed_ms,
            "Face authentication failed"
        );
        IpcResponse::AuthFailed { reason }
    }
}

fn resolve_policy(policy: AuthPolicy) -> LivenessPolicy {
    match policy {
        AuthPolicy::Passive => LivenessPolicy::Passive,
        AuthPolicy::Blink => LivenessPolicy::Blink,
        AuthPolicy::PassiveAndBlink => LivenessPolicy::PassiveAndBlink,
    }
}
