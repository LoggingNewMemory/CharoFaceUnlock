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

//! On-demand V4L2 camera controller supporting both live telemetry preview
//! (YuNet + batched MRL Eye-State CNN + MiniFASNet liveness) and interactive
//! 5-angle + glasses in-app face enrollment via [`EnrollmentSession`].

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use eframe::egui;
use faceunlock_core::{Appearance, BoundingBox, EnrolledEmbedding, Point2D, PoseTarget};
use faceunlock_vision::{
    CameraConfig, EnrollmentConfig, EnrollmentSession, EnrollmentStep, EyeBlinkConfig,
    EyeStateClassifier, EyeStateConfig, FaceDetector, FaceMeshConfig, FaceMeshDetector,
    FrameSource, InferenceConfig, LivenessDetector, MiniFasNetEnsemble, MobileFaceNetConfig,
    MobileFaceNetEmbedder, MrlEyeStateClassifier, V4lCamera, YuNetConfig, YuNetDetector,
};

use crate::system::resolve_models_dir;

/// Active camera worker mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Idle,
    Preview,
    Enroll(Appearance),
}

/// Live enrollment state rendered inside the Face Profiles wizard.
#[derive(Debug, Clone)]
pub struct EnrollmentHud {
    pub appearance: Appearance,
    pub stage_label: String,
    pub guidance: String,
    pub active_pose: Option<PoseTarget>,
    pub pose_counts: [usize; 5],
    pub frames_per_pose: usize,
    pub yaw_deg: Option<f32>,
    pub pitch_deg: Option<f32>,
    pub completed: Option<Vec<EnrolledEmbedding>>,
}

impl EnrollmentHud {
    fn new(appearance: Appearance, frames_per_pose: usize) -> Self {
        Self {
            appearance,
            stage_label: "Stage 1/3 · Center & Liveness".to_string(),
            guidance: "Center your face in the camera frame in even lighting...".to_string(),
            active_pose: None,
            pose_counts: [0; 5],
            frames_per_pose,
            yaw_deg: None,
            pitch_deg: None,
            completed: None,
        }
    }
}

/// Latest processed camera frame & telemetry emitted by the worker thread.
#[derive(Clone)]
pub struct PreviewSample {
    pub image: egui::ColorImage,
    pub width: u32,
    pub height: u32,
    pub luminance: f32,
    pub bbox: Option<BoundingBox>,
    pub left_eye_center: Option<Point2D>,
    pub right_eye_center: Option<Point2D>,
    pub eye_open_left: Option<f32>,
    pub eye_open_right: Option<f32>,
    pub liveness_real: Option<f32>,
}

/// Manages an optional background V4L2 capture / enrollment worker.
pub struct CameraPreviewController {
    running: Arc<AtomicBool>,
    mode: CameraMode,
    latest: Arc<Mutex<Option<PreviewSample>>>,
    enrollment_hud: Arc<Mutex<Option<EnrollmentHud>>>,
    error: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<()>>,
    device: PathBuf,
}

impl Default for CameraPreviewController {
    fn default() -> Self {
        let first = list_v4l_devices()
            .into_iter()
            .next()
            .unwrap_or_else(|| PathBuf::from("/dev/video0"));
        Self::new(first)
    }
}

impl CameraPreviewController {
    pub fn new(device: PathBuf) -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            mode: CameraMode::Idle,
            latest: Arc::new(Mutex::new(None)),
            enrollment_hud: Arc::new(Mutex::new(None)),
            error: Arc::new(Mutex::new(None)),
            worker: None,
            device,
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn mode(&self) -> CameraMode {
        if self.is_running() {
            self.mode
        } else {
            CameraMode::Idle
        }
    }

    pub fn device(&self) -> &PathBuf {
        &self.device
    }

    pub fn device_display(&self) -> String {
        self.device.display().to_string()
    }

    pub fn set_device(&mut self, device: PathBuf) {
        if self.device != device {
            let was_preview = self.mode() == CameraMode::Preview;
            self.stop();
            self.device = device;
            let _ = was_preview;
        }
    }

    pub fn last_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }

    pub fn latest_sample(&self) -> Option<PreviewSample> {
        self.latest.lock().ok().and_then(|g| g.clone())
    }

    pub fn enrollment_hud(&self) -> Option<EnrollmentHud> {
        self.enrollment_hud.lock().ok().and_then(|g| g.clone())
    }

    /// Takes the completed embedding vector batch once enrollment finishes.
    pub fn take_completed_enrollment(&mut self) -> Option<(Appearance, Vec<EnrolledEmbedding>)> {
        let mut guard = self.enrollment_hud.lock().ok()?;
        let hud = guard.as_mut()?;
        let entries = hud.completed.take()?;
        let appearance = hud.appearance;
        drop(guard);
        self.stop();
        Some((appearance, entries))
    }

    /// Starts on-demand V4L2 preview with live YuNet + batched Eye-State CNN + MiniFASNet HUD.
    pub fn start_preview(&mut self, ctx: egui::Context) {
        self.stop();
        self.running.store(true, Ordering::SeqCst);
        self.mode = CameraMode::Preview;
        if let Ok(mut e) = self.error.lock() {
            *e = None;
        }
        if let Ok(mut h) = self.enrollment_hud.lock() {
            *h = None;
        }

        let running = Arc::clone(&self.running);
        let latest = Arc::clone(&self.latest);
        let error = Arc::clone(&self.error);
        let device = self.device.clone();

        self.worker = Some(thread::spawn(move || {
            let cfg = CameraConfig::default()
                .with_device(&device)
                .with_timeout(Some(Duration::from_millis(1200)));

            let mut camera = match V4lCamera::open(&cfg) {
                Ok(cam) => cam,
                Err(err) => {
                    if let Ok(mut e) = error.lock() {
                        *e = Some(format!("Camera unavailable ({}): {err}", device.display()));
                    }
                    running.store(false, Ordering::SeqCst);
                    ctx.request_repaint();
                    return;
                }
            };

            let models_dir = resolve_models_dir();
            let mut detector =
                YuNetDetector::from_file(models_dir.join("yunet.onnx"), YuNetConfig::default())
                    .ok();
            let mut eye_state = MrlEyeStateClassifier::from_file(
                models_dir.join("eye_state.onnx"),
                EyeStateConfig::default(),
            )
            .ok();
            let mut liveness = MiniFasNetEnsemble::from_files(
                models_dir.join("minifasnet_v2.onnx"),
                models_dir.join("minifasnet_v1se.onnx"),
                InferenceConfig::default(),
            )
            .ok();

            let mut frame_idx: u64 = 0;
            let mut cached_liveness: Option<f32> = None;

            while running.load(Ordering::Relaxed) {
                match camera.capture_frame() {
                    Ok(frame) => {
                        frame_idx = frame_idx.wrapping_add(1);
                        let luminance = frame.mean_luminance();
                        let width = frame.width();
                        let height = frame.height();

                        let mut bbox = None;
                        let mut left_eye_center = None;
                        let mut right_eye_center = None;
                        let mut eye_open_left = None;
                        let mut eye_open_right = None;

                        if let Some(ref mut det) = detector
                            && let Ok(faces) = det.detect(&frame)
                            && let Some(face) = faces.first()
                        {
                            bbox = Some(face.bbox);
                            left_eye_center = Some(face.landmarks.left_eye);
                            right_eye_center = Some(face.landmarks.right_eye);

                            if let Some(ref mut clf) = eye_state
                                && let Ok(aligned) = frame.align_face_112(face)
                                && let Ok(probs) = clf.classify_aligned(&aligned)
                            {
                                eye_open_left = Some(probs.left());
                                eye_open_right = Some(probs.right());
                            }
                            if frame_idx % 3 == 1
                                && let Some(ref mut fas) = liveness
                                && let Ok(score) = fas.assess(&frame, &face.bbox)
                            {
                                cached_liveness = Some(score.real_probability());
                            }
                        } else {
                            cached_liveness = None;
                        }

                        let color_img = egui::ColorImage::from_rgb(
                            [width as usize, height as usize],
                            frame.as_rgb(),
                        );

                        if let Ok(mut slot) = latest.lock() {
                            *slot = Some(PreviewSample {
                                image: color_img,
                                width,
                                height,
                                luminance,
                                bbox,
                                left_eye_center,
                                right_eye_center,
                                eye_open_left,
                                eye_open_right,
                                liveness_real: cached_liveness,
                            });
                        }
                        ctx.request_repaint();
                    }
                    Err(err) => {
                        if let Ok(mut e) = error.lock() {
                            *e = Some(format!("Frame error: {err}"));
                        }
                        break;
                    }
                }
                thread::sleep(Duration::from_millis(12));
            }

            running.store(false, Ordering::SeqCst);
            ctx.request_repaint();
        }));
    }

    /// Starts the real in-app 5-angle + blink-gated enrollment wizard for `appearance`.
    pub fn start_enrollment(&mut self, ctx: egui::Context, appearance: Appearance) {
        self.stop();
        self.running.store(true, Ordering::SeqCst);
        self.mode = CameraMode::Enroll(appearance);
        if let Ok(mut e) = self.error.lock() {
            *e = None;
        }
        let frames_per_pose = 3usize;
        if let Ok(mut h) = self.enrollment_hud.lock() {
            *h = Some(EnrollmentHud::new(appearance, frames_per_pose));
        }

        let running = Arc::clone(&self.running);
        let latest = Arc::clone(&self.latest);
        let hud_arc = Arc::clone(&self.enrollment_hud);
        let error = Arc::clone(&self.error);
        let device = self.device.clone();

        self.worker = Some(thread::spawn(move || {
            let models_dir = resolve_models_dir();
            let detector = match YuNetDetector::from_file(
                models_dir.join("yunet.onnx"),
                YuNetConfig::default(),
            ) {
                Ok(d) => d,
                Err(err) => {
                    set_err(&error, &running, &ctx, format!("YuNet load failed: {err}"));
                    return;
                }
            };
            let landmarks = match FaceMeshDetector::from_file(
                models_dir.join("facemesh.onnx"),
                FaceMeshConfig::default(),
            ) {
                Ok(m) => m,
                Err(err) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        format!("FaceMesh load failed: {err}"),
                    );
                    return;
                }
            };
            let eye_state = match MrlEyeStateClassifier::from_file(
                models_dir.join("eye_state.onnx"),
                EyeStateConfig::default(),
            ) {
                Ok(c) => c,
                Err(err) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        format!("Eye-state model load failed: {err}"),
                    );
                    return;
                }
            };
            let embedder = match MobileFaceNetEmbedder::from_file(
                models_dir.join("mobilefacenet.onnx"),
                MobileFaceNetConfig::default(),
            ) {
                Ok(e) => e,
                Err(err) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        format!("MobileFaceNet load failed: {err}"),
                    );
                    return;
                }
            };
            let liveness = MiniFasNetEnsemble::from_files(
                models_dir.join("minifasnet_v2.onnx"),
                models_dir.join("minifasnet_v1se.onnx"),
                InferenceConfig::default(),
            )
            .ok();

            let cfg = CameraConfig::default()
                .with_device(&device)
                .with_timeout(Some(Duration::from_millis(1200)));
            let mut camera = match V4lCamera::open(&cfg) {
                Ok(cam) => cam,
                Err(err) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        format!("Camera unavailable ({}): {err}", device.display()),
                    );
                    return;
                }
            };

            let enroll_cfg = EnrollmentConfig {
                frames_per_pose,
                appearance,
                require_passive_liveness: liveness.is_some(),
                blink: EyeBlinkConfig::default(),
                ..EnrollmentConfig::default()
            };

            let mut session = EnrollmentSession::new(
                detector, liveness, landmarks, eye_state, embedder, enroll_cfg,
            );

            while running.load(Ordering::Relaxed) {
                let frame = match camera.capture_frame() {
                    Ok(f) => f,
                    Err(err) => {
                        set_err(&error, &running, &ctx, format!("Frame error: {err}"));
                        return;
                    }
                };

                let luminance = frame.mean_luminance();
                let width = frame.width();
                let height = frame.height();
                let color_img =
                    egui::ColorImage::from_rgb([width as usize, height as usize], frame.as_rgb());

                let mut eye_open_left = None;
                let mut eye_open_right = None;
                let mut liveness_real = None;

                match session.process_frame(&frame, Instant::now()) {
                    Ok(step) => {
                        if let Ok(mut guard) = hud_arc.lock()
                            && let Some(hud) = guard.as_mut()
                        {
                            match step {
                                EnrollmentStep::LowLight { luminance } => {
                                    hud.stage_label = "Stage 1/3 · Lighting Check".to_string();
                                    hud.guidance = format!(
                                        "Too dark (luma {luminance:.0} < 40) — increase room or screen light."
                                    );
                                }
                                EnrollmentStep::NoFace => {
                                    hud.guidance =
                                        "No face detected — look straight at the camera."
                                            .to_string();
                                }
                                EnrollmentStep::MultipleFaces { count } => {
                                    hud.guidance = format!(
                                        "{count} faces detected — ensure only your face is in frame."
                                    );
                                }
                                EnrollmentStep::FaceTooSmall { .. } => {
                                    hud.guidance =
                                        "Move slightly closer to the webcam.".to_string();
                                }
                                EnrollmentStep::FaceNotCentered { .. } => {
                                    hud.guidance =
                                        "Center your face inside the viewfinder.".to_string();
                                }
                                EnrollmentStep::SpoofRejected { liveness } => {
                                    liveness_real = Some(liveness.real_probability());
                                    hud.stage_label = "Stage 1/3 · Passive Liveness".to_string();
                                    hud.guidance = format!(
                                        "Hold still in even light (liveness {:.2} < 0.90; avoid heavy lens glare).",
                                        liveness.real_probability()
                                    );
                                }
                                EnrollmentStep::FramingProgress {
                                    stable_frames,
                                    required,
                                    liveness,
                                } => {
                                    liveness_real = liveness.map(|s| s.real_probability());
                                    hud.stage_label = "Stage 1/3 · Framing & Liveness".to_string();
                                    hud.guidance =
                                        format!("Hold steady... ({stable_frames}/{required})");
                                }
                                EnrollmentStep::BlinkProgress { blink } => {
                                    eye_open_left = Some(blink.prob_open_left);
                                    eye_open_right = Some(blink.prob_open_right);
                                    hud.stage_label = "Stage 2/3 · Blink Challenge".to_string();
                                    hud.guidance =
                                        "Blink once naturally to verify liveness...".to_string();
                                }
                                EnrollmentStep::BlinkVerified => {
                                    hud.stage_label = "Stage 3/3 · 5-Angle Capture".to_string();
                                    hud.guidance =
                                        "Blink verified! Follow the 5 head-angle prompts..."
                                            .to_string();
                                }
                                EnrollmentStep::PoseGuide {
                                    target,
                                    current,
                                    captured,
                                    required,
                                    pose_index,
                                    ..
                                } => {
                                    hud.stage_label = format!(
                                        "Stage 3/3 · Pose {}/5 ({:?})",
                                        pose_index + 1,
                                        target
                                    );
                                    hud.guidance =
                                        format!("{} ({captured}/{required})", target.prompt());
                                    hud.active_pose = Some(target);
                                    if pose_index < 5 {
                                        hud.pose_counts[pose_index] = captured;
                                    }
                                    hud.yaw_deg = Some(current.yaw_deg);
                                    hud.pitch_deg = Some(current.pitch_deg);
                                }
                                EnrollmentStep::PoseSampleCaptured {
                                    target,
                                    current,
                                    captured,
                                    required,
                                    pose_index,
                                    ..
                                } => {
                                    hud.stage_label = format!(
                                        "Stage 3/3 · Pose {}/5 ({:?})",
                                        pose_index + 1,
                                        target
                                    );
                                    hud.guidance =
                                        format!("Captured {:?} ({captured}/{required})", target);
                                    hud.active_pose = Some(target);
                                    if pose_index < 5 {
                                        hud.pose_counts[pose_index] = captured;
                                    }
                                    hud.yaw_deg = Some(current.yaw_deg);
                                    hud.pitch_deg = Some(current.pitch_deg);
                                }
                                EnrollmentStep::Completed { entries } => {
                                    hud.stage_label = "Enrollment Complete".to_string();
                                    hud.guidance = format!(
                                        "Captured {} embeddings! Saving profile via Polkit...",
                                        entries.len()
                                    );
                                    hud.pose_counts = [frames_per_pose; 5];
                                    hud.completed = Some(entries);
                                    running.store(false, Ordering::SeqCst);
                                }
                            }
                        }
                    }
                    Err(err) => {
                        set_err(&error, &running, &ctx, format!("Enrollment error: {err}"));
                        return;
                    }
                }

                if let Ok(mut slot) = latest.lock() {
                    *slot = Some(PreviewSample {
                        image: color_img,
                        width,
                        height,
                        luminance,
                        bbox: None,
                        left_eye_center: None,
                        right_eye_center: None,
                        eye_open_left,
                        eye_open_right,
                        liveness_real,
                    });
                }
                ctx.request_repaint();
                thread::sleep(Duration::from_millis(10));
            }

            running.store(false, Ordering::SeqCst);
            ctx.request_repaint();
        }));
    }

    /// Stops capture immediately and releases `/dev/video*`.
    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
        self.mode = CameraMode::Idle;
        if let Ok(mut slot) = self.latest.lock() {
            *slot = None;
        }
    }
}

impl Drop for CameraPreviewController {
    fn drop(&mut self) {
        self.stop();
    }
}

fn set_err(
    error: &Arc<Mutex<Option<String>>>,
    running: &Arc<AtomicBool>,
    ctx: &egui::Context,
    msg: String,
) {
    if let Ok(mut e) = error.lock() {
        *e = Some(msg);
    }
    running.store(false, Ordering::SeqCst);
    ctx.request_repaint();
}

/// Scans `/dev/video*` for existing V4L2 video nodes sorted by index.
pub fn list_v4l_devices() -> Vec<PathBuf> {
    let mut found: Vec<(u32, PathBuf)> = Vec::new();
    if let Ok(entries) = fs::read_dir("/dev") {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if let Some(rest) = s.strip_prefix("video")
                && let Ok(idx) = rest.parse::<u32>()
            {
                found.push((idx, entry.path()));
            }
        }
    }
    found.sort_by_key(|(idx, _)| *idx);
    if found.is_empty() {
        vec![PathBuf::from("/dev/video0")]
    } else {
        found.into_iter().map(|(_, p)| p).collect()
    }
}
