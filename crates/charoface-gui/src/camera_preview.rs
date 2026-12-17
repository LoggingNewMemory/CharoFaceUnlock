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
    CameraConfig, EnrollmentConfig, EnrollmentMode, EnrollmentSession, EnrollmentStep,
    EyeBlinkConfig, EyeStateConfig, FaceAttribConfig, FaceAttribNetGlassesDetector, FaceDetector,
    FaceMeshConfig, FaceMeshDetector, FrameSource, InferenceConfig, MiniFasNetEnsemble,
    MobileFaceNetConfig, MobileFaceNetEmbedder, MrlEyeStateClassifier, V4lCamera, YuNetConfig,
    YuNetDetector,
};

use crate::system::resolve_models_dir;

/// Active camera worker mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraMode {
    Idle,
    Preview,
    Enroll(EnrollmentMode),
}

/// Live enrollment state rendered inside the morphing enrollment camera view.
#[derive(Debug, Clone)]
pub struct EnrollmentHud {
    pub mode: EnrollmentMode,
    pub face_locked: bool,
    pub awaiting_glasses_removal: bool,
    pub glasses_clear_frames: usize,
    pub glasses_clear_required: usize,
    pub stage_label: String,
    pub guidance: String,
    pub active_pose: Option<PoseTarget>,
    pub pose_counts: [usize; 5],
    pub frames_per_pose: usize,
    pub blink_stage: bool,
    pub mean_luma: f32,
    pub completed: Option<Vec<EnrolledEmbedding>>,
}

impl EnrollmentHud {
    fn new(mode: EnrollmentMode, frames_per_pose: usize) -> Self {
        Self {
            mode,
            face_locked: false,
            awaiting_glasses_removal: false,
            glasses_clear_frames: 0,
            glasses_clear_required: 5,
            stage_label: "Set Up Face".to_string(),
            guidance: "Keep your face within the frame".to_string(),
            active_pose: None,
            pose_counts: [0; 5],
            frames_per_pose,
            blink_stage: false,
            mean_luma: 100.0,
            completed: None,
        }
    }
}

/// Latest processed camera frame & overlay landmarks emitted by the worker thread.
#[derive(Clone)]
pub struct PreviewSample {
    pub image: egui::ColorImage,
    pub width: u32,
    pub height: u32,
    pub bbox: Option<BoundingBox>,
    pub left_eye_center: Option<Point2D>,
    pub right_eye_center: Option<Point2D>,
}

/// Manages an optional background V4L2 capture / enrollment worker.
pub struct CameraPreviewController {
    running: Arc<AtomicBool>,
    preview_mode_active: Arc<AtomicBool>,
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
            preview_mode_active: Arc::new(AtomicBool::new(false)),
            mode: CameraMode::Idle,
            latest: Arc::new(Mutex::new(None)),
            enrollment_hud: Arc::new(Mutex::new(None)),
            error: Arc::new(Mutex::new(None)),
            worker: None,
            device,
        }
    }

    /// Returns handles allowing the D-Bus screen-lock watcher to immediately release `/dev/video*`
    /// from its background thread even while Wayland suspends GUI repaints behind the lock screen.
    pub fn lock_pause_handles(&self) -> (Arc<AtomicBool>, Arc<AtomicBool>) {
        (
            Arc::clone(&self.running),
            Arc::clone(&self.preview_mode_active),
        )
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

    /// Takes the completed enrollment mode & embedding vector batch once enrollment finishes.
    pub fn take_completed_enrollment(
        &mut self,
    ) -> Option<(EnrollmentMode, Vec<EnrolledEmbedding>)> {
        let mut guard = self.enrollment_hud.lock().ok()?;
        let hud = guard.as_mut()?;
        let entries = hud.completed.take()?;
        let mode = hud.mode;
        drop(guard);
        self.stop();
        Some((mode, entries))
    }

    /// Starts on-demand V4L2 preview with live YuNet + batched Eye-State CNN + MiniFASNet HUD.
    pub fn start_preview(&mut self, ctx: egui::Context) {
        self.stop();
        self.running.store(true, Ordering::SeqCst);
        self.preview_mode_active.store(true, Ordering::SeqCst);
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

            while running.load(Ordering::Relaxed) {
                match camera.capture_frame() {
                    Ok(frame) => {
                        let width = frame.width();
                        let height = frame.height();

                        let mut bbox = None;
                        let mut left_eye_center = None;
                        let mut right_eye_center = None;

                        if let Some(ref mut det) = detector
                            && let Ok(faces) = det.detect(&frame)
                            && let Some(face) = faces.first()
                        {
                            bbox = Some(face.bbox);
                            left_eye_center = Some(face.landmarks.left_eye);
                            right_eye_center = Some(face.landmarks.right_eye);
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
                                bbox,
                                left_eye_center,
                                right_eye_center,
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

    /// Starts the real in-app 5-angle + blink-gated enrollment wizard (`AutoDetect` or `Single`).
    pub fn start_enrollment(&mut self, ctx: egui::Context, mode: EnrollmentMode) {
        self.stop();
        self.running.store(true, Ordering::SeqCst);
        self.preview_mode_active.store(false, Ordering::SeqCst);
        self.mode = CameraMode::Enroll(mode);
        if let Ok(mut e) = self.error.lock() {
            *e = None;
        }
        let frames_per_pose = 3usize;
        if let Ok(mut h) = self.enrollment_hud.lock() {
            *h = Some(EnrollmentHud::new(mode, frames_per_pose));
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
                Err(_) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        "Could not load face detection files. Please reinstall the app."
                            .to_string(),
                    );
                    return;
                }
            };
            let landmarks = match FaceMeshDetector::from_file(
                models_dir.join("facemesh.onnx"),
                FaceMeshConfig::default(),
            ) {
                Ok(m) => m,
                Err(_) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        "Could not load face tracking files. Please reinstall the app.".to_string(),
                    );
                    return;
                }
            };
            let eye_state = match MrlEyeStateClassifier::from_file(
                models_dir.join("eye_state.onnx"),
                EyeStateConfig::default(),
            ) {
                Ok(c) => c,
                Err(_) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        "Could not load blink detection files. Please reinstall the app."
                            .to_string(),
                    );
                    return;
                }
            };
            let embedder = match MobileFaceNetEmbedder::from_file(
                models_dir.join("mobilefacenet.onnx"),
                MobileFaceNetConfig::default(),
            ) {
                Ok(e) => e,
                Err(_) => {
                    set_err(
                        &error,
                        &running,
                        &ctx,
                        "Could not load face recognition files. Please reinstall the app."
                            .to_string(),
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
            let glasses = {
                let primary = models_dir.join("face_attrib_net.onnx");
                let path = if primary.exists() {
                    primary
                } else {
                    PathBuf::from("models/face_attrib_net.onnx")
                };
                FaceAttribNetGlassesDetector::from_file(path, FaceAttribConfig::default()).ok()
            };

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
                mode,
                require_passive_liveness: liveness.is_some(),
                blink: EyeBlinkConfig::default(),
                ..EnrollmentConfig::default()
            };

            let mut session = EnrollmentSession::new(
                detector, liveness, landmarks, eye_state, embedder, glasses, enroll_cfg,
            );
            let mut face_viewport = SmoothFaceViewport::default();

            while running.load(Ordering::Relaxed) {
                let frame = match camera.capture_frame() {
                    Ok(f) => f,
                    Err(err) => {
                        set_err(&error, &running, &ctx, format!("Frame error: {err}"));
                        return;
                    }
                };

                let width = frame.width();
                let height = frame.height();
                let frame_luma = frame.fast_mean_luminance();

                match session.process_frame(&frame, Instant::now()) {
                    Ok(step) => {
                        if let Ok(mut guard) = hud_arc.lock()
                            && let Some(hud) = guard.as_mut()
                        {
                            hud.mean_luma = frame_luma;
                            match step {
                                EnrollmentStep::LowLight { .. } => {
                                    hud.face_locked = false;
                                    hud.stage_label = "More Light Needed".to_string();
                                    hud.guidance =
                                        "Lighting is too dim — brighten your room or screen."
                                            .to_string();
                                }
                                EnrollmentStep::NoFace => {
                                    if !hud.awaiting_glasses_removal {
                                        hud.face_locked = false;
                                    }
                                    hud.guidance = if hud.awaiting_glasses_removal {
                                        "Take off your glasses and look back at the camera."
                                            .to_string()
                                    } else {
                                        "Keep your face within the frame".to_string()
                                    };
                                }
                                EnrollmentStep::MultipleFaces { .. } => {
                                    hud.face_locked = false;
                                    hud.guidance =
                                        "Multiple faces detected — keep only your face in view."
                                            .to_string();
                                }
                                EnrollmentStep::AnchorMismatch { .. } => {
                                    hud.stage_label = "Stay In Frame".to_string();
                                    hud.guidance =
                                        "Different face detected — keep only your face in view."
                                            .to_string();
                                }
                                EnrollmentStep::FaceTooSmall { .. } => {
                                    hud.face_locked = false;
                                    hud.guidance =
                                        "Move a little closer to the camera.".to_string();
                                }
                                EnrollmentStep::FaceNotCentered { .. } => {
                                    hud.face_locked = false;
                                    hud.guidance = "Keep your face within the frame".to_string();
                                }
                                EnrollmentStep::SpoofRejected { .. } => {
                                    hud.face_locked = true;
                                    hud.stage_label = "Hold Still".to_string();
                                    hud.guidance =
                                        "Hold still in even lighting and avoid strong reflections."
                                            .to_string();
                                }
                                EnrollmentStep::MaskDetected { .. } => {
                                    hud.face_locked = false;
                                    hud.stage_label = "Remove Face Mask".to_string();
                                    hud.guidance =
                                        "Please remove your face mask to continue.".to_string();
                                }
                                EnrollmentStep::SunglassesDetected { .. } => {
                                    hud.face_locked = false;
                                    hud.stage_label = "Remove Sunglasses".to_string();
                                    hud.guidance =
                                        "Please remove sunglasses (clear glasses are fine)."
                                            .to_string();
                                }
                                EnrollmentStep::FramingProgress { .. } => {
                                    hud.face_locked = true;
                                    hud.stage_label = "Position Your Face".to_string();
                                    hud.guidance = "Hold steady...".to_string();
                                }
                                EnrollmentStep::BlinkProgress { .. } => {
                                    hud.face_locked = true;
                                    hud.blink_stage = true;
                                    hud.stage_label = "Blink Once".to_string();
                                    hud.guidance = "Blink naturally once to continue.".to_string();
                                }
                                EnrollmentStep::BlinkVerified { .. } => {
                                    hud.face_locked = true;
                                    hud.blink_stage = false;
                                    hud.stage_label = "Scan Your Face".to_string();
                                    hud.guidance =
                                        "Great! Follow the head direction prompts...".to_string();
                                }
                                EnrollmentStep::PoseGuide {
                                    appearance,
                                    two_step,
                                    target,
                                    captured,
                                    pose_index,
                                    ..
                                } => {
                                    hud.face_locked = true;
                                    hud.awaiting_glasses_removal = false;
                                    hud.blink_stage = false;
                                    hud.stage_label = pose_stage_label(appearance, two_step);
                                    hud.guidance = target.prompt().to_string();
                                    hud.active_pose = Some(target);
                                    if pose_index < 5 {
                                        hud.pose_counts[pose_index] = captured;
                                    }
                                }
                                EnrollmentStep::PoseSampleCaptured {
                                    appearance,
                                    two_step,
                                    target,
                                    captured,
                                    pose_index,
                                    ..
                                } => {
                                    hud.face_locked = true;
                                    hud.awaiting_glasses_removal = false;
                                    hud.blink_stage = false;
                                    hud.stage_label = pose_stage_label(appearance, two_step);
                                    hud.guidance = target.prompt().to_string();
                                    hud.active_pose = Some(target);
                                    if pose_index < 5 {
                                        hud.pose_counts[pose_index] = captured;
                                    }
                                }
                                EnrollmentStep::AwaitGlassesRemoval {
                                    clear_frames,
                                    required,
                                    ..
                                } => {
                                    hud.face_locked = true;
                                    hud.awaiting_glasses_removal = true;
                                    hud.blink_stage = true;
                                    hud.active_pose = None;
                                    hud.glasses_clear_frames = clear_frames;
                                    hud.glasses_clear_required = required;
                                    hud.stage_label = "Take Off Your Glasses".to_string();
                                    hud.guidance = if clear_frames > 0 {
                                        "Glasses removed — hold steady to continue...".to_string()
                                    } else {
                                        "Remove your glasses and look straight ahead to continue automatically."
                                            .to_string()
                                    };
                                }
                                EnrollmentStep::DifferentPersonDuringTransition { .. } => {
                                    hud.face_locked = true;
                                    hud.awaiting_glasses_removal = true;
                                    hud.blink_stage = true;
                                    hud.glasses_clear_frames = 0;
                                    hud.stage_label = "Stay In Frame".to_string();
                                    hud.guidance =
                                        "Please make sure only you are looking at the camera."
                                            .to_string();
                                }
                                EnrollmentStep::GlassesRemovalVerified => {
                                    hud.face_locked = true;
                                    hud.awaiting_glasses_removal = false;
                                    hud.blink_stage = false;
                                    hud.pose_counts = [0; 5];
                                    hud.active_pose = Some(PoseTarget::Center);
                                    hud.stage_label = "Scan Without Glasses".to_string();
                                    hud.guidance = "Continuing scan without glasses...".to_string();
                                }
                                EnrollmentStep::Completed { entries } => {
                                    hud.face_locked = true;
                                    hud.awaiting_glasses_removal = false;
                                    hud.blink_stage = false;
                                    hud.stage_label = "Setup Complete".to_string();
                                    hud.guidance = "Saving your face data...".to_string();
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

                let (crop_cx, crop_cy, crop_side) =
                    face_viewport.update(width, height, session.last_face_bbox());

                let color_img = mirrored_rect_aperture(
                    frame.as_rgb(),
                    width,
                    height,
                    crop_cx,
                    crop_cy,
                    crop_side,
                    360,
                    270,
                );

                if let Ok(mut slot) = latest.lock() {
                    *slot = Some(PreviewSample {
                        image: color_img,
                        width,
                        height,
                        bbox: None,
                        left_eye_center: None,
                        right_eye_center: None,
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
        self.preview_mode_active.store(false, Ordering::SeqCst);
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

fn pose_stage_label(appearance: Appearance, two_step: bool) -> String {
    if two_step {
        match appearance {
            Appearance::WithGlasses => "Scan With Glasses".to_string(),
            Appearance::Standard => "Scan Without Glasses".to_string(),
        }
    } else {
        "Scan Your Face".to_string()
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

/// Smoothly animated square face-tracking viewport (Xiaomi Face Unlock style).
///
/// Eases smoothly toward the detected face bounding box (`~1.72x` face size so the face fills
/// the circular aperture naturally without jitter) and zooms back out when no face is visible.
#[derive(Debug, Default)]
struct SmoothFaceViewport {
    state: Option<(f32, f32, f32)>, // (center_x, center_y, side)
}

impl SmoothFaceViewport {
    fn update(
        &mut self,
        src_w: u32,
        src_h: u32,
        face_bbox: Option<BoundingBox>,
    ) -> (f32, f32, f32) {
        let fw = src_w.max(1) as f32;
        let fh = src_h.max(1) as f32;
        let full_side = fw.min(fh);

        let (target_cx, target_cy, target_side) = match face_bbox {
            Some(bbox) => {
                // Keep comfortable headroom & chin margin (~58% face fill inside the circle)
                // while preventing excessive digital zoom on tiny distant faces.
                let min_side = (full_side * 0.42).max(120.0).min(full_side);
                let side = (bbox.width.max(bbox.height) * 1.72).clamp(min_side, full_side);
                let half = side * 0.5;
                let center = bbox.center();
                let cx = center.x.clamp(half, (fw - half).max(half));
                // Slight upward offset so forehead/hair sit naturally centered in the circle.
                let cy = (center.y - bbox.height * 0.04).clamp(half, (fh - half).max(half));
                (cx, cy, side)
            }
            None => (fw * 0.5, fh * 0.5, full_side),
        };

        let next = match self.state {
            Some((cx, cy, side)) => {
                // Faster ease-in onto a detected face, gentle ease-out when stepping away.
                let alpha = if face_bbox.is_some() { 0.18 } else { 0.10 };
                let s = side + (target_side - side) * alpha;
                let half = s * 0.5;
                let x = (cx + (target_cx - cx) * alpha).clamp(half, (fw - half).max(half));
                let y = (cy + (target_cy - cy) * alpha).clamp(half, (fh - half).max(half));
                (x, y, s)
            }
            None => (fw * 0.5, fh * 0.5, full_side),
        };

        self.state = Some(next);
        next
    }
}

/// Builds a horizontally mirrored, bilinearly sampled 4:3 rectangular RGB portrait
/// (`out_w x out_h`) cropped around `(crop_cx, crop_cy)` with vertical span `crop_side`,
/// preserving true aspect ratio so the UI can smoothly morph from a rounded rectangle
/// into a circle without stretching.
#[allow(clippy::too_many_arguments)]
fn mirrored_rect_aperture(
    rgb: &[u8],
    src_w: u32,
    src_h: u32,
    crop_cx: f32,
    crop_cy: f32,
    crop_side: f32,
    out_w: usize,
    out_h: usize,
) -> egui::ColorImage {
    let fw = src_w as usize;
    let fh = src_h as usize;
    let max_x = (src_w.saturating_sub(1)) as f32;
    let max_y = (src_h.saturating_sub(1)) as f32;
    let aspect = out_w as f32 / out_h.max(1) as f32;

    // Keep exact `out_w / out_h` aspect inside source bounds so pixels are never stretched.
    let mut crop_h = crop_side.clamp(1.0, src_h.max(1) as f32);
    let mut crop_w = crop_h * aspect;
    if crop_w > src_w.max(1) as f32 {
        crop_w = src_w.max(1) as f32;
        crop_h = crop_w / aspect;
    }

    let half_w = crop_w * 0.5;
    let half_h = crop_h * 0.5;
    let cx = crop_cx.clamp(half_w, (src_w as f32 - half_w).max(half_w));
    let cy = crop_cy.clamp(half_h, (src_h as f32 - half_h).max(half_h));

    let x0 = cx - half_w;
    let y0 = cy - half_h;
    let scale_x = crop_w / out_w as f32;
    let scale_y = crop_h / out_h as f32;

    let mut out = vec![0u8; out_w * out_h * 3];
    for dy in 0..out_h {
        let src_y = (y0 + (dy as f32 + 0.5) * scale_y - 0.5).clamp(0.0, max_y);
        let sy0 = src_y.floor() as usize;
        let sy1 = (sy0 + 1).min(fh - 1);
        let wy = src_y - sy0 as f32;

        for dx in 0..out_w {
            // Mirror horizontally so left/right head turns feel like a natural mirror.
            let mirrored_x = (out_w - 1 - dx) as f32 + 0.5;
            let src_x = (x0 + mirrored_x * scale_x - 0.5).clamp(0.0, max_x);
            let sx0 = src_x.floor() as usize;
            let sx1 = (sx0 + 1).min(fw - 1);
            let wx = src_x - sx0 as f32;

            let i00 = (sy0 * fw + sx0) * 3;
            let i10 = (sy0 * fw + sx1) * 3;
            let i01 = (sy1 * fw + sx0) * 3;
            let i11 = (sy1 * fw + sx1) * 3;

            let dst_idx = (dy * out_w + dx) * 3;
            for c in 0..3 {
                let top = rgb[i00 + c] as f32 * (1.0 - wx) + rgb[i10 + c] as f32 * wx;
                let bot = rgb[i01 + c] as f32 * (1.0 - wx) + rgb[i11 + c] as f32 * wx;
                out[dst_idx + c] = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    egui::ColorImage::from_rgb([out_w, out_h], &out)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_face_viewport_zooms_in_on_face_and_eases_back_out() {
        let mut vp = SmoothFaceViewport::default();
        // Initial frame starts at full centered square (320, 240, 480)
        let (cx0, cy0, s0) = vp.update(640, 480, None);
        assert_eq!((cx0, cy0, s0), (320.0, 240.0, 480.0));

        // Detect an off-center face -> viewport should smoothly zoom in and track it
        let face = BoundingBox::new(360.0, 140.0, 120.0, 160.0);
        let mut last = (cx0, cy0, s0);
        for _ in 0..30 {
            last = vp.update(640, 480, Some(face));
        }
        // Converges near face center (420, ~214) and ~1.72 * 160 = 275px side
        assert!(last.2 < 300.0 && last.2 > 250.0, "zoomed side={}", last.2);
        assert!((last.0 - 420.0).abs() < 8.0, "tracked cx={}", last.0);

        // When face leaves frame, smoothly eases back toward full 480px view
        let mut wide = last;
        for _ in 0..40 {
            wide = vp.update(640, 480, None);
        }
        assert!(wide.2 > 450.0, "eased-out side={}", wide.2);
    }
}
