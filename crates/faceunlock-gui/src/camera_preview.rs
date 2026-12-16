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

//! On-demand V4L2 camera preview controller for `faceunlock-gui`.
//!
//! Keeps `/dev/video0` closed at idle so `faceunlockd` and other apps always have access,
//! and opens the camera strictly when the user clicks "Live Preview".

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use eframe::egui;
use faceunlock_core::BoundingBox;
use faceunlock_vision::{
    CameraConfig, FaceDetector, FaceMeshConfig, FaceMeshDetector, FrameSource, LandmarkDetector,
    V4lCamera, YuNetConfig, YuNetDetector,
};

use crate::system::resolve_models_dir;

/// Latest processed camera frame & telemetry emitted by the preview worker.
#[derive(Clone)]
pub struct PreviewSample {
    pub image: egui::ColorImage,
    pub width: u32,
    pub height: u32,
    pub luminance: f32,
    pub bbox: Option<BoundingBox>,
    pub ear_left: Option<f32>,
    pub ear_right: Option<f32>,
}

/// Manages an optional background V4L2 capture + landmark overlay thread.
pub struct CameraPreviewController {
    running: Arc<AtomicBool>,
    latest: Arc<Mutex<Option<PreviewSample>>>,
    error: Arc<Mutex<Option<String>>>,
    worker: Option<JoinHandle<()>>,
    device: PathBuf,
}

impl Default for CameraPreviewController {
    fn default() -> Self {
        Self::new(PathBuf::from("/dev/video0"))
    }
}

impl CameraPreviewController {
    pub fn new(device: PathBuf) -> Self {
        Self {
            running: Arc::new(AtomicBool::new(false)),
            latest: Arc::new(Mutex::new(None)),
            error: Arc::new(Mutex::new(None)),
            worker: None,
            device,
        }
    }

    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::Relaxed)
    }

    pub fn device_display(&self) -> String {
        self.device.display().to_string()
    }

    pub fn last_error(&self) -> Option<String> {
        self.error.lock().ok().and_then(|g| g.clone())
    }

    pub fn latest_sample(&self) -> Option<PreviewSample> {
        self.latest.lock().ok().and_then(|g| g.clone())
    }

    /// Starts on-demand V4L2 capture with live YuNet + MediaPipe EAR HUD overlays.
    pub fn start(&mut self, ctx: egui::Context) {
        if self.is_running() {
            return;
        }
        self.running.store(true, Ordering::SeqCst);
        if let Ok(mut e) = self.error.lock() {
            *e = None;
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
                        *e = Some(format!("Camera unavailable: {err}"));
                    }
                    running.store(false, Ordering::SeqCst);
                    ctx.request_repaint();
                    return;
                }
            };

            // Load YuNet + FaceMesh if models exist for live bounding box & EAR overlay.
            let models_dir = resolve_models_dir();
            let mut detector =
                YuNetDetector::from_file(models_dir.join("yunet.onnx"), YuNetConfig::default())
                    .ok();
            let mut mesh = FaceMeshDetector::from_file(
                models_dir.join("facemesh.onnx"),
                FaceMeshConfig::default(),
            )
            .ok();

            while running.load(Ordering::Relaxed) {
                match camera.capture_frame() {
                    Ok(frame) => {
                        let luminance = frame.mean_luminance();
                        let width = frame.width();
                        let height = frame.height();

                        let mut bbox = None;
                        let mut ear_left = None;
                        let mut ear_right = None;

                        if let Some(ref mut det) = detector
                            && let Ok(faces) = det.detect(&frame)
                            && let Some(face) = faces.first()
                        {
                            bbox = Some(face.bbox);
                            if let Some(ref mut fm) = mesh
                                && let Ok(landmarks) = fm.detect_landmarks(&frame, face)
                            {
                                ear_left = Some(landmarks.left_eye_aspect_ratio());
                                ear_right = Some(landmarks.right_eye_aspect_ratio());
                            }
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
                                ear_left,
                                ear_right,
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
                thread::sleep(Duration::from_millis(15));
            }

            running.store(false, Ordering::SeqCst);
            ctx.request_repaint();
        }));
    }

    /// Stops capture immediately and releases `/dev/video0`.
    pub fn stop(&mut self) {
        self.running.store(false, Ordering::SeqCst);
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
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
