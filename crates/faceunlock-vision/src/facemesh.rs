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

use std::path::Path;

use faceunlock_core::{Affine2x3, FACEMESH_LANDMARK_COUNT, FaceDetection, FaceMesh468, Point2D};
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::debug;

use crate::align::warp_affine_bilinear;
use crate::error::VisionError;
use crate::frame::Frame;
use crate::runtime::{InferenceConfig, build_session_from_file};
use crate::traits::LandmarkDetector;

/// Standard MediaPipe Face Mesh input size (`192x192`).
pub const FACEMESH_INPUT_SIZE: u32 = 192;
/// Standard MediaPipe ROI expansion margin on each side (`0.25` -> `1.5x` long side).
pub const FACEMESH_DEFAULT_MARGIN: f32 = 0.25;

/// Configuration for the MediaPipe Face Mesh (468-point 3D) ONNX landmark detector.
#[derive(Debug, Clone)]
pub struct FaceMeshConfig {
    /// Spatial input size (default `192`; auto-adopted from ONNX graph if static, e.g. `256` for 478-pt).
    pub input_size: u32,
    /// Fraction of the face box long side added as margin on each side (default `0.25` -> `1.5x` scale).
    pub margin: f32,
    /// ONNX Runtime session configuration.
    pub inference: InferenceConfig,
}

impl Default for FaceMeshConfig {
    fn default() -> Self {
        Self {
            input_size: FACEMESH_INPUT_SIZE,
            margin: FACEMESH_DEFAULT_MARGIN,
            inference: InferenceConfig::default(),
        }
    }
}

/// ONNX Runtime wrapper for MediaPipe Face Mesh (`face_mesh_Nx3x192x192.onnx`).
///
/// Trained on closed eyes, winking, and eye-blink blendshapes, providing strong EAR contrast
/// for active blink verification as well as 3D facial geometry for head pose estimation.
pub struct FaceMeshDetector {
    session: Session,
    input_name: String,
    landmarks_output_name: String,
    input_size: u32,
    margin: f32,
}

impl FaceMeshDetector {
    /// Loads a MediaPipe Face Mesh ONNX model (`1x3x192x192` or `1x3x256x256`) from disk.
    pub fn from_file(
        model_path: impl AsRef<Path>,
        config: FaceMeshConfig,
    ) -> Result<Self, VisionError> {
        if !config.margin.is_finite() || config.margin < 0.0 {
            return Err(VisionError::ModelIo(format!(
                "invalid FaceMesh ROI margin: {}",
                config.margin
            )));
        }

        let session = build_session_from_file(model_path, &config.inference)?;

        let input = session
            .inputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("FaceMesh model has no inputs".into()))?;
        let input_name = input.name().to_owned();

        let mut input_size = config.input_size;
        if let ValueType::Tensor { shape, .. } = input.dtype()
            && shape.len() == 4
            && shape[2] > 0
        {
            input_size = shape[2] as u32;
        }
        if input_size == 0 {
            return Err(VisionError::InvalidDimensions {
                width: input_size,
                height: input_size,
            });
        }

        // First output holds `(N, 468, 3)` (or `(N, 478, 3)` for Face Landmarker).
        let landmarks_output = session
            .outputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("FaceMesh model has no outputs".into()))?;
        let landmarks_output_name = landmarks_output.name().to_owned();

        Ok(Self {
            session,
            input_name,
            landmarks_output_name,
            input_size,
            margin: config.margin,
        })
    }

    #[inline]
    pub fn input_size(&self) -> u32 {
        self.input_size
    }
}

impl LandmarkDetector for FaceMeshDetector {
    fn detect_landmarks(
        &mut self,
        frame: &Frame,
        detection: &FaceDetection,
    ) -> Result<FaceMesh468, VisionError> {
        let out_size = self.input_size;
        let (roi_affine, side) = build_roi_affine(detection, self.margin, out_size);
        let inv_affine = roi_affine.invert()?;

        // Single-pass bilinear warp directly to 192x192 RGB, roll-aligned by eye line.
        let crop = warp_affine_bilinear(frame, &roi_affine, out_size, out_size)?;
        let tensor_data = rgb_to_nchw_unit(&crop);
        let size_usize = out_size as usize;
        let input_tensor = Tensor::from_array(([1usize, 3, size_usize, size_usize], tensor_data))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_tensor])?;

        let (_shape, raw) =
            outputs[self.landmarks_output_name.as_str()].try_extract_tensor::<f32>()?;

        let min_coords = FACEMESH_LANDMARK_COUNT * 3;
        if raw.len() < min_coords || !raw.len().is_multiple_of(3) {
            return Err(VisionError::ModelIo(format!(
                "expected at least {min_coords} FaceMesh coordinates, got {}",
                raw.len()
            )));
        }

        let z_scale = side / out_size as f32;
        let mut image_xyz = Vec::with_capacity(min_coords);
        for i in 0..FACEMESH_LANDMARK_COUNT {
            let pt = inv_affine.apply(Point2D::new(raw[3 * i], raw[3 * i + 1]));
            let z = raw[3 * i + 2] * z_scale;
            image_xyz.push(pt.x);
            image_xyz.push(pt.y);
            image_xyz.push(z);
        }

        let mesh = FaceMesh468::from_flat_xyz(&image_xyz)?;
        debug!(
            ear = mesh.average_ear(),
            left_ear = mesh.left_eye_aspect_ratio(),
            right_ear = mesh.right_eye_aspect_ratio(),
            "MediaPipe FaceMesh landmarks extracted"
        );
        Ok(mesh)
    }
}

/// Builds MediaPipe's roll-normalized square ROI affine transform matching
/// `cv2.getRotationMatrix2D((cx, cy), angle_deg, out / side)` recentered at `(out/2, out/2)`.
fn build_roi_affine(detection: &FaceDetection, margin: f32, out_size: u32) -> (Affine2x3, f32) {
    let bbox = &detection.bbox;
    let center = bbox.center();
    let side = ((1.0 + 2.0 * margin) * bbox.width.max(bbox.height)).max(1.0);

    let dx = detection.landmarks.right_eye.x - detection.landmarks.left_eye.x;
    let dy = detection.landmarks.right_eye.y - detection.landmarks.left_eye.y;
    let angle = if dx.abs() + dy.abs() > 1e-3 {
        dy.atan2(dx)
    } else {
        0.0
    };

    let scale = out_size as f32 / side;
    let alpha = scale * angle.cos();
    let beta = scale * angle.sin();
    let half_out = out_size as f32 * 0.5;

    let tx = half_out - alpha * center.x - beta * center.y;
    let ty = half_out + beta * center.x - alpha * center.y;

    (
        Affine2x3::new([[alpha, beta, tx], [-beta, alpha, ty]]),
        side,
    )
}

/// Converts an RGB [`Frame`] into an NCHW `1 x 3 x H x W` `f32` tensor in `[0.0, 1.0]`.
fn rgb_to_nchw_unit(frame: &Frame) -> Vec<f32> {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let plane = w * h;
    let inv_255 = 1.0 / 255.0;

    let mut tensor = vec![0.0_f32; 3 * plane];
    let (pixels, _) = frame.as_rgb().as_chunks::<3>();
    for (idx, rgb) in pixels.iter().enumerate() {
        tensor[idx] = rgb[0] as f32 * inv_255;
        tensor[plane + idx] = rgb[1] as f32 * inv_255;
        tensor[2 * plane + idx] = rgb[2] as f32 * inv_255;
    }
    tensor
}

#[cfg(test)]
mod tests {
    use super::*;
    use faceunlock_core::{BoundingBox, FaceLandmarks5};

    #[test]
    fn roi_affine_centers_face_and_levels_eyes() {
        let lm = FaceLandmarks5::from_array([
            [100.0, 100.0],
            [180.0, 120.0], // tilted eyes
            [140.0, 145.0],
            [115.0, 175.0],
            [165.0, 185.0],
        ]);
        let det = FaceDetection {
            bbox: BoundingBox::new(80.0, 70.0, 120.0, 140.0),
            landmarks: lm,
            score: 0.95,
        };
        let (affine, _side) = build_roi_affine(&det, 0.25, 192);

        let warped_center = affine.apply(det.bbox.center());
        assert!((warped_center.x - 96.0).abs() < 1e-3);
        assert!((warped_center.y - 96.0).abs() < 1e-3);

        let w_left = affine.apply(lm.left_eye);
        let w_right = affine.apply(lm.right_eye);
        assert!(
            (w_left.y - w_right.y).abs() < 1e-3,
            "eyes should be horizontally aligned after ROI warp: left={w_left:?}, right={w_right:?}"
        );
        assert!(w_right.x > w_left.x);
    }
}
