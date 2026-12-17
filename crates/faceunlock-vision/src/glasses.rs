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

//! Qualcomm `FaceAttribNet` ONNX Runtime wrapper for real-time eyeglasses and
//! sunglasses presence detection during face enrollment.
//!
//! Model specification (`face_attrib_net.onnx`, BSD-3-Clause):
//! - Input: `[1, 3, 128, 128]` RGB float32 in `[0.0, 1.0]` (`resize_pad` letterboxed
//!   face crop; mean/std normalization `(x - 0.5) / 0.50196078` is baked inside the graph).
//! - Output: `[1, 5]` independent binary head probabilities in `[0.0, 1.0]`:
//!   `[left_eye_open, right_eye_open, eyeglasses, mask, sunglasses]`.

use std::path::Path;

use faceunlock_core::BoundingBox;
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::debug;

use crate::error::VisionError;
use crate::frame::Frame;
use crate::runtime::{InferenceConfig, build_session_from_file};
use crate::traits::{GlassesAssessment, GlassesDetector};

/// Default square input resolution expected by Qualcomm `FaceAttribNet` (`128x128`).
pub const FACE_ATTRIB_INPUT_SIZE: u32 = 128;

/// Default probability threshold above which a subject is classified as wearing glasses.
pub const DEFAULT_GLASSES_DETECT_THRESHOLD: f32 = 0.50;

/// Default probability threshold at/below which glasses are confirmed removed (deep hysteresis).
pub const DEFAULT_GLASSES_REMOVED_THRESHOLD: f32 = 0.25;

/// Default probability threshold at/above which a face mask blocks enrollment with a guardrail prompt.
pub const DEFAULT_MASK_REJECT_THRESHOLD: f32 = 0.50;

/// Default probability threshold at/above which sunglasses block enrollment with a guardrail prompt.
pub const DEFAULT_SUNGLASSES_REJECT_THRESHOLD: f32 = 0.50;

/// Configuration for [`FaceAttribNetGlassesDetector`].
#[derive(Debug, Clone)]
pub struct FaceAttribConfig {
    /// Model input width (overridden from ONNX graph metadata when static; default `128`).
    pub input_width: u32,
    /// Model input height (overridden from ONNX graph metadata when static; default `128`).
    pub input_height: u32,
    /// Fractional margin to expand the detected face bounding box on each side (default `0.0`).
    pub crop_margin: f32,
    /// ONNX Runtime session configuration.
    pub inference: InferenceConfig,
}

impl Default for FaceAttribConfig {
    fn default() -> Self {
        Self {
            input_width: FACE_ATTRIB_INPUT_SIZE,
            input_height: FACE_ATTRIB_INPUT_SIZE,
            crop_margin: 0.0,
            inference: InferenceConfig::default(),
        }
    }
}

/// ONNX Runtime wrapper for Qualcomm `FaceAttribNet` (`face_attrib_net.onnx`).
///
/// Only loaded transiently during enrollment (never loaded by the background `charoface`
/// authentication daemon), so daemon idle RAM remains unchanged.
pub struct FaceAttribNetGlassesDetector {
    session: Session,
    input_name: String,
    output_name: String,
    input_width: u32,
    input_height: u32,
    crop_margin: f32,
}

impl FaceAttribNetGlassesDetector {
    /// Loads `face_attrib_net.onnx` from disk and inspects its input/output tensor metadata.
    pub fn from_file(
        model_path: impl AsRef<Path>,
        config: FaceAttribConfig,
    ) -> Result<Self, VisionError> {
        let session = build_session_from_file(model_path, &config.inference)?;

        let input = session
            .inputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("face_attrib_net model has no inputs".into()))?;
        let output = session
            .outputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("face_attrib_net model has no outputs".into()))?;

        let input_name = input.name().to_owned();
        let output_name = output.name().to_owned();

        let mut input_height = config.input_height.max(1);
        let mut input_width = config.input_width.max(1);
        if let ValueType::Tensor { shape, .. } = input.dtype()
            && shape.len() == 4
        {
            if shape[2] > 0 {
                input_height = shape[2] as u32;
            }
            if shape[3] > 0 {
                input_width = shape[3] as u32;
            }
        }

        debug!(
            input = %input_name,
            output = %output_name,
            width = input_width,
            height = input_height,
            "Loaded FaceAttribNet glasses classifier"
        );

        Ok(Self {
            session,
            input_name,
            output_name,
            input_width,
            input_height,
            crop_margin: config.crop_margin.max(0.0),
        })
    }
}

impl GlassesDetector for FaceAttribNetGlassesDetector {
    fn assess(
        &mut self,
        frame: &Frame,
        bbox: &BoundingBox,
    ) -> Result<GlassesAssessment, VisionError> {
        let nchw = preprocess_face_attrib_rgb(
            frame,
            bbox,
            self.crop_margin,
            self.input_width as usize,
            self.input_height as usize,
        )?;
        let shape = [
            1usize,
            3,
            self.input_height as usize,
            self.input_width as usize,
        ];
        let input_tensor = Tensor::from_array((shape, nchw))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_tensor])?;

        let (_out_shape, values) =
            outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;
        if values.len() < 5 {
            return Err(VisionError::ModelIo(format!(
                "face_attrib_net expected 5 attribute probabilities, got {}",
                values.len()
            )));
        }

        // Output order: [left_eye_open, right_eye_open, eyeglasses, mask, sunglasses].
        let eyeglasses = sanitize_prob(values[2]);
        let mask = sanitize_prob(values[3]);
        let sunglasses = sanitize_prob(values[4]);
        GlassesAssessment::from_attributes(eyeglasses, mask, sunglasses)
    }
}

#[inline]
fn sanitize_prob(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Crops `bbox` from `frame` (clamped to bounds), letterbox-resizes preserving aspect ratio
/// onto a zero-padded `dst_w x dst_h` RGB canvas, and returns `[1, 3, dst_h, dst_w]` NCHW float32
/// scaled to `[0.0, 1.0]` matching Qualcomm `FaceAttribNet`'s `resize_pad` + `to_blob`.
pub fn preprocess_face_attrib_rgb(
    frame: &Frame,
    bbox: &BoundingBox,
    margin: f32,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<f32>, VisionError> {
    if dst_w == 0 || dst_h == 0 {
        return Err(VisionError::InvalidDimensions {
            width: dst_w as u32,
            height: dst_h as u32,
        });
    }

    let fw = frame.width() as usize;
    let fh = frame.height() as usize;

    let mut x1 = bbox.x;
    let mut y1 = bbox.y;
    let mut x2 = bbox.x2();
    let mut y2 = bbox.y2();
    if margin > 0.0 {
        let dw = (x2 - x1) * margin;
        let dh = (y2 - y1) * margin;
        x1 -= dw;
        y1 -= dh;
        x2 += dw;
        y2 += dh;
    }

    let cx1 = (x1.round() as isize).clamp(0, fw as isize) as usize;
    let cy1 = (y1.round() as isize).clamp(0, fh as isize) as usize;
    let cx2 = (x2.round() as isize).clamp(0, fw as isize) as usize;
    let cy2 = (y2.round() as isize).clamp(0, fh as isize) as usize;

    if cx2 <= cx1 || cy2 <= cy1 {
        return Err(VisionError::ModelIo(format!(
            "face bbox {bbox:?} does not overlap {fw}x{fh} frame"
        )));
    }

    let crop_w = cx2 - cx1;
    let crop_h = cy2 - cy1;

    let scale_h = dst_h as f32 / crop_h as f32;
    let scale_w = dst_w as f32 / crop_w as f32;
    let scale = scale_h.min(scale_w);

    let (new_w, new_h) = if scale_h < scale_w {
        (
            ((crop_w as f32 * scale).floor() as usize).clamp(1, dst_w),
            dst_h,
        )
    } else {
        (
            dst_w,
            ((crop_h as f32 * scale).floor() as usize).clamp(1, dst_h),
        )
    };

    let pad_left = (dst_w - new_w) / 2;
    let pad_top = (dst_h - new_h) / 2;

    let rgb = frame.as_rgb();
    let plane = dst_w * dst_h;
    let mut nchw = vec![0.0_f32; 3 * plane];

    for dy in 0..new_h {
        let src_y = ((dy as f32 + 0.5) * crop_h as f32 / new_h as f32 - 0.5)
            .clamp(0.0, (crop_h - 1) as f32);
        let y0 = src_y.floor() as usize;
        let y1_idx = (y0 + 1).min(crop_h - 1);
        let wy = src_y - y0 as f32;

        let fy0 = cy1 + y0;
        let fy1 = cy1 + y1_idx;
        let out_row = (pad_top + dy) * dst_w;

        for dx in 0..new_w {
            let src_x = ((dx as f32 + 0.5) * crop_w as f32 / new_w as f32 - 0.5)
                .clamp(0.0, (crop_w - 1) as f32);
            let x0 = src_x.floor() as usize;
            let x1_idx = (x0 + 1).min(crop_w - 1);
            let wx = src_x - x0 as f32;

            let fx0 = cx1 + x0;
            let fx1 = cx1 + x1_idx;

            let i00 = (fy0 * fw + fx0) * 3;
            let i10 = (fy0 * fw + fx1) * 3;
            let i01 = (fy1 * fw + fx0) * 3;
            let i11 = (fy1 * fw + fx1) * 3;

            let out_idx = out_row + pad_left + dx;
            for c in 0..3 {
                let top = rgb[i00 + c] as f32 * (1.0 - wx) + rgb[i10 + c] as f32 * wx;
                let bot = rgb[i01 + c] as f32 * (1.0 - wx) + rgb[i11 + c] as f32 * wx;
                let val = top * (1.0 - wy) + bot * wy;
                nchw[c * plane + out_idx] = (val / 255.0).clamp(0.0, 1.0);
            }
        }
    }

    Ok(nchw)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_letterboxes_rectangular_crop_into_128x128_rgb_0_to_1() {
        let mut rgb = vec![0u8; 200 * 200 * 3];
        // Fill crop region [50..100, 20..120] (50x100 portrait) with distinct RGB (255, 128, 0)
        for y in 20..120 {
            for x in 50..100 {
                let idx = (y * 200 + x) * 3;
                rgb[idx] = 255;
                rgb[idx + 1] = 128;
                rgb[idx + 2] = 0;
            }
        }
        let frame = Frame::from_rgb(200, 200, rgb).unwrap();
        let bbox = BoundingBox::new(50.0, 20.0, 50.0, 100.0);
        let nchw = preprocess_face_attrib_rgb(&frame, &bbox, 0.0, 128, 128).unwrap();
        assert_eq!(nchw.len(), 3 * 128 * 128);

        let plane = 128 * 128;
        // Center pixel (64, 64) lies inside the portrait face crop (x in [32..96])
        let center = 64 * 128 + 64;
        assert!((nchw[center] - 1.0).abs() < 1e-4);
        assert!((nchw[plane + center] - (128.0 / 255.0)).abs() < 1e-3);
        assert!(nchw[2 * plane + center].abs() < 1e-4);

        // Left letterbox padding pixel (4, 64) must be zero-padded
        let pad_px = 64 * 128 + 4;
        assert_eq!(nchw[pad_px], 0.0);
        assert_eq!(nchw[plane + pad_px], 0.0);
        assert_eq!(nchw[2 * plane + pad_px], 0.0);
    }

    #[test]
    fn real_face_attrib_net_onnx_runs_inference_when_present() {
        let model_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/face_attrib_net.onnx");
        if !model_path.exists() {
            return;
        }
        let mut det =
            FaceAttribNetGlassesDetector::from_file(&model_path, FaceAttribConfig::default())
                .expect("face_attrib_net.onnx should load cleanly");
        let frame = Frame::from_rgb(640, 480, vec![140u8; 640 * 480 * 3]).unwrap();
        let bbox = BoundingBox::new(220.0, 120.0, 200.0, 240.0);
        let assessment = det.assess(&frame, &bbox).expect("inference should succeed");
        assert!((0.0..=1.0).contains(&assessment.probability()));
        assert!((0.0..=1.0).contains(&assessment.eyeglasses_probability()));
        assert!((0.0..=1.0).contains(&assessment.mask_probability()));
        assert!((0.0..=1.0).contains(&assessment.sunglasses_probability()));
    }
}
