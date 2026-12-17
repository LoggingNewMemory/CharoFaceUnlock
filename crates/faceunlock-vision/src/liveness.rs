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

use faceunlock_core::BoundingBox;
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::debug;

use crate::error::VisionError;
use crate::frame::Frame;
use crate::runtime::{InferenceConfig, build_session_from_file};
use crate::traits::{LivenessDetector, LivenessScore};

/// Standard crop expansion scale for MiniFASNetV2 (high-frequency texture focus).
pub const MINIFASNET_V2_SCALE: f32 = 2.7;
/// Standard crop expansion scale for MiniFASNetV1SE (broader bezel/context focus).
pub const MINIFASNET_V1SE_SCALE: f32 = 4.0;
/// Standard MiniFASNet spatial input size (`80x80`).
pub const MINIFASNET_INPUT_SIZE: u32 = 80;

/// Configuration for a single MiniFASNet anti-spoofing model.
#[derive(Debug, Clone)]
pub struct MiniFasNetConfig {
    /// Bounding-box expansion scale (`2.7` for V2, `4.0` for V1SE).
    pub scale: f32,
    /// Spatial input width (default `80`).
    pub input_width: u32,
    /// Spatial input height (default `80`).
    pub input_height: u32,
    /// ONNX Runtime session configuration.
    pub inference: InferenceConfig,
}

impl MiniFasNetConfig {
    pub fn v2() -> Self {
        Self {
            scale: MINIFASNET_V2_SCALE,
            input_width: MINIFASNET_INPUT_SIZE,
            input_height: MINIFASNET_INPUT_SIZE,
            inference: InferenceConfig::default(),
        }
    }

    pub fn v1se() -> Self {
        Self {
            scale: MINIFASNET_V1SE_SCALE,
            input_width: MINIFASNET_INPUT_SIZE,
            input_height: MINIFASNET_INPUT_SIZE,
            inference: InferenceConfig::default(),
        }
    }
}

/// A single MiniFASNet ONNX anti-spoofing model operating at a configured crop scale.
pub struct MiniFasNetModel {
    session: Session,
    input_name: String,
    output_name: String,
    scale: f32,
    input_width: u32,
    input_height: u32,
}

impl MiniFasNetModel {
    /// Loads a MiniFASNet ONNX model from disk.
    pub fn from_file(
        model_path: impl AsRef<Path>,
        config: MiniFasNetConfig,
    ) -> Result<Self, VisionError> {
        if !config.scale.is_finite() || config.scale <= 0.0 {
            return Err(VisionError::ModelIo(format!(
                "invalid MiniFASNet crop scale: {}",
                config.scale
            )));
        }
        let session = build_session_from_file(model_path, &config.inference)?;

        let input = session
            .inputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("MiniFASNet model has no inputs".into()))?;
        let output = session
            .outputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("MiniFASNet model has no outputs".into()))?;

        let input_name = input.name().to_owned();
        let output_name = output.name().to_owned();

        let mut input_height = config.input_height;
        let mut input_width = config.input_width;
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

        if input_width == 0 || input_height == 0 {
            return Err(VisionError::InvalidDimensions {
                width: input_width,
                height: input_height,
            });
        }

        Ok(Self {
            session,
            input_name,
            output_name,
            scale: config.scale,
            input_width,
            input_height,
        })
    }

    /// Returns the crop expansion scale configured for this model.
    #[inline]
    pub fn scale(&self) -> f32 {
        self.scale
    }
}

impl LivenessDetector for MiniFasNetModel {
    fn assess(&mut self, frame: &Frame, bbox: &BoundingBox) -> Result<LivenessScore, VisionError> {
        let in_w = self.input_width as usize;
        let in_h = self.input_height as usize;

        let roi = compute_scaled_crop(frame.width(), frame.height(), bbox, self.scale)?;
        let tensor_data = crop_and_resize_bgr(frame, roi, in_w, in_h);
        let input_tensor = Tensor::from_array(([1usize, 3, in_h, in_w], tensor_data))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_tensor])?;

        let (_shape, raw) = outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;
        if raw.len() != 3 {
            return Err(VisionError::ModelIo(format!(
                "expected 3 MiniFASNet output logits, got {}",
                raw.len()
            )));
        }

        let score = LivenessScore::from_logits([raw[0], raw[1], raw[2]])?;
        debug!(
            scale = self.scale,
            real = score.real_probability(),
            print = score.print_probability(),
            replay = score.replay_probability(),
            "MiniFASNet inference completed"
        );
        Ok(score)
    }
}

/// Multi-scale anti-spoofing ensemble composing MiniFASNetV2 (`2.7x`) and MiniFASNetV1SE (`4.0x`).
///
/// Averages the softmax probabilities of its member models:
/// `P_final = (P_V2(2.7x) + P_V1SE(4.0x)) / 2`.
pub struct MiniFasNetEnsemble {
    models: Vec<MiniFasNetModel>,
}

impl MiniFasNetEnsemble {
    /// Loads the default 2-model ensemble: MiniFASNetV2 (`2.7x`) and MiniFASNetV1SE (`4.0x`).
    pub fn from_files(
        v2_model_path: impl AsRef<Path>,
        v1se_model_path: impl AsRef<Path>,
        inference: InferenceConfig,
    ) -> Result<Self, VisionError> {
        let mut v2_cfg = MiniFasNetConfig::v2();
        v2_cfg.inference = inference.clone();
        let mut v1se_cfg = MiniFasNetConfig::v1se();
        v1se_cfg.inference = inference;

        let v2 = MiniFasNetModel::from_file(v2_model_path, v2_cfg)?;
        let v1se = MiniFasNetModel::from_file(v1se_model_path, v1se_cfg)?;
        Self::new(vec![v2, v1se])
    }

    /// Composes an ensemble from an explicit non-empty list of MiniFASNet models.
    pub fn new(models: Vec<MiniFasNetModel>) -> Result<Self, VisionError> {
        if models.is_empty() {
            return Err(VisionError::ModelIo(
                "MiniFasNetEnsemble requires at least one model".into(),
            ));
        }
        Ok(Self { models })
    }

    /// Returns the number of models in the ensemble.
    #[inline]
    pub fn len(&self) -> usize {
        self.models.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Runs each member model individually and returns `(scale, LivenessScore)` pairs,
    /// useful for inspecting per-scale (`2.7x` vs `4.0x`) anti-spoofing diagnostics.
    pub fn assess_each(
        &mut self,
        frame: &Frame,
        bbox: &BoundingBox,
    ) -> Result<Vec<(f32, LivenessScore)>, VisionError> {
        let mut results = Vec::with_capacity(self.models.len());
        for model in &mut self.models {
            let scale = model.scale();
            let score = model.assess(frame, bbox)?;
            results.push((scale, score));
        }
        Ok(results)
    }
}

impl LivenessDetector for MiniFasNetEnsemble {
    fn assess(&mut self, frame: &Frame, bbox: &BoundingBox) -> Result<LivenessScore, VisionError> {
        self.assess_with_context(frame, bbox, false)
    }

    fn assess_with_context(
        &mut self,
        frame: &Frame,
        bbox: &BoundingBox,
        bystanders_present: bool,
    ) -> Result<LivenessScore, VisionError> {
        let per_model = self.assess_each(frame, bbox)?;

        // When another person is visibly behind/beside the user, their face or shoulder can
        // enter the wide 4.0x MiniFASNetV1SE crop and pull its real-score down even though the
        // tight 2.7x MiniFASNetV2 crop sees the foreground user cleanly. Trust the tight crop
        // ONLY when it strongly confirms a live face (>= 0.90) and wide-crop degraded by > 0.15.
        if bystanders_present && per_model.len() >= 2 {
            let tight = per_model
                .iter()
                .min_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, s)| *s);
            let wide = per_model
                .iter()
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .map(|(_, s)| *s);
            if let (Some(t), Some(w)) = (tight, wide)
                && t.real_probability() >= 0.90
                && (t.real_probability() - w.real_probability()) > 0.15
            {
                debug!(
                    tight_real = t.real_probability(),
                    wide_real = w.real_probability(),
                    "Wide 4.0x v1se crop degraded by background bystander; trusting tight 2.7x v2 crop"
                );
                return Ok(t);
            }
        }

        let scores: Vec<LivenessScore> = per_model.into_iter().map(|(_, s)| s).collect();
        LivenessScore::average(&scores)
    }
}

/// Inclusive integer ROI `(x1, y1, x2, y2)` inside frame bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CropRoi {
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
}

/// Computes a square (`1:1`) expanded crop region centered on `bbox` with side length
/// `max(box_w, box_h) * scale`, clamped and shifted within frame bounds so resizing to
/// `80x80` preserves aspect ratio and maximizes horizontal/vertical context (screen bezel/edges).
fn compute_scaled_crop(
    img_w: u32,
    img_h: u32,
    bbox: &BoundingBox,
    scale: f32,
) -> Result<CropRoi, VisionError> {
    if img_w == 0 || img_h == 0 {
        return Err(VisionError::InvalidDimensions {
            width: img_w,
            height: img_h,
        });
    }
    let box_w = bbox.width.max(1.0);
    let box_h = bbox.height.max(1.0);
    let max_x = (img_w - 1) as f32;
    let max_y = (img_h - 1) as f32;

    let max_side = max_x.min(max_y);
    let side = (box_w.max(box_h) * scale).min(max_side);

    let center = bbox.center();
    let mut x1 = center.x - side * 0.5;
    let mut y1 = center.y - side * 0.5;
    let mut x2 = center.x + side * 0.5;
    let mut y2 = center.y + side * 0.5;

    if x1 < 0.0 {
        x2 -= x1;
        x1 = 0.0;
    }
    if y1 < 0.0 {
        y2 -= y1;
        y1 = 0.0;
    }
    if x2 > max_x {
        x1 -= x2 - max_x;
        x2 = max_x;
    }
    if y2 > max_y {
        y1 -= y2 - max_y;
        y2 = max_y;
    }

    let ix1 = x1.clamp(0.0, max_x).floor() as usize;
    let iy1 = y1.clamp(0.0, max_y).floor() as usize;
    let ix2 = (x2.clamp(0.0, max_x).ceil() as usize).max(ix1);
    let iy2 = (y2.clamp(0.0, max_y).ceil() as usize).max(iy1);

    Ok(CropRoi {
        x1: ix1,
        y1: iy1,
        x2: ix2.min(img_w as usize - 1),
        y2: iy2.min(img_h as usize - 1),
    })
}

/// Crops `roi` from `frame` and bilinearly resizes it into an NCHW `1 x 3 x out_h x out_w`
/// **BGR** `f32` tensor in `[0.0, 255.0]` (matching Silent-Face-Anti-Spoofing `ToTensor`).
fn crop_and_resize_bgr(frame: &Frame, roi: CropRoi, out_w: usize, out_h: usize) -> Vec<f32> {
    let frame_w = frame.width() as usize;
    let src = frame.as_rgb();

    let roi_w = roi.x2 - roi.x1 + 1;
    let roi_h = roi.y2 - roi.y1 + 1;

    let scale_x = roi_w as f32 / out_w as f32;
    let scale_y = roi_h as f32 / out_h as f32;

    let plane = out_w * out_h;
    let mut tensor = vec![0.0_f32; 3 * plane];

    for y in 0..out_h {
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (roi_h - 1) as f32);
        let y0 = roi.y1 + sy.floor() as usize;
        let y1 = (y0 + 1).min(roi.y2);
        let fy = sy - sy.floor();
        let wy0 = 1.0 - fy;

        for x in 0..out_w {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (roi_w - 1) as f32);
            let x0 = roi.x1 + sx.floor() as usize;
            let x1 = (x0 + 1).min(roi.x2);
            let fx = sx - sx.floor();
            let wx0 = 1.0 - fx;

            let i00 = (y0 * frame_w + x0) * 3;
            let i10 = (y0 * frame_w + x1) * 3;
            let i01 = (y1 * frame_w + x0) * 3;
            let i11 = (y1 * frame_w + x1) * 3;

            let w00 = wx0 * wy0;
            let w10 = fx * wy0;
            let w01 = wx0 * fy;
            let w11 = fx * fy;

            let r = w00 * src[i00] as f32
                + w10 * src[i10] as f32
                + w01 * src[i01] as f32
                + w11 * src[i11] as f32;
            let g = w00 * src[i00 + 1] as f32
                + w10 * src[i10 + 1] as f32
                + w01 * src[i01 + 1] as f32
                + w11 * src[i11 + 1] as f32;
            let b = w00 * src[i00 + 2] as f32
                + w10 * src[i10 + 2] as f32
                + w01 * src[i01 + 2] as f32
                + w11 * src[i11 + 2] as f32;

            let dst_idx = y * out_w + x;
            tensor[dst_idx] = b;
            tensor[plane + dst_idx] = g;
            tensor[2 * plane + dst_idx] = r;
        }
    }

    tensor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_crop_is_square_and_shifts_back_inside_bounds() {
        // Tall rectangular YuNet face box near top-left corner of a 640x480 frame
        let bbox = BoundingBox::new(10.0, 10.0, 80.0, 110.0);
        let roi = compute_scaled_crop(640, 480, &bbox, MINIFASNET_V2_SCALE).unwrap();

        assert_eq!(roi.x1, 0);
        assert_eq!(roi.y1, 0);
        assert!(roi.x2 <= 639);
        assert!(roi.y2 <= 479);
        let roi_w = roi.x2 - roi.x1;
        let roi_h = roi.y2 - roi.y1;
        assert!(
            roi_w.abs_diff(roi_h) <= 1,
            "crop should be 1:1 square, got {roi_w}x{roi_h}"
        );
        assert!(roi_w >= 295);
    }

    #[test]
    fn crop_and_resize_bgr_preserves_channel_order() {
        let mut rgb = Vec::with_capacity(40 * 40 * 3);
        for _ in 0..(40 * 40) {
            rgb.extend_from_slice(&[210, 120, 45]);
        }
        let frame = Frame::from_rgb(40, 40, rgb).unwrap();
        let roi = CropRoi {
            x1: 5,
            y1: 5,
            x2: 34,
            y2: 34,
        };
        let tensor = crop_and_resize_bgr(&frame, roi, 80, 80);
        let plane = 80 * 80;
        assert_eq!(tensor.len(), 3 * plane);
        assert!((tensor[0] - 45.0).abs() < 1e-3); // B
        assert!((tensor[plane] - 120.0).abs() < 1e-3); // G
        assert!((tensor[2 * plane] - 210.0).abs() < 1e-3); // R
    }
}
