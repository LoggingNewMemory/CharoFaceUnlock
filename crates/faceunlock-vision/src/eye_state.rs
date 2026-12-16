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

//! Batched MRL Eye-State ONNX classifier operating directly on canonical eye regions
//! of the aligned `112x112` ArcFace face canvas (zero extra geometry).
//!
//! Pipeline per frame:
//! 1. Crop left `(38.3, 51.7)` and right `(73.5, 51.5)` eye patches (`28x28` px)
//!    directly from the `112x112` aligned RGB face buffer.
//! 2. Convert each patch to BT.601 grayscale, bilinear-resize to `32x32`, apply per-crop
//!    histogram equalization (`equalizeHist`) to neutralize eyeglass lens glare and dim
//!    lighting, and scale to `[0.0, 1.0]`.
//! 3. Pack both crops into a single `[2, 1, 32, 32]` batch tensor and run ONE ONNX
//!    Runtime inference call to obtain synchronized `(P_open_left, P_open_right)`.

use std::path::Path;

use faceunlock_core::ARCFACE_REF_112;
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::debug;

use crate::align::ARCFACE_IMAGE_SIZE;
use crate::error::VisionError;
use crate::frame::Frame;
use crate::runtime::{InferenceConfig, build_session_from_file};
use crate::traits::{EyeOpenProbabilities, EyeStateClassifier};

/// Default square input resolution expected by `eye_state.onnx` (`32x32`).
pub const EYE_STATE_INPUT_SIZE: u32 = 32;

/// Default square crop side in pixels cut around each canonical ArcFace eye center on `112x112`.
///
/// Matches the `~1.5x` eye-width square crop geometry used during MRL Eye Dataset training
/// while staying comfortably inside the `112x112` canvas with zero left/right overlap.
pub const EYE_CROP_SIZE_112: f32 = 28.0;

/// Configuration for [`MrlEyeStateClassifier`].
#[derive(Debug, Clone)]
pub struct EyeStateConfig {
    /// Square crop width in pixels on the aligned `112x112` canvas (default `28.0`).
    pub crop_width: f32,
    /// Square crop height in pixels on the aligned `112x112` canvas (default `28.0`).
    pub crop_height: f32,
    /// Model input width (overridden from ONNX graph metadata when static; default `32`).
    pub input_width: u32,
    /// Model input height (overridden from ONNX graph metadata when static; default `32`).
    pub input_height: u32,
    /// When `true` (default for EyeGuard MRL `eye_state.onnx`), model outputs `P(closed)`
    /// and is inverted to `P(open) = 1.0 - P(closed)`.
    pub output_is_closed_prob: bool,
    /// ONNX Runtime session configuration.
    pub inference: InferenceConfig,
}

impl Default for EyeStateConfig {
    fn default() -> Self {
        Self {
            crop_width: EYE_CROP_SIZE_112,
            crop_height: EYE_CROP_SIZE_112,
            input_width: EYE_STATE_INPUT_SIZE,
            input_height: EYE_STATE_INPUT_SIZE,
            output_is_closed_prob: true,
            inference: InferenceConfig::default(),
        }
    }
}

/// ONNX Runtime wrapper for the MRL Eye-State CNN (`eye_state.onnx`).
///
/// Processes both eyes synchronously in a single `[2, 1, H, W]` batch call.
pub struct MrlEyeStateClassifier {
    session: Session,
    input_name: String,
    output_name: String,
    crop_width: f32,
    crop_height: f32,
    input_width: u32,
    input_height: u32,
    output_is_closed_prob: bool,
}

impl MrlEyeStateClassifier {
    /// Loads `eye_state.onnx` from disk and inspects its input/output tensor metadata.
    pub fn from_file(
        model_path: impl AsRef<Path>,
        config: EyeStateConfig,
    ) -> Result<Self, VisionError> {
        if !config.crop_width.is_finite()
            || !config.crop_height.is_finite()
            || config.crop_width < 8.0
            || config.crop_height < 8.0
        {
            return Err(VisionError::ModelIo(format!(
                "invalid eye crop size: {}x{}",
                config.crop_width, config.crop_height
            )));
        }

        let session = build_session_from_file(model_path, &config.inference)?;

        let input = session
            .inputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("eye_state model has no inputs".into()))?;
        let output = session
            .outputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("eye_state model has no outputs".into()))?;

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
            crop_width: config.crop_width,
            crop_height: config.crop_height,
            input_width,
            input_height,
            output_is_closed_prob: config.output_is_closed_prob,
        })
    }

    /// Builds the batched `[2, 1, H, W]` glare-normalized grayscale eye tensor from
    /// an aligned `112x112` ArcFace face canvas (batch 0 = left eye, batch 1 = right eye).
    fn preprocess_pair(&self, aligned_face: &Frame) -> Result<Vec<f32>, VisionError> {
        if aligned_face.width() != ARCFACE_IMAGE_SIZE || aligned_face.height() != ARCFACE_IMAGE_SIZE
        {
            return Err(VisionError::InvalidDimensions {
                width: aligned_face.width(),
                height: aligned_face.height(),
            });
        }

        let plane_len = (self.input_width as usize) * (self.input_height as usize);
        let mut batch = vec![0.0_f32; 2 * plane_len];

        let left_center = ARCFACE_REF_112[0];
        let right_center = ARCFACE_REF_112[1];

        for (eye_idx, &[cx, cy]) in [left_center, right_center].iter().enumerate() {
            let mut gray = extract_gray_crop_bilinear(
                aligned_face,
                cx,
                cy,
                self.crop_width,
                self.crop_height,
                self.input_width,
                self.input_height,
            );
            // Per-crop histogram equalization matches EyeGuard MRL training and neutralizes
            // localized eyeglass glare or uneven screen lighting independently per eye.
            equalize_hist_u8(&mut gray);

            let dst_offset = eye_idx * plane_len;
            for (i, &px) in gray.iter().enumerate() {
                batch[dst_offset + i] = px as f32 / 255.0;
            }
        }

        Ok(batch)
    }
}

impl EyeStateClassifier for MrlEyeStateClassifier {
    fn classify_aligned(
        &mut self,
        aligned_face: &Frame,
    ) -> Result<EyeOpenProbabilities, VisionError> {
        let batch = self.preprocess_pair(aligned_face)?;
        let shape = [
            2_usize,
            1_usize,
            self.input_height as usize,
            self.input_width as usize,
        ];
        let tensor = Tensor::from_array((shape, batch))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])?;

        let (_, raw) = outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;

        if raw.len() < 2 || !raw[0].is_finite() || !raw[1].is_finite() {
            return Err(VisionError::ModelIo(format!(
                "expected 2 finite eye_state probabilities, got len={}",
                raw.len()
            )));
        }

        let (p_open_l, p_open_r) = if self.output_is_closed_prob {
            (
                (1.0_f32 - raw[0]).clamp(0.0, 1.0),
                (1.0_f32 - raw[1]).clamp(0.0, 1.0),
            )
        } else {
            (raw[0].clamp(0.0, 1.0), raw[1].clamp(0.0, 1.0))
        };

        debug!(
            p_open_left = p_open_l,
            p_open_right = p_open_r,
            "Eye-state batched classification complete"
        );
        EyeOpenProbabilities::new(p_open_l, p_open_r)
    }
}

/// Samples a rectangular crop centered at `(cx, cy)` of size `(crop_w, crop_h)` from an RGB
/// [`Frame`] directly into a `dst_w x dst_h` BT.601 grayscale `u8` buffer via bilinear sampling.
pub(crate) fn extract_gray_crop_bilinear(
    frame: &Frame,
    cx: f32,
    cy: f32,
    crop_w: f32,
    crop_h: f32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let src_w = frame.width() as i32;
    let src_h = frame.height() as i32;
    let rgb = frame.as_rgb();

    let x_origin = cx - crop_w * 0.5;
    let y_origin = cy - crop_h * 0.5;
    let scale_x = crop_w / dst_w as f32;
    let scale_y = crop_h / dst_h as f32;

    let sample_luma = |x: i32, y: i32| -> f32 {
        let clamped_x = x.clamp(0, src_w - 1) as usize;
        let clamped_y = y.clamp(0, src_h - 1) as usize;
        let idx = (clamped_y * (src_w as usize) + clamped_x) * 3;
        0.299 * rgb[idx] as f32 + 0.587 * rgb[idx + 1] as f32 + 0.114 * rgb[idx + 2] as f32
    };

    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize)];
    for dy in 0..dst_h {
        let sy = y_origin + (dy as f32 + 0.5) * scale_y - 0.5;
        let y0 = sy.floor() as i32;
        let fy = sy - y0 as f32;
        let row_off = (dy as usize) * (dst_w as usize);

        for dx in 0..dst_w {
            let sx = x_origin + (dx as f32 + 0.5) * scale_x - 0.5;
            let x0 = sx.floor() as i32;
            let fx = sx - x0 as f32;

            let v00 = sample_luma(x0, y0);
            let v10 = sample_luma(x0 + 1, y0);
            let v01 = sample_luma(x0, y0 + 1);
            let v11 = sample_luma(x0 + 1, y0 + 1);

            let top = v00 + (v10 - v00) * fx;
            let bot = v01 + (v11 - v01) * fx;
            let val = top + (bot - top) * fy;
            out[row_off + dx as usize] = val.round().clamp(0.0, 255.0) as u8;
        }
    }

    out
}

/// Applies per-crop 8-bit histogram equalization matching OpenCV `cv::equalizeHist`.
///
/// Neutralizes localized monitor glare on eyeglasses and expands contrast in low light.
pub(crate) fn equalize_hist_u8(gray: &mut [u8]) {
    if gray.is_empty() {
        return;
    }

    let mut hist = [0u32; 256];
    for &px in gray.iter() {
        hist[px as usize] += 1;
    }

    let total = gray.len() as u32;
    let Some(first_nonzero) = hist.iter().position(|&c| c > 0) else {
        return;
    };
    let min_count = hist[first_nonzero];
    if min_count == total {
        return;
    }

    let scale = 255.0_f32 / (total - min_count) as f32;
    let mut lut = [0u8; 256];
    let mut cdf = 0u32;
    for i in first_nonzero..256 {
        cdf += hist[i];
        lut[i] = ((cdf - min_count) as f32 * scale).round().clamp(0.0, 255.0) as u8;
    }

    for px in gray.iter_mut() {
        *px = lut[*px as usize];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equalize_hist_expands_low_contrast_and_handles_constant_buffer() {
        let mut constant = vec![128u8; 64];
        equalize_hist_u8(&mut constant);
        assert!(constant.iter().all(|&v| v == 128));

        let mut low_contrast: Vec<u8> = (100u8..132u8).collect();
        equalize_hist_u8(&mut low_contrast);
        assert_eq!(low_contrast[0], 0);
        assert_eq!(*low_contrast.last().unwrap(), 255);
        assert!(low_contrast.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn canonical_eye_crop_targets_left_and_right_arcface_centers() {
        let mut rgb = vec![20u8; (ARCFACE_IMAGE_SIZE * ARCFACE_IMAGE_SIZE * 3) as usize];
        // Paint bright marker at left eye center and medium marker at right eye center.
        let paint = |buf: &mut [u8], cx: f32, cy: f32, val: u8| {
            let ix = cx.round() as i32;
            let iy = cy.round() as i32;
            for dy in -3..=3 {
                for dx in -3..=3 {
                    let x = (ix + dx) as usize;
                    let y = (iy + dy) as usize;
                    let idx = (y * ARCFACE_IMAGE_SIZE as usize + x) * 3;
                    buf[idx] = val;
                    buf[idx + 1] = val;
                    buf[idx + 2] = val;
                }
            }
        };
        paint(&mut rgb, ARCFACE_REF_112[0][0], ARCFACE_REF_112[0][1], 240);
        paint(&mut rgb, ARCFACE_REF_112[1][0], ARCFACE_REF_112[1][1], 140);

        let frame = Frame::from_rgb(ARCFACE_IMAGE_SIZE, ARCFACE_IMAGE_SIZE, rgb).unwrap();
        let left_crop = extract_gray_crop_bilinear(
            &frame,
            ARCFACE_REF_112[0][0],
            ARCFACE_REF_112[0][1],
            EYE_CROP_SIZE_112,
            EYE_CROP_SIZE_112,
            32,
            32,
        );
        let right_crop = extract_gray_crop_bilinear(
            &frame,
            ARCFACE_REF_112[1][0],
            ARCFACE_REF_112[1][1],
            EYE_CROP_SIZE_112,
            EYE_CROP_SIZE_112,
            32,
            32,
        );

        // Center pixel of each 32x32 crop should hit the respective painted eye marker.
        assert!(left_crop[16 * 32 + 16] > 220);
        assert!(right_crop[16 * 32 + 16] > 120 && right_crop[16 * 32 + 16] < 160);
    }

    #[test]
    fn real_eye_state_onnx_runs_single_batched_inference_when_present() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/eye_state.onnx");
        if !path.exists() {
            return;
        }
        let mut clf = MrlEyeStateClassifier::from_file(&path, EyeStateConfig::default()).unwrap();
        let aligned = Frame::from_rgb(
            ARCFACE_IMAGE_SIZE,
            ARCFACE_IMAGE_SIZE,
            vec![128u8; (ARCFACE_IMAGE_SIZE * ARCFACE_IMAGE_SIZE * 3) as usize],
        )
        .unwrap();
        let probs = clf.classify_aligned(&aligned).unwrap();
        assert!((0.0..=1.0).contains(&probs.left()));
        assert!((0.0..=1.0).contains(&probs.right()));
    }
}
