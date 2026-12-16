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

use faceunlock_core::{BoundingBox, FaceDetection, FaceLandmarks5};
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::{debug, info};

use crate::error::VisionError;
use crate::frame::Frame;
use crate::runtime::{InferenceConfig, build_session_from_file};
use crate::traits::FaceDetector;

const STRIDES: [usize; 3] = [8, 16, 32];

/// Configuration for the YuNet (`face_detection_yunet_2023mar.onnx`) face detector.
#[derive(Debug, Clone)]
pub struct YuNetConfig {
    /// Network input width (must be a positive multiple of 32; default `320`).
    pub input_width: u32,
    /// Network input height (must be a positive multiple of 32; default `320`).
    pub input_height: u32,
    /// Minimum face confidence score in `[0.0, 1.0]` (default `0.6`).
    pub score_threshold: f32,
    /// IoU threshold for Non-Maximum Suppression (default `0.3`).
    pub nms_threshold: f32,
    /// Maximum number of candidate boxes kept prior to NMS.
    pub top_k: usize,
    /// ONNX Runtime session configuration.
    pub inference: InferenceConfig,
}

impl Default for YuNetConfig {
    fn default() -> Self {
        Self {
            input_width: 320,
            input_height: 320,
            score_threshold: 0.6,
            nms_threshold: 0.3,
            top_k: 5000,
            inference: InferenceConfig::default(),
        }
    }
}

/// ONNX Runtime wrapper for OpenCV's YuNet (`face_detection_yunet_2023mar.onnx`) detector.
pub struct YuNetDetector {
    session: Session,
    config: YuNetConfig,
}

impl YuNetDetector {
    /// Loads a YuNet ONNX model from disk with the provided configuration.
    ///
    /// If the ONNX graph specifies fixed spatial input dimensions (e.g. `1x3x640x640` as in
    /// OpenCV Zoo's `face_detection_yunet_2023mar.onnx`), those static dimensions are adopted
    /// automatically; otherwise `config.input_width` and `config.input_height` are used.
    pub fn from_file(
        model_path: impl AsRef<Path>,
        mut config: YuNetConfig,
    ) -> Result<Self, VisionError> {
        let session = build_session_from_file(model_path, &config.inference)?;

        if let Some(input) = session.inputs().first()
            && let ValueType::Tensor { shape, .. } = input.dtype()
            && shape.len() == 4
        {
            if shape[2] > 0 && shape[2] as u32 != config.input_height {
                info!(
                    configured = config.input_height,
                    model = shape[2],
                    "Adopting static YuNet model input height"
                );
                config.input_height = shape[2] as u32;
            }
            if shape[3] > 0 && shape[3] as u32 != config.input_width {
                info!(
                    configured = config.input_width,
                    model = shape[3],
                    "Adopting static YuNet model input width"
                );
                config.input_width = shape[3] as u32;
            }
        }

        if config.input_width == 0
            || config.input_height == 0
            || !config.input_width.is_multiple_of(32)
            || !config.input_height.is_multiple_of(32)
        {
            return Err(VisionError::InvalidDimensions {
                width: config.input_width,
                height: config.input_height,
            });
        }

        Ok(Self { session, config })
    }

    /// Returns the active `(width, height)` network input dimensions.
    pub fn input_size(&self) -> (u32, u32) {
        (self.config.input_width, self.config.input_height)
    }
}

impl FaceDetector for YuNetDetector {
    /// Runs YuNet face detection on an RGB [`Frame`], returning all detected faces
    /// sorted by confidence score descending after NMS.
    fn detect(&mut self, frame: &Frame) -> Result<Vec<FaceDetection>, VisionError> {
        let in_w = self.config.input_width as usize;
        let in_h = self.config.input_height as usize;

        let (input_data, scale) = preprocess_letterbox_bgr(frame, in_w, in_h);
        let input_tensor = Tensor::from_array(([1usize, 3, in_h, in_w], input_data))?;

        let outputs = self.session.run(ort::inputs!["input" => input_tensor])?;

        let mut candidates = Vec::new();
        let orig_w = frame.width() as f32;
        let orig_h = frame.height() as f32;
        let inv_scale = 1.0 / scale;

        for stride in STRIDES {
            let cols = in_w / stride;
            let rows = in_h / stride;
            let expected_cells = rows * cols;

            let cls_name = format!("cls_{stride}");
            let obj_name = format!("obj_{stride}");
            let bbox_name = format!("bbox_{stride}");
            let kps_name = format!("kps_{stride}");

            let (_cls_shape, cls) = outputs[cls_name.as_str()].try_extract_tensor::<f32>()?;
            let (_obj_shape, obj) = outputs[obj_name.as_str()].try_extract_tensor::<f32>()?;
            let (_bbox_shape, bbox) = outputs[bbox_name.as_str()].try_extract_tensor::<f32>()?;
            let (_kps_shape, kps) = outputs[kps_name.as_str()].try_extract_tensor::<f32>()?;

            if cls.len() < expected_cells
                || obj.len() < expected_cells
                || bbox.len() < expected_cells * 4
                || kps.len() < expected_cells * 10
            {
                return Err(VisionError::ModelIo(format!(
                    "unexpected YuNet output size for stride {stride} (expected {expected_cells} cells)"
                )));
            }

            let stride_f = stride as f32;
            for r in 0..rows {
                let r_f = r as f32;
                for c in 0..cols {
                    let idx = r * cols + c;
                    let cls_score = cls[idx].clamp(0.0, 1.0);
                    let obj_score = obj[idx].clamp(0.0, 1.0);
                    let score = (cls_score * obj_score).sqrt();
                    if score < self.config.score_threshold {
                        continue;
                    }

                    let c_f = c as f32;
                    let b = idx * 4;
                    let cx = (c_f + bbox[b]) * stride_f;
                    let cy = (r_f + bbox[b + 1]) * stride_f;
                    let bw = bbox[b + 2].exp() * stride_f;
                    let bh = bbox[b + 3].exp() * stride_f;

                    let x1 = (cx - bw * 0.5) * inv_scale;
                    let y1 = (cy - bh * 0.5) * inv_scale;
                    let w = bw * inv_scale;
                    let h = bh * inv_scale;

                    let k = idx * 10;
                    let mut pts = [[0.0_f32; 2]; 5];
                    for (i, pt) in pts.iter_mut().enumerate() {
                        let lx = (kps[k + 2 * i] + c_f) * stride_f * inv_scale;
                        let ly = (kps[k + 2 * i + 1] + r_f) * stride_f * inv_scale;
                        *pt = [lx.clamp(0.0, orig_w), ly.clamp(0.0, orig_h)];
                    }

                    candidates.push(FaceDetection {
                        bbox: BoundingBox::new(x1, y1, w, h).clamp(orig_w, orig_h),
                        landmarks: FaceLandmarks5::from_array(pts),
                        score,
                    });
                }
            }
        }

        let detections = nms(candidates, self.config.nms_threshold, self.config.top_k);
        debug!(count = detections.len(), "YuNet inference completed");
        Ok(detections)
    }
}

/// Resizes `frame` with aspect-ratio-preserving letterboxing (top-left anchored, zero-padded
/// on right/bottom) into an NCHW `1 x 3 x in_h x in_w` **BGR** `f32` buffer in `[0.0, 255.0]`.
fn preprocess_letterbox_bgr(frame: &Frame, in_w: usize, in_h: usize) -> (Vec<f32>, f32) {
    let src_w = frame.width() as usize;
    let src_h = frame.height() as usize;

    let scale = (in_w as f32 / src_w as f32).min(in_h as f32 / src_h as f32);
    let resized_w = ((src_w as f32 * scale).round() as usize).clamp(1, in_w);
    let resized_h = ((src_h as f32 * scale).round() as usize).clamp(1, in_h);

    let plane = in_w * in_h;
    let mut tensor = vec![0.0_f32; 3 * plane];
    let src = frame.as_rgb();

    let scale_x = src_w as f32 / resized_w as f32;
    let scale_y = src_h as f32 / resized_h as f32;

    for y in 0..resized_h {
        // Center-aligned bilinear coordinate mapping (matches OpenCV cv::resize).
        let sy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (src_h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let fy = sy - y0 as f32;
        let wy0 = 1.0 - fy;

        for x in 0..resized_w {
            let sx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (src_w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let fx = sx - x0 as f32;
            let wx0 = 1.0 - fx;

            let i00 = (y0 * src_w + x0) * 3;
            let i10 = (y0 * src_w + x1) * 3;
            let i01 = (y1 * src_w + x0) * 3;
            let i11 = (y1 * src_w + x1) * 3;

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

            let dst_idx = y * in_w + x;
            // YuNet expects BGR channel order in [0.0, 255.0].
            tensor[dst_idx] = b;
            tensor[plane + dst_idx] = g;
            tensor[2 * plane + dst_idx] = r;
        }
    }

    (tensor, scale)
}

fn nms(
    mut candidates: Vec<FaceDetection>,
    iou_threshold: f32,
    top_k: usize,
) -> Vec<FaceDetection> {
    candidates.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if candidates.len() > top_k {
        candidates.truncate(top_k);
    }

    let mut kept = Vec::new();
    let mut suppressed = vec![false; candidates.len()];

    for i in 0..candidates.len() {
        if suppressed[i] {
            continue;
        }
        let current = candidates[i];
        kept.push(current);

        for j in (i + 1)..candidates.len() {
            if !suppressed[j] && current.bbox.iou(&candidates[j].bbox) > iou_threshold {
                suppressed[j] = true;
            }
        }
    }

    kept
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nms_suppresses_overlapping_lower_score_boxes() {
        let dummy_lm = FaceLandmarks5::from_array([[0.0; 2]; 5]);
        let candidates = vec![
            FaceDetection {
                bbox: BoundingBox::new(10.0, 10.0, 100.0, 100.0),
                landmarks: dummy_lm,
                score: 0.95,
            },
            FaceDetection {
                bbox: BoundingBox::new(14.0, 12.0, 98.0, 100.0),
                landmarks: dummy_lm,
                score: 0.80,
            },
            FaceDetection {
                bbox: BoundingBox::new(200.0, 200.0, 80.0, 80.0),
                landmarks: dummy_lm,
                score: 0.88,
            },
        ];

        let kept = nms(candidates, 0.3, 100);
        assert_eq!(kept.len(), 2);
        assert!((kept[0].score - 0.95).abs() < 1e-6);
        assert!((kept[1].score - 0.88).abs() < 1e-6);
    }

    #[test]
    fn preprocess_letterbox_bgr_channel_order_and_padding() {
        // 4x2 solid pixel frame with R=200, G=100, B=50 -> letterboxed into 32x32
        // scale = 32 / 4 = 8.0, resized_w = 32, resized_h = 16, bottom half padded with 0.
        let mut data = Vec::with_capacity(4 * 2 * 3);
        for _ in 0..8 {
            data.extend_from_slice(&[200, 100, 50]);
        }
        let frame = Frame::from_rgb(4, 2, data).unwrap();
        let (tensor, scale) = preprocess_letterbox_bgr(&frame, 32, 32);

        assert!((scale - 8.0).abs() < 1e-6);
        let plane = 32 * 32;
        // Top-left pixel (0, 0): B=50, G=100, R=200
        assert!((tensor[0] - 50.0).abs() < 1e-3);
        assert!((tensor[plane] - 100.0).abs() < 1e-3);
        assert!((tensor[2 * plane] - 200.0).abs() < 1e-3);
        // Bottom padded row (y=20, x=0): all 0
        let pad_idx = 20 * 32;
        assert_eq!(tensor[pad_idx], 0.0);
        assert_eq!(tensor[plane + pad_idx], 0.0);
        assert_eq!(tensor[2 * plane + pad_idx], 0.0);
    }
}
