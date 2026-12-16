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

use faceunlock_core::Embedding;
use ort::session::Session;
use ort::value::{Tensor, ValueType};
use tracing::debug;

use crate::align::ARCFACE_IMAGE_SIZE;
use crate::error::VisionError;
use crate::frame::Frame;
use crate::runtime::{InferenceConfig, build_session_from_file};
use crate::traits::FaceEmbedder;

/// Configuration for the MobileFaceNet / ArcFace (`w600k_mbf`) ONNX identity embedder.
#[derive(Debug, Clone)]
pub struct MobileFaceNetConfig {
    /// Expected aligned face width (default `112`).
    pub input_width: u32,
    /// Expected aligned face height (default `112`).
    pub input_height: u32,
    /// Normalization mean subtracted per RGB channel (default `127.5`).
    pub mean: f32,
    /// Normalization divisor per RGB channel (default `127.5`).
    pub std: f32,
    /// ONNX Runtime session configuration.
    pub inference: InferenceConfig,
}

impl Default for MobileFaceNetConfig {
    fn default() -> Self {
        Self {
            input_width: ARCFACE_IMAGE_SIZE,
            input_height: ARCFACE_IMAGE_SIZE,
            mean: 127.5,
            std: 127.5,
            inference: InferenceConfig::default(),
        }
    }
}

/// ONNX Runtime wrapper for MobileFaceNet / ArcFace (`w600k_mbf.onnx`).
pub struct MobileFaceNetEmbedder {
    session: Session,
    input_name: String,
    output_name: String,
    input_width: u32,
    input_height: u32,
    mean: f32,
    std: f32,
}

impl MobileFaceNetEmbedder {
    /// Loads a MobileFaceNet ONNX model from disk.
    pub fn from_file(
        model_path: impl AsRef<Path>,
        config: MobileFaceNetConfig,
    ) -> Result<Self, VisionError> {
        if !config.std.is_finite() || config.std <= 0.0 {
            return Err(VisionError::ModelIo(format!(
                "invalid MobileFaceNet normalization std: {}",
                config.std
            )));
        }

        let session = build_session_from_file(model_path, &config.inference)?;

        let input = session
            .inputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("MobileFaceNet model has no inputs".into()))?;
        let output = session
            .outputs()
            .first()
            .ok_or_else(|| VisionError::ModelIo("MobileFaceNet model has no outputs".into()))?;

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
            input_width,
            input_height,
            mean: config.mean,
            std: config.std,
        })
    }

    /// Returns the expected aligned input `(width, height)`.
    #[inline]
    pub fn input_size(&self) -> (u32, u32) {
        (self.input_width, self.input_height)
    }
}

impl FaceEmbedder for MobileFaceNetEmbedder {
    fn extract(&mut self, aligned_face: &Frame) -> Result<Embedding, VisionError> {
        if aligned_face.width() != self.input_width || aligned_face.height() != self.input_height {
            return Err(VisionError::InvalidDimensions {
                width: aligned_face.width(),
                height: aligned_face.height(),
            });
        }

        let in_w = self.input_width as usize;
        let in_h = self.input_height as usize;
        let tensor_data = preprocess_arcface_rgb(aligned_face, self.mean, self.std);
        let input_tensor = Tensor::from_array(([1usize, 3, in_h, in_w], tensor_data))?;

        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => input_tensor])?;

        let (_shape, raw) = outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;
        let embedding = Embedding::from_raw(raw)?;
        debug!(dim = embedding.dim(), "MobileFaceNet embedding extracted");
        Ok(embedding)
    }
}

/// Converts an aligned RGB [`Frame`] to an NCHW `1 x 3 x H x W` `f32` tensor normalized
/// to `(pixel - mean) / std` (for ArcFace/MobileFaceNet: RGB in `[-1.0, 1.0]`).
fn preprocess_arcface_rgb(frame: &Frame, mean: f32, std: f32) -> Vec<f32> {
    let w = frame.width() as usize;
    let h = frame.height() as usize;
    let plane = w * h;
    let inv_std = 1.0 / std;

    let mut tensor = vec![0.0_f32; 3 * plane];
    let (pixels, _) = frame.as_rgb().as_chunks::<3>();

    for (idx, rgb) in pixels.iter().enumerate() {
        tensor[idx] = (rgb[0] as f32 - mean) * inv_std;
        tensor[plane + idx] = (rgb[1] as f32 - mean) * inv_std;
        tensor[2 * plane + idx] = (rgb[2] as f32 - mean) * inv_std;
    }

    tensor
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_arcface_rgb_normalizes_to_minus_one_plus_one() {
        // 2x1 pixels: (0, 127.5~128, 255) and (255, 0, 127)
        let data = vec![0, 128, 255, 255, 0, 127];
        let frame = Frame::from_rgb(2, 1, data).unwrap();
        let tensor = preprocess_arcface_rgb(&frame, 127.5, 127.5);

        assert_eq!(tensor.len(), 6);
        // R plane: indices 0, 1
        assert!((tensor[0] - (-1.0)).abs() < 1e-5);
        assert!((tensor[1] - 1.0).abs() < 1e-5);
        // G plane: indices 2, 3
        assert!((tensor[2] - (0.5 / 127.5)).abs() < 1e-5);
        assert!((tensor[3] - (-1.0)).abs() < 1e-5);
        // B plane: indices 4, 5
        assert!((tensor[4] - 1.0).abs() < 1e-5);
        assert!((tensor[5] - (-0.5 / 127.5)).abs() < 1e-5);
    }
}
