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

use faceunlock_core::FaceDetection;
use image::{ImageFormat, RgbImage};

use crate::align::align_face_112;
use crate::error::VisionError;

/// An in-memory 8-bit RGB frame (`width * height * 3` bytes, row-major `R, G, B`).
///
/// Raw webcam frames live strictly in volatile RAM and are dropped immediately
/// after tensor extraction.
#[derive(Debug, Clone)]
pub struct Frame {
    width: u32,
    height: u32,
    data: Vec<u8>,
}

impl Frame {
    /// Creates a new `Frame` from raw RGB8 pixel data.
    pub fn from_rgb(width: u32, height: u32, data: Vec<u8>) -> Result<Self, VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or(VisionError::InvalidDimensions { width, height })?;
        if data.len() != expected {
            return Err(VisionError::FrameDecode(format!(
                "expected {expected} RGB bytes for {width}x{height}, got {}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            data,
        })
    }

    /// Wraps an [`image::RgbImage`] as a `Frame` without copying.
    pub fn from_rgb_image(img: RgbImage) -> Result<Self, VisionError> {
        let (width, height) = img.dimensions();
        Self::from_rgb(width, height, img.into_raw())
    }

    /// Converts this frame into an [`image::RgbImage`].
    pub fn to_rgb_image(&self) -> RgbImage {
        RgbImage::from_raw(self.width, self.height, self.data.clone())
            .expect("Frame invariants guarantee valid RgbImage buffer")
    }

    /// Decodes a V4L2 `BGR3` (24-bit BGR) buffer into an RGB `Frame`.
    pub fn from_bgr(width: u32, height: u32, bgr: &[u8]) -> Result<Self, VisionError> {
        if width == 0 || height == 0 {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let expected = (width as usize) * (height as usize) * 3;
        if bgr.len() < expected {
            return Err(VisionError::FrameDecode(format!(
                "BGR buffer too short: expected {expected}, got {}",
                bgr.len()
            )));
        }
        let mut rgb = vec![0u8; expected];
        let (dst_chunks, _) = rgb.as_chunks_mut::<3>();
        let (src_chunks, _) = bgr[..expected].as_chunks::<3>();
        for (dst, src) in dst_chunks.iter_mut().zip(src_chunks.iter()) {
            dst[0] = src[2];
            dst[1] = src[1];
            dst[2] = src[0];
        }
        Ok(Self {
            width,
            height,
            data: rgb,
        })
    }

    /// Decodes a V4L2 `YUYV` (YUV 4:2:2 packed: `Y0 U Y1 V`) buffer into an RGB `Frame`.
    pub fn from_yuyv(width: u32, height: u32, yuyv: &[u8]) -> Result<Self, VisionError> {
        if width == 0 || height == 0 || !width.is_multiple_of(2) {
            return Err(VisionError::InvalidDimensions { width, height });
        }
        let expected_yuyv = (width as usize) * (height as usize) * 2;
        if yuyv.len() < expected_yuyv {
            return Err(VisionError::FrameDecode(format!(
                "YUYV buffer too short: expected {expected_yuyv}, got {}",
                yuyv.len()
            )));
        }

        let mut rgb = vec![0u8; (width as usize) * (height as usize) * 3];
        let (rgb_pairs, _) = rgb.as_chunks_mut::<6>();
        let (yuyv_chunks, _) = yuyv[..expected_yuyv].as_chunks::<4>();
        for (rgb_pair, yuyv_chunk) in rgb_pairs.iter_mut().zip(yuyv_chunks.iter()) {
            let y0 = yuyv_chunk[0] as i32;
            let u = yuyv_chunk[1] as i32 - 128;
            let y1 = yuyv_chunk[2] as i32;
            let v = yuyv_chunk[3] as i32 - 128;

            // Fixed-point BT.601 YUV -> RGB conversion.
            let r_delta = (359 * v) >> 8;
            let g_delta = (88 * u + 183 * v) >> 8;
            let b_delta = (454 * u) >> 8;

            rgb_pair[0] = (y0 + r_delta).clamp(0, 255) as u8;
            rgb_pair[1] = (y0 - g_delta).clamp(0, 255) as u8;
            rgb_pair[2] = (y0 + b_delta).clamp(0, 255) as u8;

            rgb_pair[3] = (y1 + r_delta).clamp(0, 255) as u8;
            rgb_pair[4] = (y1 - g_delta).clamp(0, 255) as u8;
            rgb_pair[5] = (y1 + b_delta).clamp(0, 255) as u8;
        }

        Ok(Self {
            width,
            height,
            data: rgb,
        })
    }

    /// Decodes a V4L2 `MJPG` (Motion-JPEG) buffer into an RGB `Frame`.
    pub fn from_mjpg(mjpg: &[u8]) -> Result<Self, VisionError> {
        let decoded = image::load_from_memory_with_format(mjpg, ImageFormat::Jpeg)
            .map_err(|e| VisionError::FrameDecode(format!("MJPG decode error: {e}")))?;
        Self::from_rgb_image(decoded.into_rgb8())
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub fn as_rgb(&self) -> &[u8] {
        &self.data
    }

    /// Returns the RGB pixel at `(x, y)` without bounds checking.
    #[inline]
    pub fn pixel(&self, x: u32, y: u32) -> [u8; 3] {
        let idx = ((y as usize) * (self.width as usize) + (x as usize)) * 3;
        [self.data[idx], self.data[idx + 1], self.data[idx + 2]]
    }

    /// Computes average frame luminance `Y` in `[0.0, 255.0]` using BT.601 weights.
    ///
    /// Useful for low-light detection (e.g. `Y < 40.0` triggers fallback or brightness hint).
    pub fn mean_luminance(&self) -> f32 {
        let pixel_count = (self.width as usize) * (self.height as usize);
        if pixel_count == 0 {
            return 0.0;
        }
        let (rgb_pixels, _) = self.data.as_chunks::<3>();
        let sum: f64 = rgb_pixels
            .iter()
            .map(|rgb| 0.299 * (rgb[0] as f64) + 0.587 * (rgb[1] as f64) + 0.114 * (rgb[2] as f64))
            .sum();
        (sum / pixel_count as f64) as f32
    }

    /// Fast strided integer BT.601 mean luminance (`< 0.03 ms` on `640x480`), sampling every 8th pixel.
    pub fn fast_mean_luminance(&self) -> f32 {
        let (rgb_pixels, _) = self.data.as_chunks::<3>();
        if rgb_pixels.is_empty() {
            return 0.0;
        }
        let mut sum: u64 = 0;
        let mut count: u64 = 0;
        for rgb in rgb_pixels.iter().step_by(8) {
            let y = (77 * rgb[0] as u32 + 150 * rgb[1] as u32 + 29 * rgb[2] as u32) >> 8;
            sum += y as u64;
            count += 1;
        }
        if count == 0 {
            0.0
        } else {
            sum as f32 / count as f32
        }
    }

    /// Returns `true` if average frame luminance falls below `min_luminance` (e.g. `40.0`).
    #[inline]
    pub fn is_low_light(&self, min_luminance: f32) -> bool {
        self.fast_mean_luminance() < min_luminance
    }

    /// Returns a gamma-adjusted copy of this frame using a fast 256-entry lookup table
    /// (`gamma < 1.0`, e.g. `0.72`, gently lifts dim shadows for YuNet detection and
    /// MobileFaceNet alignment).
    ///
    /// Note: Keep MiniFASNet anti-spoofing on the **raw unmodified frame** so artificial
    /// contrast boosting never distorts spoof/texture artifacts.
    pub fn with_gamma(&self, gamma: f32) -> Self {
        let g = gamma.clamp(0.25, 3.0);
        let mut lut = [0u8; 256];
        for (i, slot) in lut.iter_mut().enumerate() {
            let norm = (i as f32) / 255.0;
            *slot = (norm.powf(g) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
        let data = self.data.iter().map(|&b| lut[b as usize]).collect();
        Self {
            width: self.width,
            height: self.height,
            data,
        }
    }

    /// Aligns the detected face in this frame to a canonical `112x112` ArcFace RGB crop.
    pub fn align_face_112(&self, detection: &FaceDetection) -> Result<Frame, VisionError> {
        align_face_112(self, &detection.landmarks)
    }
}

/// Computes ultra-fast (`< 0.01 ms`) mean luminance directly from a raw V4L2 `YUYV` buffer
/// **before** RGB color conversion by sampling every 8th luma (`Y`) byte.
pub fn fast_yuyv_mean_luminance(yuyv: &[u8], width: u32, height: u32) -> Option<f32> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(2)?;
    if expected == 0 || yuyv.len() < expected {
        return None;
    }
    let slice = &yuyv[..expected];
    let mut sum: u64 = 0;
    let mut count: u64 = 0;
    // In YUYV (`Y0 U Y1 V`), even byte indices are luma `Y`. Stride 16 samples every 8th pixel.
    for &y in slice.iter().step_by(16) {
        sum += y as u64;
        count += 1;
    }
    if count == 0 {
        None
    } else {
        Some(sum as f32 / count as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yuyv_neutral_gray_and_luminance() {
        // Y0=128, U=128, Y1=128, V=128 -> neutral gray (128, 128, 128)
        let yuyv = [128u8, 128, 128, 128, 128, 128, 128, 128];
        let frame = Frame::from_yuyv(2, 2, &yuyv).expect("valid yuyv");
        assert_eq!(frame.width(), 2);
        assert_eq!(frame.height(), 2);
        assert_eq!(frame.pixel(0, 0), [128, 128, 128]);
        assert!((frame.mean_luminance() - 128.0).abs() < 1e-3);
        assert!((frame.fast_mean_luminance() - 128.0).abs() < 2.0);
        let raw_luma = fast_yuyv_mean_luminance(&yuyv, 2, 2).expect("fast yuyv luma");
        assert!((raw_luma - 128.0).abs() < 1e-3);
    }

    #[test]
    fn bgr_to_rgb_swaps_channels() {
        let bgr = [10u8, 20, 30, 40, 50, 60];
        let frame = Frame::from_bgr(2, 1, &bgr).expect("valid bgr");
        assert_eq!(frame.pixel(0, 0), [30, 20, 10]);
        assert_eq!(frame.pixel(1, 0), [60, 50, 40]);
    }

    #[test]
    fn gamma_lut_lifts_dim_shadows_and_preserves_endpoints() {
        let frame = Frame::from_rgb(3, 1, vec![0, 0, 0, 40, 40, 40, 255, 255, 255]).unwrap();
        let lifted = frame.with_gamma(0.72);
        assert_eq!(lifted.pixel(0, 0), [0, 0, 0]);
        assert!(lifted.pixel(1, 0)[0] > 60 && lifted.pixel(1, 0)[0] < 90);
        assert_eq!(lifted.pixel(2, 0), [255, 255, 255]);
    }
}
