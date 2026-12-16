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

use faceunlock_core::{Affine2x3, FaceLandmarks5, Point2D};

use crate::error::VisionError;
use crate::frame::Frame;

/// Standard ArcFace aligned face image size (`112x112`).
pub const ARCFACE_IMAGE_SIZE: u32 = 112;

/// Warps `src` into a `dst_width x dst_height` RGB [`Frame`] using inverse-mapped bilinear
/// interpolation with zero constant borders (matching OpenCV `cv::warpAffine` defaults).
pub fn warp_affine_bilinear(
    src: &Frame,
    transform: &Affine2x3,
    dst_width: u32,
    dst_height: u32,
) -> Result<Frame, VisionError> {
    if dst_width == 0 || dst_height == 0 {
        return Err(VisionError::InvalidDimensions {
            width: dst_width,
            height: dst_height,
        });
    }

    let inv = transform.invert()?;
    let src_w = src.width() as i32;
    let src_h = src.height() as i32;
    let src_rgb = src.as_rgb();

    let mut out = vec![0u8; (dst_width as usize) * (dst_height as usize) * 3];

    let sample = |x: i32, y: i32| -> [f32; 3] {
        if x < 0 || y < 0 || x >= src_w || y >= src_h {
            [0.0, 0.0, 0.0]
        } else {
            let idx = ((y as usize) * (src_w as usize) + (x as usize)) * 3;
            [
                src_rgb[idx] as f32,
                src_rgb[idx + 1] as f32,
                src_rgb[idx + 2] as f32,
            ]
        }
    };

    for dy in 0..dst_height {
        let dy_f = dy as f32;
        for dx in 0..dst_width {
            let src_pt = inv.apply(Point2D::new(dx as f32, dy_f));
            let sx = src_pt.x;
            let sy = src_pt.y;

            let x0 = sx.floor() as i32;
            let y0 = sy.floor() as i32;

            // Fast skip if all four sampling neighbors lie outside the source image.
            if x0 + 1 < 0 || y0 + 1 < 0 || x0 >= src_w || y0 >= src_h {
                continue;
            }

            let fx = sx - x0 as f32;
            let fy = sy - y0 as f32;

            let w00 = (1.0 - fx) * (1.0 - fy);
            let w10 = fx * (1.0 - fy);
            let w01 = (1.0 - fx) * fy;
            let w11 = fx * fy;

            let p00 = sample(x0, y0);
            let p10 = sample(x0 + 1, y0);
            let p01 = sample(x0, y0 + 1);
            let p11 = sample(x0 + 1, y0 + 1);

            let out_idx = ((dy as usize) * (dst_width as usize) + (dx as usize)) * 3;
            for c in 0..3 {
                let val = w00 * p00[c] + w10 * p10[c] + w01 * p01[c] + w11 * p11[c];
                out[out_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    Frame::from_rgb(dst_width, dst_height, out)
}

/// Computes the Umeyama 5-point similarity transform for `landmarks` and warps `frame`
/// into an aligned `112x112` RGB face crop suitable for MobileFaceNet / ArcFace.
pub fn align_face_112(frame: &Frame, landmarks: &FaceLandmarks5) -> Result<Frame, VisionError> {
    let affine = Affine2x3::arcface_112(landmarks)?;
    warp_affine_bilinear(frame, &affine, ARCFACE_IMAGE_SIZE, ARCFACE_IMAGE_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use faceunlock_core::ARCFACE_REF_112;

    #[test]
    fn identity_warp_preserves_image() {
        let mut data = Vec::with_capacity(16 * 16 * 3);
        for y in 0..16u8 {
            for x in 0..16u8 {
                data.extend_from_slice(&[x * 16, y * 16, (x + y) * 8]);
            }
        }
        let src = Frame::from_rgb(16, 16, data).unwrap();
        let warped = warp_affine_bilinear(&src, &Affine2x3::identity(), 16, 16).unwrap();
        assert_eq!(src.as_rgb(), warped.as_rgb());
    }

    #[test]
    fn align_face_112_maps_landmarks_to_arcface_reference() {
        // Create a 320x240 image and place bright white markers at transformed ArcFace landmarks.
        let width = 320u32;
        let height = 240u32;
        let mut data = vec![0u8; (width * height * 3) as usize];

        let angle = -0.25_f32;
        let scale = 1.6_f32;
        let tx = 80.0_f32;
        let ty = 30.0_f32;
        let ref_to_img = Affine2x3::new([
            [scale * angle.cos(), -scale * angle.sin(), tx],
            [scale * angle.sin(), scale * angle.cos(), ty],
        ]);

        let mut src_pts = [[0.0_f32; 2]; 5];
        for (i, &ref_pt) in ARCFACE_REF_112.iter().enumerate() {
            let p = ref_to_img.apply(Point2D::from_array(ref_pt));
            src_pts[i] = p.to_array();
            // Paint a 5x5 bright marker centered on each source landmark.
            let cx = p.x.round() as i32;
            let cy = p.y.round() as i32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    let x = (cx + dx) as usize;
                    let y = (cy + dy) as usize;
                    let idx = (y * width as usize + x) * 3;
                    data[idx] = 255;
                    data[idx + 1] = 255;
                    data[idx + 2] = 255;
                }
            }
        }

        let frame = Frame::from_rgb(width, height, data).unwrap();
        let landmarks = FaceLandmarks5::from_array(src_pts);
        let aligned = align_face_112(&frame, &landmarks).unwrap();

        assert_eq!(aligned.width(), 112);
        assert_eq!(aligned.height(), 112);

        // Each canonical ArcFace landmark pixel in the aligned 112x112 output should be bright.
        for &[rx, ry] in &ARCFACE_REF_112 {
            let px = aligned.pixel(rx.round() as u32, ry.round() as u32);
            assert!(
                px[0] > 200 && px[1] > 200 && px[2] > 200,
                "expected bright aligned landmark at ({rx}, {ry}), got {px:?}"
            );
        }
    }
}
