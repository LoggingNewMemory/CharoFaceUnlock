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

//! Zero-dependency pure-Rust eyeglasses detector operating on the canonical
//! `112x112` ArcFace aligned face canvas (`ARCFACE_REF_112`).
//!
//! Because eye centers are locked to `(38.3, 51.7)` and `(73.5, 51.5)` after
//! similarity alignment, eyeglasses leave directional, bilaterally symmetric
//! gradient signatures at three fixed anatomical zones while avoiding eyebrows:
//! 1. **Nose bridge (`x ∈ [50..62], y ∈ [45..56]`)**: coherent horizontal bar
//!    (`|mean_x(Gy)|`) across the smooth vertical nose bridge.
//! 2. **Under-eye rims (`x ∈ [28..48]` & `[64..84], y ∈ [59..69]`)**: bilateral
//!    coherent horizontal lower-frame edges across three arc segments per eye.
//! 3. **Outer temple rims (`x ∈ [18..28]` & `[84..94], y ∈ [44..58]`)**: bilateral
//!    coherent vertical outer-frame edges (`|mean_y(Gx)|`).
//!
//! All three responses are normalized by the subject's own cheek gradient and face
//! contrast so brightness, skin tone, and webcam sharpness cancel out.

use crate::align::ARCFACE_IMAGE_SIZE;
use crate::error::VisionError;
use crate::frame::Frame;
use crate::traits::{GlassesAssessment, GlassesDetector};

/// Default probability threshold above which a subject is classified as wearing glasses.
pub const DEFAULT_GLASSES_DETECT_THRESHOLD: f32 = 0.50;

/// Default probability threshold below which glasses are considered removed (hysteresis).
pub const DEFAULT_GLASSES_REMOVED_THRESHOLD: f32 = 0.38;

const W: usize = ARCFACE_IMAGE_SIZE as usize;
const H: usize = ARCFACE_IMAGE_SIZE as usize;

/// Tunable calibration parameters for [`AlignedGlassesDetector`].
#[derive(Debug, Clone, Copy)]
pub struct GlassesDetectorConfig {
    /// Minimum normalization denominator so flat/dim frames do not amplify noise.
    pub min_ref_gradient: f32,
    /// Bridge normalized response at which `bridge_score` begins rising above 0.
    pub bridge_low: f32,
    /// Bridge normalized response at which `bridge_score` saturates at 1.
    pub bridge_high: f32,
    /// Under-eye rim normalized response at which `rim_score` begins rising above 0.
    pub rim_low: f32,
    /// Under-eye rim normalized response at which `rim_score` saturates at 1.
    pub rim_high: f32,
    /// Outer-temple normalized response at which `temple_score` begins rising above 0.
    pub temple_low: f32,
    /// Outer-temple normalized response at which `temple_score` saturates at 1.
    pub temple_high: f32,
}

impl Default for GlassesDetectorConfig {
    fn default() -> Self {
        Self {
            min_ref_gradient: 4.0,
            bridge_low: 0.45,
            bridge_high: 2.10,
            rim_low: 0.42,
            rim_high: 1.90,
            temple_low: 0.50,
            temple_high: 2.20,
        }
    }
}

/// Pure-Rust directional edge & bilateral symmetry eyeglasses detector on `112x112` aligned faces.
#[derive(Debug, Clone, Copy, Default)]
pub struct AlignedGlassesDetector {
    config: GlassesDetectorConfig,
}

impl AlignedGlassesDetector {
    pub fn new(config: GlassesDetectorConfig) -> Self {
        Self { config }
    }
}

impl GlassesDetector for AlignedGlassesDetector {
    fn assess_aligned(&mut self, aligned_face: &Frame) -> Result<GlassesAssessment, VisionError> {
        if aligned_face.width() != ARCFACE_IMAGE_SIZE || aligned_face.height() != ARCFACE_IMAGE_SIZE
        {
            return Err(VisionError::InvalidDimensions {
                width: aligned_face.width(),
                height: aligned_face.height(),
            });
        }

        // 1. Convert 112x112 RGB to BT.601 grayscale and smooth with a 3x3 Gaussian kernel
        //    to suppress single-pixel sensor noise while preserving 1-2px eyeglass rims.
        let rgb = aligned_face.as_rgb();
        let mut raw_gray = [0.0_f32; W * H];
        for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate() {
            raw_gray[i] = 0.299 * px[0] as f32 + 0.587 * px[1] as f32 + 0.114 * px[2] as f32;
        }

        let mut gray = raw_gray;
        for y in 1..(H - 1) {
            for x in 1..(W - 1) {
                let idx = y * W + x;
                let s = raw_gray[idx - W - 1]
                    + 2.0 * raw_gray[idx - W]
                    + raw_gray[idx - W + 1]
                    + 2.0 * raw_gray[idx - 1]
                    + 4.0 * raw_gray[idx]
                    + 2.0 * raw_gray[idx + 1]
                    + raw_gray[idx + W - 1]
                    + 2.0 * raw_gray[idx + W]
                    + raw_gray[idx + W + 1];
                gray[idx] = s * (1.0 / 16.0);
            }
        }

        // 2. Compute signed Sobel gradients Gx, Gy scaled by 1/8 (intensity units).
        let mut gx = [0.0_f32; W * H];
        let mut gy = [0.0_f32; W * H];
        for y in 1..(H - 1) {
            for x in 1..(W - 1) {
                let idx = y * W + x;
                let tl = gray[idx - W - 1];
                let tc = gray[idx - W];
                let tr = gray[idx - W + 1];
                let ml = gray[idx - 1];
                let mr = gray[idx + 1];
                let bl = gray[idx + W - 1];
                let bc = gray[idx + W];
                let br = gray[idx + W + 1];

                gx[idx] = ((tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl)) * 0.125;
                gy[idx] = ((bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr)) * 0.125;
            }
        }

        // 3. Per-face skin reference gradient & interior contrast spread.
        let cheek_grad =
            0.5 * (mean_abs_grad(&gy, 26..=42, 72..=84) + mean_abs_grad(&gy, 70..=86, 72..=84));
        let face_std = region_std(&gray, 24..=88, 32..=96);
        let denom = (cheek_grad + 0.14 * face_std).max(self.config.min_ref_gradient);

        // 4. Feature A: Nose-bridge coherent horizontal edge (x in [50..=62], y in [45..=56]).
        //    Bare nose bridges have smooth vertical profiles; eyeglass bridges introduce a
        //    coherent horizontal band across all columns.
        let bridge_peak = peak_coherent_horizontal(&gy, 50..=62, 45..=56);
        let bridge_norm = bridge_peak / denom;
        let bridge_score =
            linear_ramp(bridge_norm, self.config.bridge_low, self.config.bridge_high);

        // 5. Feature B: Bilateral under-eye lower frame rim (y in [59..=69]).
        //    Each side is evaluated in 3 narrow horizontal segments to follow curved rims.
        let left_rim = segmented_horizontal_arc(&gy, &[(28, 34), (35, 41), (42, 48)], 59..=69);
        let right_rim = segmented_horizontal_arc(&gy, &[(64, 70), (71, 77), (78, 84)], 59..=69);
        let bilateral_rim = 0.65 * left_rim.min(right_rim) + 0.35 * 0.5 * (left_rim + right_rim);
        let rim_norm = bilateral_rim / denom;
        let rim_score = linear_ramp(rim_norm, self.config.rim_low, self.config.rim_high);

        // 6. Feature C: Bilateral outer temple / vertical side rim (y in [44..=58]).
        let left_temple = peak_coherent_vertical(&gx, 18..=28, 44..=58);
        let right_temple = peak_coherent_vertical(&gx, 84..=94, 44..=58);
        let bilateral_temple =
            0.65 * left_temple.min(right_temple) + 0.35 * 0.5 * (left_temple + right_temple);
        let temple_norm = bilateral_temple / denom;
        let temple_score =
            linear_ramp(temple_norm, self.config.temple_low, self.config.temple_high);

        // 7. Combine weighted structural scores with a multi-zone confirmation bonus.
        //    - Full-rim glasses activate all 3 zones strongly.
        //    - Half-rim / rimless glasses activate bridge + outer temple hinges.
        //    - Bare faces stay near 0 on bridge and bilateral under-eye rims.
        let active_zones = [bridge_score, rim_score, temple_score]
            .into_iter()
            .filter(|&s| s >= 0.35)
            .count();
        let multi_zone_bonus = match active_zones {
            3 => 0.14,
            2 => 0.07,
            _ => -0.06,
        };
        let combined =
            (0.44 * bridge_score + 0.34 * rim_score + 0.22 * temple_score + multi_zone_bonus)
                .clamp(0.0, 1.0);

        // Smooth sigmoid centered at 0.42 so clear glasses map ~0.65..0.98 and bare faces ~0.05..0.30.
        let probability = sigmoid(6.5 * (combined - 0.42)).clamp(0.0, 1.0);

        GlassesAssessment::new(probability, bridge_score, rim_score, temple_score)
    }
}

fn mean_abs_grad(
    grad: &[f32; W * H],
    xs: std::ops::RangeInclusive<usize>,
    ys: std::ops::RangeInclusive<usize>,
) -> f32 {
    let mut sum = 0.0_f32;
    let mut count = 0usize;
    for y in ys {
        for x in xs.clone() {
            sum += grad[y * W + x].abs();
            count += 1;
        }
    }
    if count == 0 { 0.0 } else { sum / count as f32 }
}

fn region_std(
    gray: &[f32; W * H],
    xs: std::ops::RangeInclusive<usize>,
    ys: std::ops::RangeInclusive<usize>,
) -> f32 {
    let mut sum = 0.0_f32;
    let mut count = 0usize;
    for y in ys.clone() {
        for x in xs.clone() {
            sum += gray[y * W + x];
            count += 1;
        }
    }
    if count == 0 {
        return 0.0;
    }
    let mean = sum / count as f32;
    let mut var = 0.0_f32;
    for y in ys {
        for x in xs.clone() {
            let d = gray[y * W + x] - mean;
            var += d * d;
        }
    }
    (var / count as f32).sqrt()
}

/// Peak row-wise coherent horizontal edge `|mean_x(Gy(x, y))|` across `xs` and `ys`.
fn peak_coherent_horizontal(
    gy: &[f32; W * H],
    xs: std::ops::RangeInclusive<usize>,
    ys: std::ops::RangeInclusive<usize>,
) -> f32 {
    let width = (*xs.end() - *xs.start() + 1) as f32;
    let mut best = 0.0_f32;
    for y in ys {
        let mut signed_sum = 0.0_f32;
        for x in xs.clone() {
            signed_sum += gy[y * W + x];
        }
        let coh = (signed_sum / width).abs();
        if coh > best {
            best = coh;
        }
    }
    best
}

/// Average of per-segment horizontal edge peaks so curved lower eyeglass rims score cleanly.
fn segmented_horizontal_arc(
    gy: &[f32; W * H],
    segments: &[(usize, usize)],
    ys: std::ops::RangeInclusive<usize>,
) -> f32 {
    if segments.is_empty() {
        return 0.0;
    }
    let mut total = 0.0_f32;
    for &(x0, x1) in segments {
        total += peak_coherent_horizontal(gy, x0..=x1, ys.clone());
    }
    total / segments.len() as f32
}

/// Peak column-wise coherent vertical edge `|mean_y(Gx(x, y))|` across `xs` and `ys`.
fn peak_coherent_vertical(
    gx: &[f32; W * H],
    xs: std::ops::RangeInclusive<usize>,
    ys: std::ops::RangeInclusive<usize>,
) -> f32 {
    let height = (*ys.end() - *ys.start() + 1) as f32;
    let mut best = 0.0_f32;
    for x in xs {
        let mut signed_sum = 0.0_f32;
        for y in ys.clone() {
            signed_sum += gx[y * W + x];
        }
        let coh = (signed_sum / height).abs();
        if coh > best {
            best = coh;
        }
    }
    best
}

#[inline]
fn linear_ramp(val: f32, low: f32, high: f32) -> f32 {
    if high <= low {
        return 0.0;
    }
    ((val - low) / (high - low)).clamp(0.0, 1.0)
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_bare_face() -> Frame {
        let mut rgb = vec![0u8; W * H * 3];
        for y in 0..H {
            for x in 0..W {
                // Smooth shaded face oval + eyebrows (y=39) + eyes (38,52) & (74,52)
                let dx = (x as f32 - 56.0) / 42.0;
                let dy = (y as f32 - 58.0) / 50.0;
                let skin = (185.0 - 22.0 * (dx * dx + dy * dy)).clamp(110.0, 195.0);
                let mut v = skin;

                // Subtle vertical nose shading
                let nose_dx = (x as f32 - 56.0).abs();
                if (44..=74).contains(&y) && nose_dx < 6.0 {
                    v += (6.0 - nose_dx) * 1.5;
                }

                // Eyebrows at y=38..41 (must NOT trigger glasses detector)
                if (38..=41).contains(&y) && ((27..=47).contains(&x) || (65..=85).contains(&x)) {
                    v = 55.0;
                }

                // Dark pupils/irises centered at (38,52) and (74,52)
                let d_l = ((x as f32 - 38.3).powi(2) + (y as f32 - 51.7).powi(2)).sqrt();
                let d_r = ((x as f32 - 73.5).powi(2) + (y as f32 - 51.5).powi(2)).sqrt();
                if d_l < 4.5 || d_r < 4.5 {
                    v = 45.0;
                }

                let idx = (y * W + x) * 3;
                let b = v.clamp(0.0, 255.0) as u8;
                rgb[idx] = b;
                rgb[idx + 1] = b;
                rgb[idx + 2] = b;
            }
        }
        Frame::from_rgb(ARCFACE_IMAGE_SIZE, ARCFACE_IMAGE_SIZE, rgb).unwrap()
    }

    fn draw_glasses(frame: &Frame, rim_intensity: u8, full_rim: bool) -> Frame {
        let mut rgb = frame.as_rgb().to_vec();
        let mut paint = |x: usize, y: usize| {
            let idx = (y * W + x) * 3;
            rgb[idx] = rim_intensity;
            rgb[idx + 1] = rim_intensity;
            rgb[idx + 2] = rim_intensity;
        };

        // Nose bridge bar across x=[49..=63], y=49..=50
        for y in 49..=50 {
            for x in 49..=63 {
                paint(x, y);
            }
        }
        // Outer vertical rims at x=23..=24 and x=88..=89, y=45..=61
        for y in 45..=61 {
            for x in [23, 24, 88, 89] {
                paint(x, y);
            }
        }
        if full_rim {
            // Lower rims under both eyes at y=62..=63
            for y in 62..=63 {
                for x in 24..=50 {
                    paint(x, y);
                }
                for x in 62..=88 {
                    paint(x, y);
                }
            }
        }

        Frame::from_rgb(ARCFACE_IMAGE_SIZE, ARCFACE_IMAGE_SIZE, rgb).unwrap()
    }

    #[test]
    fn distinguishes_bare_face_from_full_and_half_rim_glasses() {
        let mut det = AlignedGlassesDetector::default();
        let bare = synthetic_bare_face();
        let full_glasses = draw_glasses(&bare, 30, true);
        let thin_half_rim = draw_glasses(&bare, 75, false);

        let bare_res = det.assess_aligned(&bare).unwrap();
        let full_res = det.assess_aligned(&full_glasses).unwrap();
        let half_res = det.assess_aligned(&thin_half_rim).unwrap();

        assert!(
            !bare_res.is_wearing_glasses(DEFAULT_GLASSES_DETECT_THRESHOLD),
            "bare face with eyebrows should not trigger glasses: {bare_res:?}"
        );
        assert!(
            full_res.is_wearing_glasses(DEFAULT_GLASSES_DETECT_THRESHOLD),
            "full-rim glasses should be detected: {full_res:?}"
        );
        assert!(
            half_res.is_wearing_glasses(DEFAULT_GLASSES_DETECT_THRESHOLD),
            "half-rim glasses should be detected: {half_res:?}"
        );
        assert!(full_res.probability() > bare_res.probability() + 0.35);
    }

    #[test]
    fn rejects_non_112_input() {
        let mut det = AlignedGlassesDetector::default();
        let wrong = Frame::from_rgb(64, 64, vec![128u8; 64 * 64 * 3]).unwrap();
        assert!(det.assess_aligned(&wrong).is_err());
    }
}
