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

use nalgebra::{Matrix2, Vector2};

use crate::error::CoreError;
use crate::geometry::{FaceLandmarks5, Point2D};

/// Standard ArcFace / InsightFace 112x112 5-point reference landmarks.
///
/// Order matches [`FaceLandmarks5`]:
/// `[left_eye, right_eye, nose, left_mouth, right_mouth]` in viewer image coordinates.
pub const ARCFACE_REF_112: [[f32; 2]; 5] = [
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
];

/// A 2x3 2D affine transformation matrix:
/// ```text
/// [ a00  a01  tx ]
/// [ a10  a11  ty ]
/// ```
/// mapping a point `(x, y)` to `(a00*x + a01*y + tx, a10*x + a11*y + ty)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Affine2x3 {
    m: [[f32; 3]; 2],
}

impl Affine2x3 {
    #[inline]
    pub const fn new(m: [[f32; 3]; 2]) -> Self {
        Self { m }
    }

    #[inline]
    pub const fn identity() -> Self {
        Self {
            m: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        }
    }

    /// Returns the underlying `2x3` affine matrix entries.
    #[inline]
    pub const fn matrix(&self) -> &[[f32; 3]; 2] {
        &self.m
    }

    /// Applies this affine transformation to a 2D point.
    #[inline]
    pub fn apply(&self, p: Point2D) -> Point2D {
        Point2D::new(
            self.m[0][0] * p.x + self.m[0][1] * p.y + self.m[0][2],
            self.m[1][0] * p.x + self.m[1][1] * p.y + self.m[1][2],
        )
    }

    /// Computes the inverse 2x3 affine transformation, used for backward bilinear warping.
    pub fn invert(&self) -> Result<Self, CoreError> {
        let a = self.m[0][0];
        let b = self.m[0][1];
        let tx = self.m[0][2];
        let c = self.m[1][0];
        let d = self.m[1][1];
        let ty = self.m[1][2];

        let det = a * d - b * c;
        if det.abs() < 1e-12 {
            return Err(CoreError::SingularMatrix(det));
        }

        let inv_det = 1.0 / det;
        let ia = d * inv_det;
        let ib = -b * inv_det;
        let ic = -c * inv_det;
        let id = a * inv_det;

        let itx = -(ia * tx + ib * ty);
        let ity = -(ic * tx + id * ty);

        Ok(Self::new([[ia, ib, itx], [ic, id, ity]]))
    }

    /// Estimates the least-squares 2D similarity transform (uniform scale, rotation, translation)
    /// mapping `src` points to `dst` points using Shinji Umeyama's algorithm (IEEE TPAMI 1991).
    ///
    /// Matches `skimage.transform.SimilarityTransform.estimate` / InsightFace `estimate_norm`.
    pub fn from_umeyama(src: &[[f32; 2]], dst: &[[f32; 2]]) -> Result<Self, CoreError> {
        if src.len() != dst.len() {
            return Err(CoreError::PointCountMismatch {
                expected: src.len(),
                actual: dst.len(),
            });
        }
        let n = src.len();
        if n < 2 {
            return Err(CoreError::InsufficientPoints(n));
        }

        let n_f64 = n as f64;

        // 1. Compute centroids in f64 for numerical stability.
        let mut src_mean = Vector2::<f64>::zeros();
        let mut dst_mean = Vector2::<f64>::zeros();
        for i in 0..n {
            src_mean.x += src[i][0] as f64;
            src_mean.y += src[i][1] as f64;
            dst_mean.x += dst[i][0] as f64;
            dst_mean.y += dst[i][1] as f64;
        }
        src_mean /= n_f64;
        dst_mean /= n_f64;

        // 2. Compute source variance and 2x2 covariance matrix Sigma = (1/n) * sum(dy * dx^T).
        let mut src_var = 0.0_f64;
        let mut cov = Matrix2::<f64>::zeros();
        for i in 0..n {
            let sx = Vector2::new(src[i][0] as f64 - src_mean.x, src[i][1] as f64 - src_mean.y);
            let dy = Vector2::new(dst[i][0] as f64 - dst_mean.x, dst[i][1] as f64 - dst_mean.y);
            src_var += sx.norm_squared();
            cov += dy * sx.transpose();
        }
        src_var /= n_f64;
        cov /= n_f64;

        if src_var < 1e-12 {
            return Err(CoreError::DegeneratePoints);
        }

        // 3. SVD of covariance matrix: cov = U * diag(d) * V^T.
        let svd = cov.svd(true, true);
        let u = svd.u.ok_or(CoreError::DegeneratePoints)?;
        let v_t = svd.v_t.ok_or(CoreError::DegeneratePoints)?;
        let singular_values = svd.singular_values;

        // 4. Handle reflection per Umeyama eq. (40)-(43) to keep R in SO(2).
        let cov_det = cov.determinant();
        let mut s_diag = Vector2::new(1.0_f64, 1.0_f64);
        if cov_det < 0.0 || (cov_det == 0.0 && (u.determinant() * v_t.determinant()) < 0.0) {
            s_diag.y = -1.0;
        }

        let s_mat = Matrix2::from_diagonal(&s_diag);
        let rotation = u * s_mat * v_t;

        // 5. Uniform scale factor and translation vector.
        let scale = (singular_values.x * s_diag.x + singular_values.y * s_diag.y) / src_var;
        if !scale.is_finite() || scale.abs() < 1e-12 {
            return Err(CoreError::DegeneratePoints);
        }

        let sr = rotation * scale;
        let translation = dst_mean - sr * src_mean;

        Ok(Self::new([
            [sr[(0, 0)] as f32, sr[(0, 1)] as f32, translation.x as f32],
            [sr[(1, 0)] as f32, sr[(1, 1)] as f32, translation.y as f32],
        ]))
    }

    /// Computes the Umeyama 5-point similarity transform mapping detected landmarks
    /// to standard ArcFace `112x112` reference coordinates.
    pub fn arcface_112(landmarks: &FaceLandmarks5) -> Result<Self, CoreError> {
        let src = landmarks.to_array();
        Self::from_umeyama(&src, &ARCFACE_REF_112)
    }
}

/// Returns an L2-normalized copy of `v`.
pub fn l2_normalize(v: &[f32]) -> Result<Vec<f32>, CoreError> {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt();
    if norm < 1e-12 || !norm.is_finite() {
        return Err(CoreError::ZeroNormVector);
    }
    let inv = (1.0 / norm) as f32;
    Ok(v.iter().map(|&x| x * inv).collect())
}

/// Computes the cosine similarity between two equal-length vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> Result<f32, CoreError> {
    if a.len() != b.len() {
        return Err(CoreError::DimensionMismatch {
            left: a.len(),
            right: b.len(),
        });
    }

    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;

    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }

    let denom = (norm_a * norm_b).sqrt();
    if denom < 1e-12 || !denom.is_finite() {
        return Err(CoreError::ZeroNormVector);
    }

    Ok((dot / denom).clamp(-1.0, 1.0) as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::BoundingBox;

    #[test]
    fn umeyama_recovers_exact_similarity_transform() {
        let theta = 0.35_f32;
        let scale = 1.75_f32;
        let tx = 42.5_f32;
        let ty = -18.25_f32;

        let expected = Affine2x3::new([
            [scale * theta.cos(), -scale * theta.sin(), tx],
            [scale * theta.sin(), scale * theta.cos(), ty],
        ]);

        let src = ARCFACE_REF_112;
        let mut dst = [[0.0_f32; 2]; 5];
        for i in 0..5 {
            let p = expected.apply(Point2D::from_array(src[i]));
            dst[i] = p.to_array();
        }

        let estimated = Affine2x3::from_umeyama(&src, &dst).expect("umeyama should succeed");

        for r in 0..2 {
            for c in 0..3 {
                assert!(
                    (estimated.m[r][c] - expected.m[r][c]).abs() < 1e-4,
                    "mismatch at [{r}][{c}]: got {}, expected {}",
                    estimated.m[r][c],
                    expected.m[r][c]
                );
            }
        }
    }

    #[test]
    fn umeyama_invert_roundtrip() {
        let src = [
            [120.0, 90.0],
            [210.0, 95.0],
            [164.0, 145.0],
            [128.0, 195.0],
            [200.0, 198.0],
        ];
        let landmarks = FaceLandmarks5::from_array(src);
        let fwd = Affine2x3::arcface_112(&landmarks).expect("arcface transform");
        let inv = fwd.invert().expect("invertible");

        for p in src {
            let pt = Point2D::from_array(p);
            let warped = fwd.apply(pt);
            let recovered = inv.apply(warped);
            assert!((recovered.x - pt.x).abs() < 1e-3);
            assert!((recovered.y - pt.y).abs() < 1e-3);
        }
    }

    #[test]
    fn umeyama_rejects_degenerate_points() {
        let identical = [[10.0, 10.0]; 5];
        assert_eq!(
            Affine2x3::from_umeyama(&identical, &ARCFACE_REF_112),
            Err(CoreError::DegeneratePoints)
        );
    }

    #[test]
    fn cosine_similarity_and_l2_norm() {
        let a = vec![3.0, 4.0, 0.0];
        let b = vec![6.0, 8.0, 0.0];
        let c = vec![-4.0, 3.0, 0.0];

        let norm_a = l2_normalize(&a).unwrap();
        assert!((norm_a[0] - 0.6).abs() < 1e-6);
        assert!((norm_a[1] - 0.8).abs() < 1e-6);

        assert!((cosine_similarity(&a, &b).unwrap() - 1.0).abs() < 1e-6);
        assert!(cosine_similarity(&a, &c).unwrap().abs() < 1e-6);
    }

    #[test]
    fn bounding_box_iou() {
        let a = BoundingBox::new(0.0, 0.0, 10.0, 10.0);
        let b = BoundingBox::new(5.0, 0.0, 10.0, 10.0);
        // intersection = 5*10 = 50, union = 100 + 100 - 50 = 150
        assert!((a.iou(&b) - (50.0 / 150.0)).abs() < 1e-6);
    }
}
