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

use crate::error::CoreError;
use crate::geometry::Point2D;

/// Number of 3D facial keypoints in MediaPipe Face Mesh (468 points).
pub const FACEMESH_LANDMARK_COUNT: usize = 468;

// MediaPipe FaceMesh 468-point eye contour indices:
//   Left eye (viewer's left):   33(L), 160(top-L), 159(top-mid), 158(top-R), 133(R), 153(bot-R), 145(bot-mid), 144(bot-L)
//   Right eye (viewer's right): 362(L), 385(top-L), 386(top-mid), 387(top-R), 263(R), 373(bot-R), 374(bot-mid), 380(bot-L)
const MP_LEFT_EYE_IDX: [usize; 8] = [33, 160, 159, 158, 133, 153, 145, 144];
const MP_RIGHT_EYE_IDX: [usize; 8] = [362, 385, 386, 387, 263, 373, 374, 380];
const MP_NOSE_TIP_IDX: usize = 1;

/// Encapsulated 468-point MediaPipe Face Mesh landmarks in image pixel coordinates
/// (with relative `z` depth per landmark).
#[derive(Debug, Clone, PartialEq)]
pub struct FaceMesh468 {
    points: Vec<Point2D>,
    depths: Vec<f32>,
}

impl FaceMesh468 {
    /// Constructs [`FaceMesh468`] from a flat `[x0, y0, z0, x1, y1, z1, ...]` slice of length `1404`
    /// (or at least `468 * 3` for 478-point Face Landmarker outputs, taking the first 468 mesh points).
    pub fn from_flat_xyz(xyz: &[f32]) -> Result<Self, CoreError> {
        let min_len = FACEMESH_LANDMARK_COUNT * 3;
        if xyz.len() < min_len || !xyz.len().is_multiple_of(3) {
            return Err(CoreError::PointCountMismatch {
                expected: min_len,
                actual: xyz.len(),
            });
        }
        let mut points = Vec::with_capacity(FACEMESH_LANDMARK_COUNT);
        let mut depths = Vec::with_capacity(FACEMESH_LANDMARK_COUNT);
        for i in 0..FACEMESH_LANDMARK_COUNT {
            let x = xyz[3 * i];
            let y = xyz[3 * i + 1];
            let z = xyz[3 * i + 2];
            if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                return Err(CoreError::DegeneratePoints);
            }
            points.push(Point2D::new(x, y));
            depths.push(z);
        }
        Ok(Self { points, depths })
    }

    #[inline]
    pub fn point(&self, index: usize) -> Option<Point2D> {
        self.points.get(index).copied()
    }

    #[inline]
    pub fn depth(&self, index: usize) -> Option<f32> {
        self.depths.get(index).copied()
    }

    #[inline]
    pub fn as_slice(&self) -> &[Point2D] {
        &self.points
    }

    /// Returns the nose tip pixel coordinate (`p1`).
    #[inline]
    pub fn nose_tip(&self) -> Point2D {
        self.points[MP_NOSE_TIP_IDX]
    }

    /// Computes the 8-point MediaPipe Eye Aspect Ratio (EAR) for the viewer's left eye.
    pub fn left_eye_aspect_ratio(&self) -> f32 {
        compute_8pt_ear(&self.points, MP_LEFT_EYE_IDX)
    }

    /// Computes the 8-point MediaPipe Eye Aspect Ratio (EAR) for the viewer's right eye.
    pub fn right_eye_aspect_ratio(&self) -> f32 {
        compute_8pt_ear(&self.points, MP_RIGHT_EYE_IDX)
    }

    /// Computes the mean Eye Aspect Ratio (EAR) across both eyes.
    pub fn average_ear(&self) -> f32 {
        0.5 * (self.left_eye_aspect_ratio() + self.right_eye_aspect_ratio())
    }
}

fn compute_8pt_ear(points: &[Point2D], idx: [usize; 8]) -> f32 {
    let left_corner = points[idx[0]];
    let top_left = points[idx[1]];
    let top_mid = points[idx[2]];
    let top_right = points[idx[3]];
    let right_corner = points[idx[4]];
    let bot_right = points[idx[5]];
    let bot_mid = points[idx[6]];
    let bot_left = points[idx[7]];

    let horiz = left_corner.distance(right_corner);
    if horiz <= 1e-6 {
        return 0.0;
    }
    let v1 = top_left.distance(bot_left);
    let v2 = top_mid.distance(bot_mid);
    let v3 = top_right.distance(bot_right);
    (v1 + v2 + v3) / (3.0 * horiz)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_mesh(vertical_opening: f32) -> FaceMesh468 {
        let mut xyz = vec![0.0_f32; FACEMESH_LANDMARK_COUNT * 3];
        let mut set = |idx: usize, x: f32, y: f32| {
            xyz[3 * idx] = x;
            xyz[3 * idx + 1] = y;
        };

        // Left eye: width = 20.0
        set(33, 10.0, 50.0);
        set(160, 16.0, 50.0 - vertical_opening * 0.5);
        set(159, 20.0, 50.0 - vertical_opening * 0.5);
        set(158, 24.0, 50.0 - vertical_opening * 0.5);
        set(133, 30.0, 50.0);
        set(153, 24.0, 50.0 + vertical_opening * 0.5);
        set(145, 20.0, 50.0 + vertical_opening * 0.5);
        set(144, 16.0, 50.0 + vertical_opening * 0.5);

        // Right eye: width = 20.0
        set(362, 60.0, 50.0);
        set(385, 66.0, 50.0 - vertical_opening * 0.5);
        set(386, 70.0, 50.0 - vertical_opening * 0.5);
        set(387, 74.0, 50.0 - vertical_opening * 0.5);
        set(263, 80.0, 50.0);
        set(373, 74.0, 50.0 + vertical_opening * 0.5);
        set(374, 70.0, 50.0 + vertical_opening * 0.5);
        set(380, 66.0, 50.0 + vertical_opening * 0.5);

        set(1, 45.0, 80.0);
        FaceMesh468::from_flat_xyz(&xyz).unwrap()
    }

    #[test]
    fn ear_distinguishes_open_and_closed_eyes() {
        let open = synthetic_mesh(6.0); // 6 / 20 = 0.30
        let closed = synthetic_mesh(2.0); // 2 / 20 = 0.10

        assert!((open.average_ear() - 0.30).abs() < 1e-5);
        assert!((closed.average_ear() - 0.10).abs() < 1e-5);
        assert_eq!(open.nose_tip(), Point2D::new(45.0, 80.0));
    }
}
