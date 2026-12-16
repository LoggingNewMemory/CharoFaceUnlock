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
use crate::math::Affine2x3;
use serde::{Deserialize, Serialize};

/// A 2D point in pixel coordinates `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point2D {
    pub x: f32,
    pub y: f32,
}

impl Point2D {
    #[inline]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 2] {
        [self.x, self.y]
    }

    #[inline]
    pub const fn from_array(p: [f32; 2]) -> Self {
        Self { x: p[0], y: p[1] }
    }

    #[inline]
    pub fn distance(self, other: Self) -> f32 {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        (dx * dx + dy * dy).sqrt()
    }
}

/// Axis-aligned bounding box in pixel coordinates with top-left `(x, y)` and `(width, height)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BoundingBox {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl BoundingBox {
    #[inline]
    pub const fn new(x: f32, y: f32, width: f32, height: f32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    #[inline]
    pub fn x2(&self) -> f32 {
        self.x + self.width
    }

    #[inline]
    pub fn y2(&self) -> f32 {
        self.y + self.height
    }

    #[inline]
    pub fn area(&self) -> f32 {
        self.width.max(0.0) * self.height.max(0.0)
    }

    #[inline]
    pub fn center(&self) -> Point2D {
        Point2D::new(self.x + self.width * 0.5, self.y + self.height * 0.5)
    }

    /// Intersection-over-Union (IoU) between two bounding boxes.
    pub fn iou(&self, other: &Self) -> f32 {
        let inter_x1 = self.x.max(other.x);
        let inter_y1 = self.y.max(other.y);
        let inter_x2 = self.x2().min(other.x2());
        let inter_y2 = self.y2().min(other.y2());

        let inter_w = (inter_x2 - inter_x1).max(0.0);
        let inter_h = (inter_y2 - inter_y1).max(0.0);
        let inter_area = inter_w * inter_h;

        let union_area = self.area() + other.area() - inter_area;
        if union_area <= 0.0 {
            0.0
        } else {
            inter_area / union_area
        }
    }

    /// Clamps the bounding box to image bounds `[0, img_w] x [0, img_h]`.
    pub fn clamp(&self, img_w: f32, img_h: f32) -> Self {
        let x1 = self.x.clamp(0.0, img_w);
        let y1 = self.y.clamp(0.0, img_h);
        let x2 = self.x2().clamp(0.0, img_w);
        let y2 = self.y2().clamp(0.0, img_h);
        Self::new(x1, y1, (x2 - x1).max(0.0), (y2 - y1).max(0.0))
    }
}

/// Five canonical facial landmarks in **image coordinate order** (matching YuNet and ArcFace):
/// - `left_eye`: viewer's left (subject's right eye, smaller X)
/// - `right_eye`: viewer's right (subject's left eye, larger X)
/// - `nose`: nose tip
/// - `left_mouth`: viewer's left mouth corner (smaller X)
/// - `right_mouth`: viewer's right mouth corner (larger X)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceLandmarks5 {
    pub left_eye: Point2D,
    pub right_eye: Point2D,
    pub nose: Point2D,
    pub left_mouth: Point2D,
    pub right_mouth: Point2D,
}

impl FaceLandmarks5 {
    #[inline]
    pub const fn to_array(&self) -> [[f32; 2]; 5] {
        [
            self.left_eye.to_array(),
            self.right_eye.to_array(),
            self.nose.to_array(),
            self.left_mouth.to_array(),
            self.right_mouth.to_array(),
        ]
    }

    #[inline]
    pub const fn from_array(pts: [[f32; 2]; 5]) -> Self {
        Self {
            left_eye: Point2D::from_array(pts[0]),
            right_eye: Point2D::from_array(pts[1]),
            nose: Point2D::from_array(pts[2]),
            left_mouth: Point2D::from_array(pts[3]),
            right_mouth: Point2D::from_array(pts[4]),
        }
    }
}

/// A single detected face with bounding box, 5 landmarks, and confidence score.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FaceDetection {
    pub bbox: BoundingBox,
    pub landmarks: FaceLandmarks5,
    pub score: f32,
}

impl FaceDetection {
    /// Computes the Umeyama 5-point similarity transform mapping this face's landmarks
    /// to the canonical ArcFace `112x112` reference frame.
    pub fn alignment_transform_112(&self) -> Result<Affine2x3, CoreError> {
        Affine2x3::arcface_112(&self.landmarks)
    }
}
