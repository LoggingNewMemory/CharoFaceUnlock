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

use crate::error::VisionError;
use crate::frame::Frame;

/// Abstraction over any live or synthetic RGB frame producer (e.g., V4L2 webcam, mock source).
pub trait FrameSource {
    /// Captures and returns the next RGB [`Frame`].
    fn capture_frame(&mut self) -> Result<Frame, VisionError>;

    /// Returns the active capture `(width, height)` in pixels.
    fn resolution(&self) -> (u32, u32);
}

/// Abstraction over any 5-landmark face detector (e.g., YuNet ONNX, mock detector).
pub trait FaceDetector {
    /// Detects all faces in `frame`, sorted by confidence descending.
    fn detect(&mut self, frame: &Frame) -> Result<Vec<FaceDetection>, VisionError>;

    /// Detects faces and returns the largest face by bounding-box area, if any.
    fn detect_largest(&mut self, frame: &Frame) -> Result<Option<FaceDetection>, VisionError> {
        let detections = self.detect(frame)?;
        Ok(detections.into_iter().max_by(|a, b| {
            a.bbox
                .area()
                .partial_cmp(&b.bbox.area())
                .unwrap_or(std::cmp::Ordering::Equal)
        }))
    }
}
