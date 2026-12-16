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

pub mod align;
pub mod camera;
pub mod error;
pub mod frame;
pub mod runtime;
pub mod traits;
pub mod yunet;

pub use align::{ARCFACE_IMAGE_SIZE, align_face_112, warp_affine_bilinear};
pub use camera::{CameraConfig, V4lCamera};
pub use error::VisionError;
pub use frame::Frame;
pub use runtime::{InferenceConfig, OptimizationLevel};
pub use traits::{FaceDetector, FrameSource};
pub use yunet::{YuNetConfig, YuNetDetector};
