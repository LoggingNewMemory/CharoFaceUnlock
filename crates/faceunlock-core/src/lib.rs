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

pub mod embedding;
pub mod error;
pub mod geometry;
pub mod ipc;
pub mod landmarks;
pub mod math;
pub mod profile;

pub use embedding::{EMBEDDING_DIM, Embedding};
pub use error::CoreError;
pub use geometry::{BoundingBox, FaceDetection, FaceLandmarks5, Point2D};
pub use ipc::{
    AuthFailureReason, AuthPolicy, AuthRequest, DEFAULT_SOCKET_PATH, IpcRequest, IpcResponse,
    LowLightAssistMode, MAX_AUTH_TIMEOUT_MS, MAX_IPC_MESSAGE_BYTES, decode_payload, encode_frame,
    read_message, write_message,
};
pub use landmarks::{FACEMESH_LANDMARK_COUNT, FaceMesh468, HeadPose, PoseTarget};
pub use math::{ARCFACE_REF_112, Affine2x3, cosine_similarity, l2_normalize};
pub use profile::{
    Appearance, BinaryFileProfileStore, DEFAULT_USERS_DIR, EnrolledEmbedding, ProfileStore,
    UserProfile, decode_enrolled_batch, encode_enrolled_batch, validate_username,
};
