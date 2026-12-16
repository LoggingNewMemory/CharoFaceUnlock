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

use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq)]
pub enum CoreError {
    #[error("point count mismatch: expected {expected}, got {actual}")]
    PointCountMismatch { expected: usize, actual: usize },

    #[error("at least 2 points are required to estimate a 2D similarity transform, got {0}")]
    InsufficientPoints(usize),

    #[error("degenerate source points: variance is near zero")]
    DegeneratePoints,

    #[error("affine matrix is singular and cannot be inverted (det = {0})")]
    SingularMatrix(f32),

    #[error("vector dimension mismatch: {left} vs {right}")]
    DimensionMismatch { left: usize, right: usize },

    #[error("cannot normalize or compare a zero-norm vector")]
    ZeroNormVector,

    #[error(
        "invalid username '{0}': must be 1..=64 ASCII alphanumeric, '_', '-', or '.' characters"
    )]
    InvalidUsername(String),

    #[error("cannot create a user profile with zero embeddings")]
    EmptyProfile,

    #[error("profile I/O error: {0}")]
    ProfileIo(String),

    #[error("profile serialization error: {0}")]
    ProfileSerialization(String),

    #[error("IPC message exceeds maximum size ({size} > {max} bytes)")]
    IpcMessageTooLarge { size: usize, max: usize },

    #[error("IPC I/O error: {0}")]
    IpcIo(String),

    #[error("IPC protocol serialization error: {0}")]
    IpcSerialization(String),
}
