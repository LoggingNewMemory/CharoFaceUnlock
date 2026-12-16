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

use std::path::Path;
use std::sync::OnceLock;

use ort::environment::Environment;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;

use crate::error::VisionError;

static ORT_ENV: OnceLock<Environment> = OnceLock::new();

/// Graph optimization level for ONNX Runtime sessions, decoupled from `ort` types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptimizationLevel {
    Disable,
    Basic,
    Extended,
    /// Layout & extended fusions (`ORT_ENABLE_LAYOUT` / `Level3`, recommended default).
    #[default]
    Layout,
    All,
}

impl From<OptimizationLevel> for GraphOptimizationLevel {
    fn from(level: OptimizationLevel) -> Self {
        match level {
            OptimizationLevel::Disable => GraphOptimizationLevel::Disable,
            OptimizationLevel::Basic => GraphOptimizationLevel::Level1,
            OptimizationLevel::Extended => GraphOptimizationLevel::Level2,
            OptimizationLevel::Layout => GraphOptimizationLevel::Level3,
            OptimizationLevel::All => GraphOptimizationLevel::All,
        }
    }
}

/// Execution configuration for ONNX Runtime sessions.
///
/// Defaults to CPU execution with `intra_op_num_threads = 4` and `Layout` (`Level3`)
/// graph optimizations to leverage AVX2/AVX-512 SIMD without discrete GPU wake-up lag.
#[derive(Debug, Clone)]
pub struct InferenceConfig {
    /// Number of threads for intra-op parallelism (recommended: 2..=4).
    pub intra_threads: usize,
    /// Number of threads for inter-op parallelism.
    pub inter_threads: usize,
    /// ONNX Runtime graph optimization level.
    pub optimization_level: OptimizationLevel,
}

impl Default for InferenceConfig {
    fn default() -> Self {
        Self {
            intra_threads: 4,
            inter_threads: 1,
            optimization_level: OptimizationLevel::Layout,
        }
    }
}

/// Returns the shared process-global ONNX Runtime [`Environment`], initializing it once.
pub(crate) fn shared_environment() -> Result<&'static Environment, VisionError> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env);
    }
    let env = ort::init().with_name("faceunlock").build()?;
    let _ = ORT_ENV.set(env);
    Ok(ORT_ENV
        .get()
        .expect("ORT_ENV initialized immediately above"))
}

/// Builds a configured ONNX Runtime [`Session`] from an `.onnx` model file.
pub(crate) fn build_session_from_file(
    model_path: impl AsRef<Path>,
    config: &InferenceConfig,
) -> Result<Session, VisionError> {
    let env = shared_environment()?;
    let path = model_path.as_ref();

    let mut builder = Session::builder(env)?
        .with_optimization_level(config.optimization_level.into())
        .map_err(|e| VisionError::ModelIo(format!("failed to set optimization level: {e}")))?
        .with_intra_threads(config.intra_threads)
        .map_err(|e| VisionError::ModelIo(format!("failed to set intra threads: {e}")))?
        .with_inter_threads(config.inter_threads)
        .map_err(|e| VisionError::ModelIo(format!("failed to set inter threads: {e}")))?;

    builder.commit_from_file(path).map_err(|e| {
        VisionError::ModelIo(format!(
            "failed to load ONNX model '{}': {e}",
            path.display()
        ))
    })
}
