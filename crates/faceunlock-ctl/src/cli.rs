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

use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use faceunlock_core::{AuthPolicy, DEFAULT_SOCKET_PATH, DEFAULT_USERS_DIR};
use faceunlock_vision::LivenessPolicy;

/// System installation path for pre-trained ONNX models.
pub const SYSTEM_MODELS_DIR: &str = "/usr/share/faceunlock/models";

/// CharoFaceUnlock CLI utility for multi-angle enrollment, verification, and profile management.
#[derive(Debug, Parser)]
#[command(name = "faceunlock-ctl", version, about)]
pub struct Cli {
    /// Directory storing serialized user embedding profiles (`<username>.bin`).
    #[arg(long, global = true, default_value = DEFAULT_USERS_DIR)]
    pub data_dir: PathBuf,

    /// Directory containing ONNX models (`yunet.onnx`, `minifasnet_*.onnx`, `mobilefacenet.onnx`, `facemesh.onnx`).
    #[arg(long, global = true)]
    pub models_dir: Option<PathBuf>,

    /// V4L2 camera device path.
    #[arg(long, global = true, default_value = "/dev/video0")]
    pub device: PathBuf,

    /// Unix Domain Socket path for communicating with `charoface`.
    #[arg(long, global = true, default_value = DEFAULT_SOCKET_PATH)]
    pub socket: PathBuf,

    #[command(subcommand)]
    pub command: Command,
}

impl Cli {
    /// Resolves the ONNX models directory: explicit `--models-dir`, local `./models` if present,
    /// or `/usr/share/faceunlock/models`.
    pub fn resolved_models_dir(&self) -> PathBuf {
        if let Some(ref dir) = self.models_dir {
            return dir.clone();
        }
        let local = PathBuf::from("models");
        if local.join("yunet.onnx").exists() {
            local
        } else {
            PathBuf::from(SYSTEM_MODELS_DIR)
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum PolicyArg {
    /// Passive MiniFASNet texture/context check only (hands-free).
    Passive,
    /// Hardened eye-point EAR blink check only (photo-proof).
    Blink,
    /// Both MiniFASNet passive check AND hardened blink check.
    PassiveAndBlink,
}

impl From<PolicyArg> for LivenessPolicy {
    fn from(value: PolicyArg) -> Self {
        match value {
            PolicyArg::Passive => LivenessPolicy::Passive,
            PolicyArg::Blink => LivenessPolicy::Blink,
            PolicyArg::PassiveAndBlink => LivenessPolicy::PassiveAndBlink,
        }
    }
}

impl From<PolicyArg> for AuthPolicy {
    fn from(value: PolicyArg) -> Self {
        match value {
            PolicyArg::Passive => AuthPolicy::Passive,
            PolicyArg::Blink => AuthPolicy::Blink,
            PolicyArg::PassiveAndBlink => AuthPolicy::PassiveAndBlink,
        }
    }
}

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Enroll a user's face across 5 angles (auto-detects glasses and chains removal -> standard).
    Enroll {
        /// Linux username to enroll.
        username: String,

        /// Explicitly enroll only the 'with glasses' appearance and merge into the user's profile.
        #[arg(long)]
        glasses: bool,

        /// Explicitly enroll only the standard (no-glasses) appearance without auto-detect chaining.
        #[arg(long)]
        no_prompt: bool,

        /// Embeddings captured per pose (default: 3, yielding 15 total per pass).
        #[arg(long, default_value_t = 3)]
        frames_per_pose: usize,

        /// Maximum enrollment duration in seconds before timing out.
        #[arg(long, default_value_t = 120)]
        timeout_secs: u64,

        /// Skip MiniFASNet passive liveness check during State 0 framing (blink remains mandatory).
        #[arg(long)]
        no_passive_liveness: bool,
    },

    /// Test live authentication against an enrolled user's profile.
    Verify {
        /// Enrolled username to verify against.
        username: String,

        /// Anti-spoofing policy (`passive-and-blink`, `blink`, or `passive`).
        #[arg(long, value_enum, default_value_t = PolicyArg::PassiveAndBlink)]
        policy: PolicyArg,

        /// Minimum cosine similarity threshold for a match (default: 0.72).
        #[arg(long, default_value_t = 0.72)]
        threshold: f32,

        /// Authentication timeout in milliseconds (default: 5000).
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
    },

    /// List all enrolled users and their embedding counts.
    List,

    /// Remove an enrolled user's profile (or only their glasses appearance) from disk.
    Remove {
        /// Enrolled username to remove.
        username: String,

        /// Remove only the 'with glasses' appearance, keeping standard embeddings.
        #[arg(long)]
        glasses: bool,
    },

    /// Ping the running `charoface` daemon over its Unix Domain Socket.
    Ping,

    /// Mint a single-use enrollment commit token from `charoface` (root-only, used by `charoface-gui`).
    AuthorizeEnroll {
        /// Linux username being enrolled.
        username: String,
    },

    /// Import a serialized appearance batch captured by `charoface-gui` into the user's profile.
    ImportAppearance {
        /// Linux username to update.
        username: String,

        /// Path to the serialized `EnrolledEmbedding` batch file.
        #[arg(long)]
        from: PathBuf,

        /// Store imported vectors under the 'with glasses' appearance instead of standard.
        #[arg(long)]
        glasses: bool,

        /// Replace the entire stored profile (clearing any previously enrolled appearances).
        #[arg(long)]
        replace: bool,
    },

    /// Request live authentication from the running `charoface` daemon over IPC.
    Auth {
        /// Enrolled username to authenticate.
        username: String,

        /// Optional per-request liveness override (`blink`, `passive`, or `passive-and-blink`).
        #[arg(long, value_enum)]
        policy: Option<PolicyArg>,

        /// Timeout in milliseconds passed to `charoface` (default: 5000).
        #[arg(long, default_value_t = 5000)]
        timeout_ms: u64,
    },
}
