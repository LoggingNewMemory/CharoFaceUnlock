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

use clap::{Parser, ValueEnum};
use faceunlock_core::{DEFAULT_SOCKET_PATH, DEFAULT_USERS_DIR};
use faceunlock_vision::LivenessPolicy;

/// Default system path for ONNX models.
pub const SYSTEM_MODELS_DIR: &str = "/usr/share/faceunlock/models";

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum PolicyArg {
    Passive,
    Blink,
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

/// CharoFaceUnlock background authentication daemon.
#[derive(Debug, Clone, Parser)]
#[command(name = "charoface", version, about)]
pub struct DaemonCli {
    /// Unix Domain Socket path to listen on.
    #[arg(long, default_value = DEFAULT_SOCKET_PATH)]
    pub socket: PathBuf,

    /// Directory storing enrolled user profiles (`<username>.bin`).
    #[arg(long, default_value = DEFAULT_USERS_DIR)]
    pub data_dir: PathBuf,

    /// Directory containing ONNX models (`yunet.onnx`, `minifasnet_*.onnx`, `mobilefacenet.onnx`, `eye_state.onnx`).
    #[arg(long)]
    pub models_dir: Option<PathBuf>,

    /// V4L2 webcam device path.
    #[arg(long, default_value = "/dev/video0")]
    pub device: PathBuf,

    /// Liveness policy (`passive-and-blink`, `blink`, or `passive`).
    #[arg(long, value_enum, default_value_t = PolicyArg::PassiveAndBlink)]
    pub policy: PolicyArg,

    /// Minimum cosine similarity threshold for authentication match (default: 0.72).
    #[arg(long, default_value_t = 0.72)]
    pub match_threshold: f32,

    /// Minimum MiniFASNet ensemble `Real` probability when passive liveness is active (default: 0.90).
    #[arg(long, default_value_t = 0.90)]
    pub liveness_threshold: f32,

    /// Passing frames required inside the 5-frame sliding window before unlocking (default: 3).
    #[arg(long, default_value_t = 3)]
    pub consensus_frames: usize,

    /// Consecutive frames evaluated by the YuNet 5-landmark non-rigid 3D parallax check (~120 ms, default: 4).
    #[arg(long, default_value_t = 4)]
    pub parallax_frames: usize,

    /// Hard minimum post-assist BT.601 luminance floor before aborting as low light (default: 22.0).
    #[arg(long, default_value_t = 22.0)]
    pub min_luminance: f32,

    /// Disable D-Bus (`org.freedesktop.login1`) camera pre-warming on screen lock/wake.
    #[arg(long)]
    pub no_prewarm: bool,

    /// Restrict IPC strictly to root peers (`uid == 0`); note this blocks unprivileged `kscreenlocker_greet`.
    #[arg(long)]
    pub root_only: bool,

    /// Allow any local Unix socket peer to authenticate any user (development/testing only).
    #[arg(long)]
    pub allow_non_root: bool,
}

impl DaemonCli {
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
