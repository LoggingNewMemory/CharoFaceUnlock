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

pub mod authenticator;
pub mod config;
pub mod low_light;
pub mod peer_cred;
pub mod prewarm;
pub mod profile_cache;
pub mod server;

pub use authenticator::{Authenticator, VisionAuthConfig, VisionAuthenticator};
pub use config::DaemonCli;
pub use low_light::{
    DIM_LIGHT_GAMMA, LowLightAssistGuard, LowLightManager, LumaTier, NORMAL_LUMA_THRESHOLD,
    PITCH_BLACK_LUMA_THRESHOLD, POST_ASSIST_MIN_LUMA,
};
pub use peer_cred::PeerAuthPolicy;
pub use prewarm::{CameraPrewarmer, DEFAULT_PREWARM_TTL, spawn_dbus_prewarmer};
pub use profile_cache::ProfileCache;
pub use server::DaemonServer;
