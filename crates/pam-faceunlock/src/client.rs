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

use std::os::unix::net::UnixStream;
use std::time::Duration;

use faceunlock_core::{
    AuthFailureReason, AuthRequest, IpcRequest, IpcResponse, read_message, write_message,
};

use crate::config::PamModuleConfig;

/// High-level PAM outcome produced by the IPC client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PamAuthDecision {
    /// Face matched cleanly -> return `PAM_SUCCESS`.
    Allow,
    /// Fallback to the next PAM module (password) -> return `PAM_IGNORE`.
    Fallback { message: Option<&'static str> },
}

/// Decoupled client contract used by the PAM C-ABI entrypoint.
pub trait DaemonClient {
    /// Checks whether `username` currently has an enrolled face profile in `charoface`.
    ///
    /// Returns `false` if the user is not enrolled or the daemon is unreachable so PAM can
    /// skip straight to password authentication without emitting a misleading camera prompt.
    fn is_enrolled(&self, username: &str) -> bool;

    fn authenticate(&self, username: &str) -> PamAuthDecision;
}

/// Synchronous Unix Domain Socket client communicating with `charoface`.
///
/// Holds zero ML, camera, or async-runtime state so `pam_faceunlock.so` stays tiny and crash-safe.
pub struct UnixSocketDaemonClient {
    config: PamModuleConfig,
}

impl UnixSocketDaemonClient {
    pub fn new(config: PamModuleConfig) -> Self {
        Self { config }
    }
}

impl DaemonClient for UnixSocketDaemonClient {
    fn is_enrolled(&self, username: &str) -> bool {
        let Ok(mut stream) = UnixStream::connect(&self.config.socket_path) else {
            return false;
        };
        let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
        let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));

        let req = IpcRequest::CanFaceAuth {
            username: username.to_owned(),
        };
        if write_message(&mut stream, &req).is_err() {
            return false;
        }

        matches!(
            read_message::<_, IpcResponse>(&mut stream),
            Ok(IpcResponse::CanFaceAuth { allowed: true })
        )
    }

    fn authenticate(&self, username: &str) -> PamAuthDecision {
        let Ok(auth_req) =
            AuthRequest::with_policy(username, self.config.timeout_ms, self.config.policy)
        else {
            return PamAuthDecision::Fallback { message: None };
        };

        let Ok(mut stream) = UnixStream::connect(&self.config.socket_path) else {
            return PamAuthDecision::Fallback { message: None };
        };

        let read_timeout = Duration::from_millis(auth_req.timeout_ms().saturating_add(2000));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(1500)));
        let _ = stream.set_read_timeout(Some(read_timeout));

        if write_message(&mut stream, &IpcRequest::Authenticate(auth_req)).is_err() {
            return PamAuthDecision::Fallback { message: None };
        }

        match read_message::<_, IpcResponse>(&mut stream) {
            Ok(IpcResponse::AuthSuccess { .. }) => PamAuthDecision::Allow,
            Ok(IpcResponse::AuthFailed { reason }) => PamAuthDecision::Fallback {
                message: fallback_notice(&reason),
            },
            _ => PamAuthDecision::Fallback { message: None },
        }
    }
}

fn fallback_notice(reason: &AuthFailureReason) -> Option<&'static str> {
    match reason {
        AuthFailureReason::LowLight => Some("Face unlock skipped (low light); enter password."),
        AuthFailureReason::SpoofDetected => {
            Some("Face unlock rejected (liveness failed); enter password.")
        }
        AuthFailureReason::Timeout => Some("Face unlock timed out; enter password."),
        AuthFailureReason::CameraBusy => {
            Some("Face unlock skipped (camera in use); enter password.")
        }
        AuthFailureReason::UserNotEnrolled
        | AuthFailureReason::FaceAuthSuppressed
        | AuthFailureReason::Unauthorized
        | AuthFailureReason::InternalError(_) => None,
    }
}
