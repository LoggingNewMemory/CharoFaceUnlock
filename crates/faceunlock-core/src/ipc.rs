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

use std::io::{Read, Write};

use serde::{Deserialize, Serialize, de::DeserializeOwned};

use crate::error::CoreError;
use crate::profile::{EnrolledEmbedding, validate_username};

/// Default Unix Domain Socket path managed by `charoface` (via systemd `RuntimeDirectory=charoface`).
pub const DEFAULT_SOCKET_PATH: &str = "/run/charoface/charoface.sock";

/// Strict upper bound on IPC message payload size (256 KiB) to prevent memory exhaustion
/// while comfortably fitting multi-pose + glasses enrollment batches.
pub const MAX_IPC_MESSAGE_BYTES: usize = 256 * 1024;

/// Maximum authentication timeout accepted from a client (30 seconds).
pub const MAX_AUTH_TIMEOUT_MS: u64 = 30_000;

/// User-selectable low-light screen fill & brightness boost mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum LowLightAssistMode {
    /// Never boost screen brightness or show warm screen fill.
    Off,
    /// Automatically apply warm cream (`#FFF4E0`) screen fill + smooth brightness ramp-up
    /// in dim/dark rooms, restoring immediately after auth finishes.
    #[default]
    Auto,
    /// Smoothly ramp display backlight brightness only (no warm screen-fill overlay).
    BrightnessOnly,
}

impl LowLightAssistMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Auto => "auto",
            Self::BrightnessOnly => "brightness-only",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" => Some(Self::Off),
            "auto" => Some(Self::Auto),
            "brightness-only" | "brightness_only" | "brightness" => Some(Self::BrightnessOnly),
            _ => None,
        }
    }
}

/// Liveness policy selectable per authentication request (or as daemon default).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthPolicy {
    /// Passive MiniFASNet anti-spoofing only (hands-free, no blink required).
    Passive,
    /// Hardened eye-point EAR blink check only (blocks static photos).
    Blink,
    /// Both passive MiniFASNet AND hardened blink check.
    PassiveAndBlink,
}

/// Request payload sent by `pam_faceunlock.so` or `faceunlock-ctl` to authenticate a user.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthRequest {
    username: String,
    timeout_ms: u64,
    policy: Option<AuthPolicy>,
}

impl AuthRequest {
    /// Constructs a validated [`AuthRequest`], clamping `timeout_ms` into `[500, 30_000]`.
    pub fn new(username: impl Into<String>, timeout_ms: u64) -> Result<Self, CoreError> {
        Self::with_policy(username, timeout_ms, None)
    }

    /// Constructs a validated [`AuthRequest`] with an optional per-request [`AuthPolicy`] override.
    pub fn with_policy(
        username: impl Into<String>,
        timeout_ms: u64,
        policy: Option<AuthPolicy>,
    ) -> Result<Self, CoreError> {
        let username = username.into();
        validate_username(&username)?;
        Ok(Self {
            username,
            timeout_ms: timeout_ms.clamp(500, MAX_AUTH_TIMEOUT_MS),
            policy,
        })
    }

    #[inline]
    pub fn username(&self) -> &str {
        &self.username
    }

    #[inline]
    pub fn timeout_ms(&self) -> u64 {
        self.timeout_ms
    }

    #[inline]
    pub fn policy(&self) -> Option<AuthPolicy> {
        self.policy
    }
}

/// Top-level IPC request envelope sent over the Unix Domain Socket.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum IpcRequest {
    Ping,
    Authenticate(AuthRequest),
    /// Queries non-sensitive enrollment metadata for `username` (enforced via `SO_PEERCRED`).
    ProfileInfo {
        username: String,
    },
    /// Checks whether PAM face unlock should be attempted for `username` (enrolled AND not
    /// currently suppressed for password-only security actions).
    CanFaceAuth {
        username: String,
    },
    /// Temporarily forces password-only authentication for `username` (e.g., while deleting
    /// or re-enrolling face data). `duration_secs == 0` clears suppression immediately.
    SuppressFaceAuth {
        username: String,
        duration_secs: u64,
    },
    /// Root-only request (invoked via password-authenticated `pkexec faceunlock-ctl authorize-enroll`)
    /// that mints a single-use, short-lived enrollment commit token bound to `username`.
    IssueEnrollToken {
        username: String,
    },
    /// Commits newly enrolled face embeddings using a single-use root-issued token so the user
    /// only enters their password once (when clicking Set Up / Re-enroll Face).
    CommitEnrollment {
        username: String,
        token: [u8; 32],
        entries: Vec<EnrolledEmbedding>,
        replace_all: bool,
    },
    /// Queries the active [`LowLightAssistMode`] and live assist state from `charoface`.
    GetLowLightConfig,
    /// Persists and applies a new [`LowLightAssistMode`] on `charoface`.
    SetLowLightMode {
        mode: LowLightAssistMode,
    },
}

/// Reason why an authentication attempt did not succeed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthFailureReason {
    /// Peer UID is not permitted to invoke this daemon endpoint (`SO_PEERCRED` check failed).
    Unauthorized,
    /// User has no enrolled face profile on disk.
    UserNotEnrolled,
    /// Face unlock is temporarily suppressed for a password-only security action.
    FaceAuthSuppressed,
    /// Ambient luminance was too dark for reliable 2D RGB recognition.
    LowLight,
    /// Passive anti-spoofing rejected the presented face.
    SpoofDetected,
    /// Timed out before a verified face matched within the cosine similarity threshold.
    Timeout,
    /// Unexpected internal error inside the daemon.
    InternalError(String),
    /// Camera device is exclusively held by another application (non-PipeWire V4L2).
    CameraBusy,
}

/// Top-level IPC response envelope returned by `charoface`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum IpcResponse {
    Pong {
        version: String,
    },
    Ack,
    EnrollToken {
        token: [u8; 32],
    },
    CanFaceAuth {
        allowed: bool,
    },
    /// Active low-light assist configuration and live screen-fill state.
    LowLightConfig {
        mode: LowLightAssistMode,
        assist_active: bool,
        assist_intensity: f32,
    },
    AuthSuccess {
        username: String,
        similarity: f32,
        elapsed_ms: u64,
    },
    AuthFailed {
        reason: AuthFailureReason,
    },
    /// Non-sensitive profile metadata returned for [`IpcRequest::ProfileInfo`].
    ProfileInfo {
        username: String,
        enrolled: bool,
        standard_vectors: usize,
        glasses_vectors: usize,
        total_vectors: usize,
        created_unix_secs: Option<u64>,
    },
}

impl IpcResponse {
    #[inline]
    pub fn is_auth_success(&self) -> bool {
        matches!(self, Self::AuthSuccess { .. })
    }
}

/// Serializes `msg` into a length-prefixed (`u32` big-endian) binary frame.
pub fn encode_frame<T: Serialize>(msg: &T) -> Result<Vec<u8>, CoreError> {
    let payload =
        bincode::serialize(msg).map_err(|e| CoreError::IpcSerialization(e.to_string()))?;
    if payload.len() > MAX_IPC_MESSAGE_BYTES {
        return Err(CoreError::IpcMessageTooLarge {
            size: payload.len(),
            max: MAX_IPC_MESSAGE_BYTES,
        });
    }
    let len = payload.len() as u32;
    let mut frame = Vec::with_capacity(4 + payload.len());
    frame.extend_from_slice(&len.to_be_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Deserializes a message payload (without the 4-byte length prefix).
pub fn decode_payload<T: DeserializeOwned>(payload: &[u8]) -> Result<T, CoreError> {
    if payload.len() > MAX_IPC_MESSAGE_BYTES {
        return Err(CoreError::IpcMessageTooLarge {
            size: payload.len(),
            max: MAX_IPC_MESSAGE_BYTES,
        });
    }
    bincode::deserialize(payload).map_err(|e| CoreError::IpcSerialization(e.to_string()))
}

/// Synchronously writes a length-prefixed IPC message to any [`Write`] stream (used by PAM and CLI).
pub fn write_message<W: Write, T: Serialize>(writer: &mut W, msg: &T) -> Result<(), CoreError> {
    let frame = encode_frame(msg)?;
    writer
        .write_all(&frame)
        .and_then(|()| writer.flush())
        .map_err(|e| CoreError::IpcIo(e.to_string()))
}

/// Synchronously reads a length-prefixed IPC message from any [`Read`] stream (used by PAM and CLI).
pub fn read_message<R: Read, T: DeserializeOwned>(reader: &mut R) -> Result<T, CoreError> {
    let mut len_buf = [0u8; 4];
    reader
        .read_exact(&mut len_buf)
        .map_err(|e| CoreError::IpcIo(e.to_string()))?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_IPC_MESSAGE_BYTES {
        return Err(CoreError::IpcMessageTooLarge {
            size: len,
            max: MAX_IPC_MESSAGE_BYTES,
        });
    }
    let mut payload = vec![0u8; len];
    reader
        .read_exact(&mut payload)
        .map_err(|e| CoreError::IpcIo(e.to_string()))?;
    decode_payload(&payload)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    #[test]
    fn ipc_request_and_response_roundtrip() {
        let req = IpcRequest::Authenticate(AuthRequest::new("yamada", 3000).unwrap());
        let mut buf = Vec::new();
        write_message(&mut buf, &req).unwrap();

        let mut cursor = Cursor::new(buf);
        let decoded: IpcRequest = read_message(&mut cursor).unwrap();
        assert_eq!(decoded, req);

        let resp = IpcResponse::AuthSuccess {
            username: "yamada".into(),
            similarity: 0.91,
            elapsed_ms: 420,
        };
        let mut resp_buf = Vec::new();
        write_message(&mut resp_buf, &resp).unwrap();
        let decoded_resp: IpcResponse = read_message(&mut Cursor::new(resp_buf)).unwrap();
        assert_eq!(decoded_resp, resp);
        assert!(decoded_resp.is_auth_success());
    }

    #[test]
    fn auth_request_clamps_timeout_and_rejects_bad_username() {
        assert!(AuthRequest::new("../etc/passwd", 3000).is_err());
        let clamped_low = AuthRequest::new("yamada", 10).unwrap();
        assert_eq!(clamped_low.timeout_ms(), 500);
        let clamped_high = AuthRequest::new("yamada", 999_999).unwrap();
        assert_eq!(clamped_high.timeout_ms(), MAX_AUTH_TIMEOUT_MS);
    }

    #[test]
    fn read_message_rejects_oversized_length_prefix() {
        let fake_len = ((MAX_IPC_MESSAGE_BYTES + 1) as u32).to_be_bytes();
        let mut cursor = Cursor::new(fake_len.to_vec());
        let err = read_message::<_, IpcRequest>(&mut cursor).unwrap_err();
        assert!(matches!(err, CoreError::IpcMessageTooLarge { .. }));
    }
}
