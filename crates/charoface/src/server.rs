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

use std::collections::HashMap;
use std::fs::{self, File};
use std::future::Future;
use std::io::{self, Read};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use faceunlock_core::{
    AuthFailureReason, CoreError, IpcRequest, IpcResponse, MAX_IPC_MESSAGE_BYTES, decode_payload,
    encode_frame,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{UnixListener, UnixStream};
use tracing::{debug, info, warn};

use crate::authenticator::Authenticator;
use crate::peer_cred::PeerAuthPolicy;

const CLIENT_READ_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_SUPPRESSION_TTL_SECS: u64 = 120;
const ENROLL_TOKEN_TTL: Duration = Duration::from_secs(180);

/// Single-use, short-lived enrollment tokens minted exclusively by root (`pkexec`).
#[derive(Default)]
struct EnrollTokenStore {
    tokens: Mutex<HashMap<String, ([u8; 32], Instant)>>,
}

impl EnrollTokenStore {
    fn issue(&self, username: &str) -> io::Result<[u8; 32]> {
        let mut token = [0u8; 32];
        File::open("/dev/urandom")?.read_exact(&mut token)?;
        if let Ok(mut map) = self.tokens.lock() {
            map.insert(
                username.to_owned(),
                (token, Instant::now() + ENROLL_TOKEN_TTL),
            );
        }
        Ok(token)
    }

    fn consume(&self, username: &str, candidate: &[u8; 32]) -> bool {
        let Ok(mut map) = self.tokens.lock() else {
            return false;
        };
        let Some((expected, deadline)) = map.remove(username) else {
            return false;
        };
        if Instant::now() >= deadline {
            return false;
        }
        let mut diff = 0u8;
        for (&a, &b) in expected.iter().zip(candidate.iter()) {
            diff |= a ^ b;
        }
        diff == 0
    }
}

/// Per-user temporary password-only suppression table (used while re-enrolling or deleting
/// face data so Polkit mandates password entry instead of accepting face unlock).
#[derive(Default)]
struct SuppressionTable {
    deadlines: Mutex<HashMap<String, Instant>>,
}

impl SuppressionTable {
    fn set(&self, username: &str, duration_secs: u64) {
        if let Ok(mut map) = self.deadlines.lock() {
            if duration_secs == 0 {
                map.remove(username);
            } else {
                let ttl = Duration::from_secs(duration_secs.min(MAX_SUPPRESSION_TTL_SECS));
                map.insert(username.to_owned(), Instant::now() + ttl);
            }
        }
    }

    fn is_suppressed(&self, username: &str) -> bool {
        let Ok(mut map) = self.deadlines.lock() else {
            return false;
        };
        let now = Instant::now();
        match map.get(username).copied() {
            Some(deadline) if now < deadline => true,
            Some(_) => {
                map.remove(username);
                false
            }
            None => false,
        }
    }
}

/// Async Unix Domain Socket IPC server enforcing `SO_PEERCRED` peer authorization.
pub struct DaemonServer<A> {
    socket_path: PathBuf,
    listener: UnixListener,
    peer_policy: PeerAuthPolicy,
    authenticator: Arc<A>,
    suppressions: Arc<SuppressionTable>,
    enroll_tokens: Arc<EnrollTokenStore>,
}

impl<A: Authenticator + 'static> DaemonServer<A> {
    /// Binds a Unix Domain Socket at `socket_path` with permissions matching `peer_policy`.
    pub fn bind(
        socket_path: impl Into<PathBuf>,
        peer_policy: PeerAuthPolicy,
        authenticator: Arc<A>,
    ) -> io::Result<Self> {
        let socket_path = socket_path.into();
        if let Some(parent) = socket_path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)?;
        }
        if socket_path.exists() {
            fs::remove_file(&socket_path)?;
        }

        let listener = UnixListener::bind(&socket_path)?;
        fs::set_permissions(
            &socket_path,
            fs::Permissions::from_mode(peer_policy.socket_mode()),
        )?;

        info!(
            socket = %socket_path.display(),
            policy = ?peer_policy,
            mode = format!("{:04o}", peer_policy.socket_mode()),
            "charoface listening on Unix Domain Socket"
        );

        Ok(Self {
            socket_path,
            listener,
            peer_policy,
            authenticator,
            suppressions: Arc::new(SuppressionTable::default()),
            enroll_tokens: Arc::new(EnrollTokenStore::default()),
        })
    }

    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Runs the accept loop until `shutdown` resolves, then cleans up the socket file.
    pub async fn serve_until<F>(self, shutdown: F) -> io::Result<()>
    where
        F: Future<Output = ()>,
    {
        tokio::pin!(shutdown);

        loop {
            tokio::select! {
                _ = &mut shutdown => {
                    info!("Shutdown signal received; stopping charoface");
                    break;
                }
                accepted = self.listener.accept() => {
                    match accepted {
                        Ok((stream, _addr)) => {
                            let auth = Arc::clone(&self.authenticator);
                            let suppressions = Arc::clone(&self.suppressions);
                            let enroll_tokens = Arc::clone(&self.enroll_tokens);
                            let policy = self.peer_policy;
                            tokio::spawn(async move {
                                handle_client(stream, policy, auth, suppressions, enroll_tokens)
                                    .await;
                            });
                        }
                        Err(err) => {
                            warn!(error = %err, "Failed to accept Unix socket connection");
                        }
                    }
                }
            }
        }

        if self.socket_path.exists() {
            let _ = fs::remove_file(&self.socket_path);
        }
        Ok(())
    }
}

async fn handle_client<A: Authenticator + 'static>(
    mut stream: UnixStream,
    peer_policy: PeerAuthPolicy,
    authenticator: Arc<A>,
    suppressions: Arc<SuppressionTable>,
    enroll_tokens: Arc<EnrollTokenStore>,
) {
    // Verify kernel peer credentials via SO_PEERCRED before reading any untrusted bytes.
    let peer_cred = match stream.peer_cred() {
        Ok(cred) => cred,
        Err(err) => {
            warn!(error = %err, "Failed to read SO_PEERCRED from peer");
            return;
        }
    };

    let peer_uid = peer_cred.uid();
    let peer_pid = peer_cred.pid();
    debug!(uid = peer_uid, pid = ?peer_pid, "IPC connection accepted");

    if !peer_policy.can_ping(peer_uid) {
        warn!(
            uid = peer_uid,
            pid = ?peer_pid,
            "Rejected unauthorized IPC peer via SO_PEERCRED"
        );
        let _ = write_async_message(
            &mut stream,
            &IpcResponse::AuthFailed {
                reason: AuthFailureReason::Unauthorized,
            },
        )
        .await;
        return;
    }

    let request: IpcRequest =
        match tokio::time::timeout(CLIENT_READ_TIMEOUT, read_async_message(&mut stream)).await {
            Ok(Ok(req)) => req,
            Ok(Err(err)) => {
                warn!(uid = peer_uid, error = %err, "Invalid IPC request frame");
                return;
            }
            Err(_) => {
                warn!(uid = peer_uid, "Timed out reading IPC request from peer");
                return;
            }
        };

    let response = match request {
        IpcRequest::Ping => IpcResponse::Pong {
            version: env!("CARGO_PKG_VERSION").to_owned(),
        },
        IpcRequest::ProfileInfo { username } => {
            if !peer_policy.can_authenticate(peer_uid, &username) {
                warn!(
                    uid = peer_uid,
                    pid = ?peer_pid,
                    target = username,
                    "Rejected cross-user profile query via SO_PEERCRED"
                );
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::Unauthorized,
                }
            } else {
                match tokio::task::spawn_blocking(move || authenticator.profile_info(&username))
                    .await
                {
                    Ok(resp) => resp,
                    Err(join_err) => IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(format!(
                            "profile query panicked: {join_err}"
                        )),
                    },
                }
            }
        }
        IpcRequest::CanFaceAuth { username } => {
            if !peer_policy.can_authenticate(peer_uid, &username) {
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::Unauthorized,
                }
            } else if suppressions.is_suppressed(&username) {
                debug!(
                    target = username,
                    "Face auth suppressed (password-only action active)"
                );
                IpcResponse::CanFaceAuth { allowed: false }
            } else {
                match tokio::task::spawn_blocking(move || authenticator.profile_info(&username))
                    .await
                {
                    Ok(IpcResponse::ProfileInfo { enrolled, .. }) => {
                        IpcResponse::CanFaceAuth { allowed: enrolled }
                    }
                    _ => IpcResponse::CanFaceAuth { allowed: false },
                }
            }
        }
        IpcRequest::SuppressFaceAuth {
            username,
            duration_secs,
        } => {
            if !peer_policy.can_authenticate(peer_uid, &username) {
                warn!(
                    uid = peer_uid,
                    pid = ?peer_pid,
                    target = username,
                    "Rejected cross-user suppression request via SO_PEERCRED"
                );
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::Unauthorized,
                }
            } else {
                suppressions.set(&username, duration_secs);
                info!(
                    target = username,
                    duration_secs = duration_secs.min(MAX_SUPPRESSION_TTL_SECS),
                    "Updated password-only face auth suppression"
                );
                IpcResponse::Ack
            }
        }
        IpcRequest::IssueEnrollToken { username } => {
            if !peer_policy.can_issue_enroll_token(peer_uid) {
                warn!(
                    uid = peer_uid,
                    pid = ?peer_pid,
                    target = username,
                    "Rejected non-root enrollment token request via SO_PEERCRED"
                );
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::Unauthorized,
                }
            } else {
                match enroll_tokens.issue(&username) {
                    Ok(token) => {
                        info!(
                            target = username,
                            "Issued single-use enrollment commit token"
                        );
                        IpcResponse::EnrollToken { token }
                    }
                    Err(err) => IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(format!(
                            "failed to generate enroll token: {err}"
                        )),
                    },
                }
            }
        }
        IpcRequest::CommitEnrollment {
            username,
            token,
            entries,
            replace_all,
        } => {
            if !peer_policy.can_authenticate(peer_uid, &username)
                || !enroll_tokens.consume(&username, &token)
            {
                warn!(
                    uid = peer_uid,
                    pid = ?peer_pid,
                    target = username,
                    "Rejected enrollment commit (invalid or expired token)"
                );
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::Unauthorized,
                }
            } else {
                match tokio::task::spawn_blocking(move || {
                    authenticator.commit_profile(&username, entries, replace_all)
                })
                .await
                {
                    Ok(resp) => resp,
                    Err(join_err) => IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(format!(
                            "profile commit panicked: {join_err}"
                        )),
                    },
                }
            }
        }
        IpcRequest::GetLowLightConfig => authenticator.low_light_config(),
        IpcRequest::SetLowLightMode { mode } => authenticator.set_low_light_mode(mode),
        IpcRequest::Authenticate(auth_req) => {
            if !peer_policy.can_authenticate(peer_uid, auth_req.username()) {
                warn!(
                    uid = peer_uid,
                    pid = ?peer_pid,
                    target = auth_req.username(),
                    "Rejected cross-user authentication attempt via SO_PEERCRED"
                );
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::Unauthorized,
                }
            } else if suppressions.is_suppressed(auth_req.username()) {
                info!(
                    target = auth_req.username(),
                    "Skipped face auth because password-only suppression is active"
                );
                IpcResponse::AuthFailed {
                    reason: AuthFailureReason::FaceAuthSuppressed,
                }
            } else {
                match tokio::task::spawn_blocking(move || authenticator.authenticate(&auth_req))
                    .await
                {
                    Ok(resp) => resp,
                    Err(join_err) => IpcResponse::AuthFailed {
                        reason: AuthFailureReason::InternalError(format!(
                            "inference task panicked: {join_err}"
                        )),
                    },
                }
            }
        }
    };

    if let Err(err) = write_async_message(&mut stream, &response).await {
        warn!(uid = peer_uid, error = %err, "Failed to send IPC response");
    }
}

async fn read_async_message(stream: &mut UnixStream) -> Result<IpcRequest, CoreError> {
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .await
        .map_err(|e| CoreError::IpcIo(e.to_string()))?;
    let len = u32::from_be_bytes(len_buf) as usize;
    if len > MAX_IPC_MESSAGE_BYTES {
        return Err(CoreError::IpcMessageTooLarge {
            size: len,
            max: MAX_IPC_MESSAGE_BYTES,
        });
    }
    let mut payload = vec![0u8; len];
    stream
        .read_exact(&mut payload)
        .await
        .map_err(|e| CoreError::IpcIo(e.to_string()))?;
    decode_payload(&payload)
}

async fn write_async_message(stream: &mut UnixStream, msg: &IpcResponse) -> Result<(), CoreError> {
    let frame = encode_frame(msg)?;
    stream
        .write_all(&frame)
        .await
        .map_err(|e| CoreError::IpcIo(e.to_string()))?;
    stream
        .flush()
        .await
        .map_err(|e| CoreError::IpcIo(e.to_string()))
}
