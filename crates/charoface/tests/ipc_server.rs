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
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use charoface::{Authenticator, DaemonServer, PeerAuthPolicy};
use faceunlock_core::{
    AuthFailureReason, AuthRequest, Embedding, EnrolledEmbedding, IpcRequest, IpcResponse,
    PoseTarget, read_message, write_message,
};
use tokio::sync::oneshot;

struct MockAuthenticator;

impl Authenticator for MockAuthenticator {
    fn commit_profile(
        &self,
        _username: &str,
        entries: Vec<EnrolledEmbedding>,
        _replace_all: bool,
    ) -> IpcResponse {
        if entries.is_empty() {
            IpcResponse::AuthFailed {
                reason: AuthFailureReason::InternalError("empty".into()),
            }
        } else {
            IpcResponse::Ack
        }
    }

    fn authenticate(&self, request: &AuthRequest) -> IpcResponse {
        if request.username() == "yamada" {
            IpcResponse::AuthSuccess {
                username: "yamada".into(),
                similarity: 0.92,
                elapsed_ms: 150,
            }
        } else {
            IpcResponse::AuthFailed {
                reason: AuthFailureReason::UserNotEnrolled,
            }
        }
    }
}

fn temp_socket_path(label: &str) -> PathBuf {
    std::env::temp_dir().join(format!("charo_daemon_{label}_{}.sock", std::process::id()))
}

#[tokio::test]
async fn daemon_serves_ping_and_authenticate_and_cleans_up_socket() {
    let sock_path = temp_socket_path("basic");
    let server = DaemonServer::bind(
        &sock_path,
        PeerAuthPolicy::AllowAnyLocal,
        Arc::new(MockAuthenticator),
    )
    .expect("bind socket");

    let (tx, rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        server
            .serve_until(async {
                let _ = rx.await;
            })
            .await
            .expect("server exited cleanly");
    });

    // Synchronous UnixStream client (exact client pattern used by faceunlock-ctl & PAM).
    let sock_for_ping = sock_path.clone();
    let pong: IpcResponse = tokio::task::spawn_blocking(move || {
        let mut stream = UnixStream::connect(&sock_for_ping).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        write_message(&mut stream, &IpcRequest::Ping).unwrap();
        read_message(&mut stream).unwrap()
    })
    .await
    .unwrap();
    assert!(matches!(pong, IpcResponse::Pong { .. }));

    let sock_for_auth = sock_path.clone();
    let auth_ok: IpcResponse = tokio::task::spawn_blocking(move || {
        let mut stream = UnixStream::connect(&sock_for_auth).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let req = IpcRequest::Authenticate(AuthRequest::new("yamada", 3000).unwrap());
        write_message(&mut stream, &req).unwrap();
        read_message(&mut stream).unwrap()
    })
    .await
    .unwrap();
    assert!(auth_ok.is_auth_success());

    let sock_for_missing = sock_path.clone();
    let auth_missing: IpcResponse = tokio::task::spawn_blocking(move || {
        let mut stream = UnixStream::connect(&sock_for_missing).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let req = IpcRequest::Authenticate(AuthRequest::new("stranger", 3000).unwrap());
        write_message(&mut stream, &req).unwrap();
        read_message(&mut stream).unwrap()
    })
    .await
    .unwrap();
    assert_eq!(
        auth_missing,
        IpcResponse::AuthFailed {
            reason: AuthFailureReason::UserNotEnrolled
        }
    );

    let _ = tx.send(());
    task.await.unwrap();
    assert!(
        !sock_path.exists(),
        "daemon should remove socket file upon graceful shutdown"
    );
}

#[tokio::test]
async fn root_only_peer_cred_rejects_non_root_client() {
    let sock_path = temp_socket_path("peercred");
    let server = DaemonServer::bind(
        &sock_path,
        PeerAuthPolicy::RootOnly,
        Arc::new(MockAuthenticator),
    )
    .expect("bind socket");

    let (tx, rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        server
            .serve_until(async {
                let _ = rx.await;
            })
            .await
            .expect("server exited cleanly");
    });

    // If the test process runs as non-root, SO_PEERCRED must reject it with Unauthorized.
    let sock_clone = sock_path.clone();
    let resp: IpcResponse = tokio::task::spawn_blocking(move || {
        let mut stream = UnixStream::connect(&sock_clone).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        write_message(&mut stream, &IpcRequest::Ping).unwrap();
        read_message(&mut stream).unwrap()
    })
    .await
    .unwrap();

    // Check current process UID via /proc/self/status or accept Pong only if running as root (uid 0).
    let is_root = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Uid:"))
                .and_then(|l| l.split_whitespace().nth(2))
                .map(|euid| euid == "0")
        })
        .unwrap_or(false);

    if is_root {
        assert!(matches!(resp, IpcResponse::Pong { .. }));
    } else {
        assert_eq!(
            resp,
            IpcResponse::AuthFailed {
                reason: AuthFailureReason::Unauthorized
            }
        );
    }

    let _ = tx.send(());
    task.await.unwrap();
}

#[tokio::test]
async fn root_or_self_allows_ping_but_rejects_cross_user_auth() {
    let sock_path = temp_socket_path("root_or_self");
    let server = DaemonServer::bind(
        &sock_path,
        PeerAuthPolicy::RootOrSelf,
        Arc::new(MockAuthenticator),
    )
    .expect("bind socket");

    let (tx, rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        server
            .serve_until(async {
                let _ = rx.await;
            })
            .await
            .expect("server exited cleanly");
    });

    // Ping succeeds for local users (needed for kscreenlocker_greet / health checks).
    let sock1 = sock_path.clone();
    let pong: IpcResponse = tokio::task::spawn_blocking(move || {
        let mut stream = UnixStream::connect(&sock1).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        write_message(&mut stream, &IpcRequest::Ping).unwrap();
        read_message(&mut stream).unwrap()
    })
    .await
    .unwrap();
    assert!(matches!(pong, IpcResponse::Pong { .. }));

    // Attempting to authenticate "root" as a non-root UID must be rejected.
    let is_root = std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("Uid:"))
                .and_then(|l| l.split_whitespace().nth(2))
                .map(|euid| euid == "0")
        })
        .unwrap_or(false);

    if !is_root {
        let sock2 = sock_path.clone();
        let resp: IpcResponse = tokio::task::spawn_blocking(move || {
            let mut stream = UnixStream::connect(&sock2).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let req = IpcRequest::Authenticate(AuthRequest::new("root", 3000).unwrap());
            write_message(&mut stream, &req).unwrap();
            read_message(&mut stream).unwrap()
        })
        .await
        .unwrap();
        assert_eq!(
            resp,
            IpcResponse::AuthFailed {
                reason: AuthFailureReason::Unauthorized
            }
        );
    }

    let _ = tx.send(());
    task.await.unwrap();
}

#[tokio::test]
async fn enroll_token_is_single_use_and_rejects_invalid_or_replayed_commits() {
    let sock_path = temp_socket_path("enroll_token");
    let server = DaemonServer::bind(
        &sock_path,
        PeerAuthPolicy::AllowAnyLocal,
        Arc::new(MockAuthenticator),
    )
    .expect("bind socket");

    let (tx, rx) = oneshot::channel::<()>();
    let task = tokio::spawn(async move {
        server
            .serve_until(async {
                let _ = rx.await;
            })
            .await
            .expect("server exited cleanly");
    });

    let sock = sock_path.clone();
    tokio::task::spawn_blocking(move || {
        let send = |req: &IpcRequest| -> IpcResponse {
            let mut stream = UnixStream::connect(&sock).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            write_message(&mut stream, req).unwrap();
            read_message(&mut stream).unwrap()
        };

        let sample = vec![EnrolledEmbedding::new(
            PoseTarget::Center,
            Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap(),
        )];

        // Forged token must be rejected.
        assert_eq!(
            send(&IpcRequest::CommitEnrollment {
                username: "yamada".into(),
                token: [0xAB; 32],
                entries: sample.clone(),
                replace_all: true,
            }),
            IpcResponse::AuthFailed {
                reason: AuthFailureReason::Unauthorized
            }
        );

        // Mint a valid token.
        let token = match send(&IpcRequest::IssueEnrollToken {
            username: "yamada".into(),
        }) {
            IpcResponse::EnrollToken { token } => token,
            other => panic!("expected EnrollToken, got {other:?}"),
        };

        // First commit succeeds.
        assert_eq!(
            send(&IpcRequest::CommitEnrollment {
                username: "yamada".into(),
                token,
                entries: sample.clone(),
                replace_all: true,
            }),
            IpcResponse::Ack
        );

        // Replaying the same token must be rejected.
        assert_eq!(
            send(&IpcRequest::CommitEnrollment {
                username: "yamada".into(),
                token,
                entries: sample,
                replace_all: true,
            }),
            IpcResponse::AuthFailed {
                reason: AuthFailureReason::Unauthorized
            }
        );
    })
    .await
    .unwrap();

    let _ = tx.send(());
    task.await.unwrap();
}
