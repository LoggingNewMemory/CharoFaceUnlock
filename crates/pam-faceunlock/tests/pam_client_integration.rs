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

use std::sync::Arc;

use charoface::{Authenticator, DaemonServer, PeerAuthPolicy};
use faceunlock_core::{AuthFailureReason, AuthRequest, IpcResponse};
use pam_faceunlock::client::{DaemonClient, PamAuthDecision, UnixSocketDaemonClient};
use pam_faceunlock::config::PamModuleConfig;
use tokio::sync::oneshot;

struct StubAuth;

impl Authenticator for StubAuth {
    fn profile_info(&self, username: &str) -> IpcResponse {
        let enrolled = matches!(username, "yamada" | "spoofed" | "dark");
        IpcResponse::ProfileInfo {
            username: username.to_owned(),
            enrolled,
            standard_vectors: if enrolled { 15 } else { 0 },
            glasses_vectors: 0,
            total_vectors: if enrolled { 15 } else { 0 },
            created_unix_secs: enrolled.then_some(1_700_000_000),
        }
    }

    fn authenticate(&self, request: &AuthRequest) -> IpcResponse {
        match request.username() {
            "yamada" => IpcResponse::AuthSuccess {
                username: "yamada".into(),
                similarity: 0.93,
                elapsed_ms: 210,
            },
            "spoofed" => IpcResponse::AuthFailed {
                reason: AuthFailureReason::SpoofDetected,
            },
            "dark" => IpcResponse::AuthFailed {
                reason: AuthFailureReason::LowLight,
            },
            _ => IpcResponse::AuthFailed {
                reason: AuthFailureReason::UserNotEnrolled,
            },
        }
    }
}

#[tokio::test]
async fn pam_client_handles_allow_fallback_and_missing_daemon() {
    let sock_path =
        std::env::temp_dir().join(format!("charo_pam_integration_{}.sock", std::process::id()));

    // When daemon is not running, PAM client must cleanly fall back (never panic/block).
    let offline_cfg = PamModuleConfig {
        socket_path: sock_path.clone(),
        timeout_ms: 2000,
        quiet: false,
        policy: None,
    };
    let offline_client = UnixSocketDaemonClient::new(offline_cfg.clone());
    assert!(!offline_client.is_enrolled("yamada"));
    assert_eq!(
        offline_client.authenticate("yamada"),
        PamAuthDecision::Fallback { message: None }
    );

    // Start live daemon over Unix Domain Socket.
    let server = DaemonServer::bind(
        &sock_path,
        PeerAuthPolicy::AllowAnyLocal,
        Arc::new(StubAuth),
    )
    .expect("bind test daemon socket");
    let (tx, rx) = oneshot::channel::<()>();
    let srv_task = tokio::spawn(async move {
        server
            .serve_until(async {
                let _ = rx.await;
            })
            .await
            .expect("server stopped cleanly");
    });

    let cfg = offline_cfg;
    let outcomes = tokio::task::spawn_blocking(move || {
        let client = UnixSocketDaemonClient::new(cfg);
        (
            client.is_enrolled("yamada"),
            client.is_enrolled("unknown_user"),
            client.authenticate("yamada"),
            client.authenticate("spoofed"),
            client.authenticate("dark"),
            client.authenticate("unknown_user"),
        )
    })
    .await
    .unwrap();

    assert!(outcomes.0);
    assert!(!outcomes.1);
    assert_eq!(outcomes.2, PamAuthDecision::Allow);
    assert!(matches!(
        outcomes.3,
        PamAuthDecision::Fallback { message: Some(_) }
    ));
    assert!(matches!(
        outcomes.4,
        PamAuthDecision::Fallback { message: Some(_) }
    ));
    assert_eq!(outcomes.5, PamAuthDecision::Fallback { message: None });

    let _ = tx.send(());
    srv_task.await.unwrap();
}
