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

use std::process::ExitCode;
use std::sync::Arc;

use charoface::{
    CameraPrewarmer, DEFAULT_PREWARM_TTL, DaemonCli, DaemonServer, LowLightManager, PeerAuthPolicy,
    VisionAuthConfig, VisionAuthenticator, spawn_dbus_prewarmer,
};
use clap::Parser;
use faceunlock_core::BinaryFileProfileStore;
use tracing::{error, info, warn};

#[tokio::main]
async fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info,ort::logging=warn")),
        )
        .init();

    let cli = DaemonCli::parse();
    let models_dir = cli.resolved_models_dir();
    let store = BinaryFileProfileStore::new(&cli.data_dir);

    let peer_policy = if cli.allow_non_root {
        warn!(
            "Running with --allow-non-root: any local IPC peer may authenticate any user (dev only)"
        );
        PeerAuthPolicy::AllowAnyLocal
    } else if cli.root_only {
        PeerAuthPolicy::RootOnly
    } else {
        PeerAuthPolicy::RootOrSelf
    };

    let auth_config = VisionAuthConfig {
        camera_device: cli.device.clone(),
        policy: cli.policy.into(),
        match_threshold: cli.match_threshold,
        liveness_threshold: cli.liveness_threshold,
        consensus_frames: cli.consensus_frames,
        parallax_frames: cli.parallax_frames,
        min_luminance: cli.min_luminance,
    };

    let prewarmer = if cli.no_prewarm {
        None
    } else {
        let pw = CameraPrewarmer::new(cli.device.clone(), cli.min_luminance, DEFAULT_PREWARM_TTL);
        spawn_dbus_prewarmer(Arc::clone(&pw));
        Some(pw)
    };

    let state_dir = cli
        .data_dir
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(std::path::Path::to_path_buf)
        .unwrap_or_else(|| cli.data_dir.clone());
    let low_light = LowLightManager::new(Some(state_dir));

    let authenticator = match VisionAuthenticator::load(
        store,
        Some(cli.data_dir.clone()),
        &models_dir,
        auth_config,
        prewarmer.clone(),
        low_light,
    ) {
        Ok(auth) => Arc::new(auth),
        Err(err) => {
            error!(models_dir = %models_dir.display(), error = %err, "Failed to initialize vision models");
            return ExitCode::FAILURE;
        }
    };

    let server = match DaemonServer::bind(&cli.socket, peer_policy, authenticator) {
        Ok(srv) => srv,
        Err(err) => {
            error!(socket = %cli.socket.display(), error = %err, "Failed to bind Unix Domain Socket");
            return ExitCode::FAILURE;
        }
    };

    if let Err(err) = server.serve_until(shutdown_signal()).await {
        error!(error = %err, "Daemon server terminated with error");
        if let Some(ref pw) = prewarmer {
            pw.clear();
        }
        return ExitCode::FAILURE;
    }

    if let Some(ref pw) = prewarmer {
        pw.clear();
    }

    info!("charoface exited cleanly");
    ExitCode::SUCCESS
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };

    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}
