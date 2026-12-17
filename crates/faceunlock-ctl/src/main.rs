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

mod cli;
mod commands;

use std::process::ExitCode;

use clap::Parser;

use crate::cli::{Cli, Command};
use crate::commands::{EnrollOptions, RuntimePaths};

fn main() -> ExitCode {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    let models_dir = cli.resolved_models_dir();
    let paths = RuntimePaths {
        data_dir: &cli.data_dir,
        models_dir: &models_dir,
        device: &cli.device,
    };

    let result: Result<bool, Box<dyn std::error::Error>> = match cli.command {
        Command::Enroll {
            username,
            glasses,
            no_prompt,
            frames_per_pose,
            timeout_secs,
            no_passive_liveness,
        } => commands::run_enroll(
            &paths,
            &username,
            &EnrollOptions {
                glasses,
                no_prompt,
                frames_per_pose,
                timeout_secs,
                no_passive_liveness,
            },
        )
        .map(|()| true),
        Command::Verify {
            username,
            policy,
            threshold,
            timeout_ms,
        } => commands::run_verify(&paths, &username, policy.into(), threshold, timeout_ms),
        Command::List => commands::run_list(&cli.data_dir).map(|()| true),
        Command::Remove { username, glasses } => {
            commands::run_remove(&cli.data_dir, &username, glasses).map(|()| true)
        }
        Command::Ping => commands::run_ping(&cli.socket).map(|()| true),
        Command::AuthorizeEnroll { username } => {
            commands::run_authorize_enroll(&cli.socket, &username).map(|()| true)
        }
        Command::ImportAppearance {
            username,
            from,
            glasses,
            replace,
        } => commands::run_import_appearance(&cli.data_dir, &username, &from, glasses, replace)
            .map(|()| true),
        Command::Auth {
            username,
            policy,
            timeout_ms,
        } => commands::run_daemon_auth(&cli.socket, &username, policy.map(Into::into), timeout_ms),
    };

    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(err) => {
            eprintln!("Error: {err}");
            ExitCode::FAILURE
        }
    }
}
