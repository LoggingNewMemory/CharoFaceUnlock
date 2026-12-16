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

use faceunlock_core::{AuthPolicy, DEFAULT_SOCKET_PATH, MAX_AUTH_TIMEOUT_MS};

/// Default PAM authentication timeout in milliseconds (matches `IMPLEMENTATION.md`).
pub const DEFAULT_PAM_TIMEOUT_MS: u64 = 5000;

/// Parsed PAM module arguments from `/etc/pam.d/*`, e.g.:
/// `auth sufficient pam_faceunlock.so timeout=5000 blink`
/// `auth sufficient pam_faceunlock.so timeout=5000 noblink`
/// `auth sufficient pam_faceunlock.so timeout=5000 policy=passive-and-blink`
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PamModuleConfig {
    pub socket_path: PathBuf,
    pub timeout_ms: u64,
    pub quiet: bool,
    pub policy: Option<AuthPolicy>,
}

impl Default for PamModuleConfig {
    fn default() -> Self {
        Self {
            socket_path: PathBuf::from(DEFAULT_SOCKET_PATH),
            timeout_ms: DEFAULT_PAM_TIMEOUT_MS,
            quiet: false,
            policy: None,
        }
    }
}

impl PamModuleConfig {
    /// Parses PAM `argv` tokens safely, ignoring malformed or unrecognized options rather than
    /// aborting authentication.
    pub fn from_args<S: AsRef<str>>(args: &[S]) -> Self {
        let mut cfg = Self::default();
        for raw in args {
            let arg = raw.as_ref().trim();
            if arg == "quiet" || arg == "silent" {
                cfg.quiet = true;
            } else if arg == "blink" {
                cfg.policy = Some(AuthPolicy::Blink);
            } else if arg == "noblink" || arg == "no_blink" || arg == "no-blink" {
                cfg.policy = Some(AuthPolicy::Passive);
            } else if let Some(val) = arg.strip_prefix("policy=") {
                cfg.policy = parse_policy(val);
            } else if let Some(val) = arg.strip_prefix("timeout=") {
                if let Ok(ms) = val.parse::<u64>() {
                    cfg.timeout_ms = ms.clamp(500, MAX_AUTH_TIMEOUT_MS);
                }
            } else if let Some(val) = arg.strip_prefix("socket=")
                && !val.is_empty()
            {
                cfg.socket_path = PathBuf::from(val);
            }
        }
        cfg
    }
}

fn parse_policy(raw: &str) -> Option<AuthPolicy> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "passive" | "noblink" | "no-blink" => Some(AuthPolicy::Passive),
        "blink" => Some(AuthPolicy::Blink),
        "passive-and-blink" | "passive_and_blink" | "both" => Some(AuthPolicy::PassiveAndBlink),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_pam_module_arguments_safely() {
        let cfg = PamModuleConfig::from_args(&[
            "timeout=3000",
            "socket=/tmp/custom.sock",
            "quiet",
            "noblink",
            "unknown_flag=1",
        ]);
        assert_eq!(cfg.timeout_ms, 3000);
        assert_eq!(cfg.socket_path, PathBuf::from("/tmp/custom.sock"));
        assert!(cfg.quiet);
        assert_eq!(cfg.policy, Some(AuthPolicy::Passive));

        let blink_cfg = PamModuleConfig::from_args(&["blink"]);
        assert_eq!(blink_cfg.policy, Some(AuthPolicy::Blink));

        let both_cfg = PamModuleConfig::from_args(&["policy=passive-and-blink"]);
        assert_eq!(both_cfg.policy, Some(AuthPolicy::PassiveAndBlink));
    }

    #[test]
    fn clamps_extreme_timeouts_and_ignores_invalid_values() {
        let cfg = PamModuleConfig::from_args(&["timeout=notanumber", "socket="]);
        assert_eq!(cfg, PamModuleConfig::default());

        let clamped = PamModuleConfig::from_args(&["timeout=999999"]);
        assert_eq!(clamped.timeout_ms, MAX_AUTH_TIMEOUT_MS);
    }
}
