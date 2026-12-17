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

pub mod client;
pub mod config;
mod pam_ffi;

use std::panic::catch_unwind;

use faceunlock_core::AuthPolicy;
use libc::{c_char, c_int};

use crate::client::{DaemonClient, PamAuthDecision, UnixSocketDaemonClient};
use crate::config::PamModuleConfig;
use crate::pam_ffi::{PAM_IGNORE, PAM_SUCCESS, PamHandle};

/// Linux-PAM authentication entrypoint (`auth sufficient pam_faceunlock.so ...`).
///
/// Never unwinds across FFI and returns `PAM_IGNORE` on any failure/timeout so the PAM stack
/// falls back cleanly to password authentication without locking out the user.
///
/// # Safety
/// Called by `libpam` with valid `pamh` and `argc`/`argv` C pointers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pam_sm_authenticate(
    pamh: *mut PamHandle,
    flags: c_int,
    argc: c_int,
    argv: *const *const c_char,
) -> c_int {
    let result = catch_unwind(|| {
        let args = unsafe { pam_ffi::parse_c_argv(argc, argv) };
        let config = PamModuleConfig::from_args(&args);

        let Some(username) = (unsafe { pam_ffi::get_username(pamh) }) else {
            return PAM_IGNORE;
        };

        let client = UnixSocketDaemonClient::new(config.clone());
        if !client.is_enrolled(&username) {
            return PAM_IGNORE;
        }

        let prompt = match config.policy {
            Some(AuthPolicy::Blink | AuthPolicy::PassiveAndBlink) => {
                "Face unlock: look at the camera and blink..."
            }
            _ => "Face unlock: look at the camera...",
        };
        unsafe {
            pam_ffi::send_text_info(pamh, flags, config.quiet, prompt);
        }

        match client.authenticate(&username) {
            PamAuthDecision::Allow => {
                unsafe {
                    pam_ffi::send_text_info(pamh, flags, config.quiet, "Face recognized.");
                }
                PAM_SUCCESS
            }
            PamAuthDecision::Fallback { message } => {
                if let Some(msg) = message {
                    unsafe { pam_ffi::send_text_info(pamh, flags, config.quiet, msg) };
                }
                PAM_IGNORE
            }
        }
    });

    result.unwrap_or(PAM_IGNORE)
}

/// Linux-PAM credential establishment hook (required by `libpam` auth stacks).
///
/// # Safety
/// Called by `libpam` after authentication.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn pam_sm_setcred(
    _pamh: *mut PamHandle,
    _flags: c_int,
    _argc: c_int,
    _argv: *const *const c_char,
) -> c_int {
    PAM_SUCCESS
}
