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

//! Minimal, encapsulated Linux-PAM C-ABI bindings (verified against `<security/_pam_types.h>`).

use std::ffi::{CStr, CString};
use std::ptr;

use libc::{c_char, c_int, c_uint, c_void};

pub const PAM_SUCCESS: c_int = 0;
pub const PAM_IGNORE: c_int = 25;
pub const PAM_SILENT: c_int = 0x8000;
const PAM_CONV: c_int = 5;
const PAM_TEXT_INFO: c_int = 4;

/// Opaque Linux-PAM session handle.
#[repr(C)]
pub struct PamHandle {
    _private: [u8; 0],
}

#[repr(C)]
struct PamMessage {
    msg_style: c_int,
    msg: *const c_char,
}

#[repr(C)]
struct PamResponse {
    resp: *mut c_char,
    resp_retcode: c_int,
}

type PamConvFn = unsafe extern "C" fn(
    num_msg: c_int,
    msg: *mut *const PamMessage,
    resp: *mut *mut PamResponse,
    appdata_ptr: *mut c_void,
) -> c_int;

#[repr(C)]
struct PamConv {
    conv: Option<PamConvFn>,
    appdata_ptr: *mut c_void,
}

#[link(name = "pam")]
unsafe extern "C" {
    fn pam_get_user(
        pamh: *mut PamHandle,
        user: *mut *const c_char,
        prompt: *const c_char,
    ) -> c_int;

    fn pam_get_item(
        pamh: *const PamHandle,
        item_type: c_int,
        item: *mut *const c_void,
    ) -> c_int;
}

/// Safely extracts the target PAM username from `pamh`.
pub(crate) unsafe fn get_username(pamh: *mut PamHandle) -> Option<String> {
    if pamh.is_null() {
        return None;
    }
    let mut user_ptr: *const c_char = ptr::null();
    let rc = unsafe { pam_get_user(pamh, &mut user_ptr, ptr::null()) };
    if rc != PAM_SUCCESS || user_ptr.is_null() {
        return None;
    }
    let c_str = unsafe { CStr::from_ptr(user_ptr) };
    c_str.to_str().ok().map(str::to_owned)
}

/// Safely parses PAM `argc`/`argv` into Rust strings.
pub(crate) unsafe fn parse_c_argv(argc: c_int, argv: *const *const c_char) -> Vec<String> {
    if argc <= 0 || argv.is_null() {
        return Vec::new();
    }
    let slice = unsafe { std::slice::from_raw_parts(argv, argc as usize) };
    slice
        .iter()
        .filter(|&&ptr| !ptr.is_null())
        .filter_map(|&ptr| unsafe { CStr::from_ptr(ptr) }.to_str().ok())
        .map(str::to_owned)
        .collect()
}

/// Sends a non-blocking informational text prompt via the PAM conversation callback,
/// respecting `PAM_SILENT` and `quiet`, and freeing any returned `pam_response` allocation.
pub(crate) unsafe fn send_text_info(
    pamh: *mut PamHandle,
    flags: c_int,
    quiet: bool,
    message: &str,
) {
    if pamh.is_null() || quiet || ((flags as c_uint) & (PAM_SILENT as c_uint)) != 0 {
        return;
    }
    let Ok(c_msg) = CString::new(message) else {
        return;
    };

    let mut conv_ptr: *const c_void = ptr::null();
    let rc = unsafe { pam_get_item(pamh, PAM_CONV, &mut conv_ptr) };
    if rc != PAM_SUCCESS || conv_ptr.is_null() {
        return;
    }

    let conv = unsafe { &*(conv_ptr as *const PamConv) };
    let Some(conv_fn) = conv.conv else {
        return;
    };

    let pam_msg = PamMessage {
        msg_style: PAM_TEXT_INFO,
        msg: c_msg.as_ptr(),
    };
    let mut msg_ptr: *const PamMessage = &pam_msg;
    let mut resp_ptr: *mut PamResponse = ptr::null_mut();

    let _ = unsafe { conv_fn(1, &mut msg_ptr, &mut resp_ptr, conv.appdata_ptr) };

    if !resp_ptr.is_null() {
        let resp = unsafe { &*resp_ptr };
        if !resp.resp.is_null() {
            unsafe { libc::free(resp.resp as *mut c_void) };
        }
        unsafe { libc::free(resp_ptr as *mut c_void) };
    }
}
