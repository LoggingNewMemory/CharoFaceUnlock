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

use std::ffi::CString;
use std::mem::MaybeUninit;
use std::ptr;

/// Access control policy evaluated against Linux kernel `SO_PEERCRED` credentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerAuthPolicy {
    /// Production default for KDE Plasma:
    /// - `root` (`uid == 0`: `sudo`, `plasmalogin`, `sddm`, `polkit`) may authenticate any user.
    /// - Unprivileged peers (e.g. `kscreenlocker_greet` running as the logged-in user) may ONLY
    ///   authenticate their own username (`peer_uid == target_uid`).
    RootOrSelf,
    /// Strict root-only mode: only `uid == 0` processes may connect or authenticate.
    RootOnly,
    /// Development/testing mode: permits any local user to authenticate any username.
    AllowAnyLocal,
}

impl PeerAuthPolicy {
    /// Returns `true` if a peer with effective UID `peer_uid` is allowed to send `Ping`.
    #[inline]
    pub fn can_ping(self, peer_uid: u32) -> bool {
        match self {
            Self::RootOnly => peer_uid == 0,
            Self::RootOrSelf | Self::AllowAnyLocal => true,
        }
    }

    /// Returns `true` if a peer with effective UID `peer_uid` is authorized to authenticate
    /// `target_username`.
    pub fn can_authenticate(self, peer_uid: u32, target_username: &str) -> bool {
        match self {
            Self::RootOnly => peer_uid == 0,
            Self::AllowAnyLocal => true,
            Self::RootOrSelf => {
                if peer_uid == 0 {
                    return true;
                }
                lookup_user_uid(target_username).is_some_and(|target_uid| target_uid == peer_uid)
            }
        }
    }

    /// Returns `true` if a peer with effective UID `peer_uid` may mint a root-authorized
    /// enrollment commit token (`pkexec faceunlock-ctl authorize-enroll`).
    #[inline]
    pub fn can_issue_enroll_token(self, peer_uid: u32) -> bool {
        match self {
            Self::RootOnly | Self::RootOrSelf => peer_uid == 0,
            Self::AllowAnyLocal => true,
        }
    }

    /// Recommended Unix file mode for the listening socket.
    #[inline]
    pub const fn socket_mode(self) -> u32 {
        match self {
            Self::RootOnly => 0o600,
            // Socket is connectable by local users (required for unprivileged kscreenlocker_greet),
            // while kernel SO_PEERCRED strictly enforces RootOrSelf per request.
            Self::RootOrSelf | Self::AllowAnyLocal => 0o666,
        }
    }
}

/// Thread-safe lookup of a Linux username's numeric UID via `getpwnam_r`.
pub fn lookup_user_uid(username: &str) -> Option<u32> {
    let c_name = CString::new(username).ok()?;
    let mut pwd = MaybeUninit::<libc::passwd>::uninit();
    let mut buf = vec![0u8; 4096];
    let mut result: *mut libc::passwd = ptr::null_mut();

    let rc = unsafe {
        libc::getpwnam_r(
            c_name.as_ptr(),
            pwd.as_mut_ptr(),
            buf.as_mut_ptr() as *mut libc::c_char,
            buf.len(),
            &mut result,
        )
    };
    if rc != 0 || result.is_null() {
        return None;
    }
    let pwd = unsafe { pwd.assume_init() };
    Some(pwd.pw_uid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_only_policy_rejects_unprivileged_uids() {
        assert!(PeerAuthPolicy::RootOnly.can_ping(0));
        assert!(!PeerAuthPolicy::RootOnly.can_ping(1000));
        assert!(PeerAuthPolicy::RootOnly.can_authenticate(0, "root"));
        assert!(!PeerAuthPolicy::RootOnly.can_authenticate(1000, "root"));
        assert_eq!(PeerAuthPolicy::RootOnly.socket_mode(), 0o600);
    }

    #[test]
    fn root_or_self_allows_root_and_self_but_blocks_cross_user() {
        assert!(PeerAuthPolicy::RootOrSelf.can_authenticate(0, "root"));
        assert_eq!(lookup_user_uid("root"), Some(0));
        // Non-root UID cannot authenticate as root
        assert!(!PeerAuthPolicy::RootOrSelf.can_authenticate(1000, "root"));
        // Non-existent user is rejected
        assert!(!PeerAuthPolicy::RootOrSelf.can_authenticate(1000, "nonexistent_user_xyz_999"));
        assert_eq!(PeerAuthPolicy::RootOrSelf.socket_mode(), 0o666);
    }

    #[test]
    fn allow_any_local_permits_dev_uid() {
        assert!(PeerAuthPolicy::AllowAnyLocal.can_authenticate(0, "root"));
        assert!(PeerAuthPolicy::AllowAnyLocal.can_authenticate(1000, "root"));
    }
}
