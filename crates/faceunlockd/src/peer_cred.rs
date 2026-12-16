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

/// Access control policy evaluated against Linux kernel `SO_PEERCRED` credentials.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PeerAuthPolicy {
    /// Production default: only root-owned PAM processes (`uid == 0`) are authorized.
    RootOnly,
    /// Development/testing mode: permits any local user who can connect to the socket.
    AllowAnyLocal,
}

impl PeerAuthPolicy {
    /// Returns `true` if a peer connecting with effective UID `peer_uid` is authorized.
    #[inline]
    pub fn is_authorized(self, peer_uid: u32) -> bool {
        match self {
            Self::RootOnly => peer_uid == 0,
            Self::AllowAnyLocal => true,
        }
    }

    /// Recommended Unix file mode for the listening socket.
    #[inline]
    pub const fn socket_mode(self) -> u32 {
        match self {
            Self::RootOnly => 0o600,
            Self::AllowAnyLocal => 0o660,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_only_policy_rejects_unprivileged_uids() {
        assert!(PeerAuthPolicy::RootOnly.is_authorized(0));
        assert!(!PeerAuthPolicy::RootOnly.is_authorized(1000));
        assert_eq!(PeerAuthPolicy::RootOnly.socket_mode(), 0o600);
    }

    #[test]
    fn allow_any_local_permits_dev_uid() {
        assert!(PeerAuthPolicy::AllowAnyLocal.is_authorized(0));
        assert!(PeerAuthPolicy::AllowAnyLocal.is_authorized(1000));
    }
}
