#!/usr/bin/env bash
# CharoFaceUnlock - Rust based Face Unlock for Linux
# Copyright (C) 2026 Kana Wesley Yamada
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
#
# Cleanly uninstalls Charo Face Unlock while preserving enrolled user face data
# in /var/lib/charoface/ unless --purge-data is explicitly requested.

set -euo pipefail

PURGE_DATA=false
ASSUME_YES=false

usage() {
    cat <<'EOF'
Usage: sudo ./uninstall.sh [OPTIONS]

Safely removes Charo Face Unlock from your system:
  1. Reverts all pam_faceunlock.so entries from /etc/pam.d/* (including kde-face)
  2. Stops, disables, and removes charoface.service
  3. Removes installed binaries, PAM module, desktop entry, icon, and /usr/share/faceunlock/

By default, enrolled user face profiles in /var/lib/charoface/ are PRESERVED
so reinstalling or upgrading does not require re-enrolling your face.

Options:
  --purge-data   Also permanently delete /var/lib/charoface/ (all enrolled face profiles)
  -y, --yes      Skip confirmation prompts
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --purge-data)
            PURGE_DATA=true
            shift
            ;;
        -y|--yes)
            ASSUME_YES=true
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${EUID}" -ne 0 ]]; then
    echo "Please run as root: sudo $0 $*" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Uninstalling Charo Face Unlock..."

# 1. Cleanly revert PAM configuration BEFORE removing pam_faceunlock.so so PAM never references a missing module.
SETUP_HELPER=""
if [[ -x "${SCRIPT_DIR}/setup.sh" ]]; then
    SETUP_HELPER="${SCRIPT_DIR}/setup.sh"
elif [[ -x /usr/share/faceunlock/setup.sh ]]; then
    SETUP_HELPER="/usr/share/faceunlock/setup.sh"
fi

if [[ -n "${SETUP_HELPER}" ]]; then
    echo "  [1/4] Reverting /etc/pam.d/* configuration..."
    "${SETUP_HELPER}" --remove-pam
else
    echo "  [1/4] Reverting /etc/pam.d/* entries directly..."
    for svc in kde kde-face polkit-1 sudo plasmalogin sddm; do
        target="/etc/pam.d/${svc}"
        if [[ -f "${target}" ]] && grep -q 'pam_faceunlock\.so' "${target}"; then
            tmp="$(mktemp)"
            grep -v 'pam_faceunlock\.so' "${target}" > "${tmp}" || true
            if [[ "${svc}" == "kde-face" ]] && ! grep -qvE '^\s*(#|$)' "${tmp}"; then
                rm -f "${target}" "${tmp}"
                echo "        Removed ${target}"
            else
                cat "${tmp}" > "${target}"
                rm -f "${tmp}"
                echo "        Cleaned ${target}"
            fi
        fi
    done
fi

# 2. Stop, disable, and remove systemd units (current & legacy).
echo "  [2/4] Stopping and removing systemd service..."
for unit in charoface.service faceunlockd.service; do
    if systemctl list-unit-files "${unit}" >/dev/null 2>&1 || [[ -f "/etc/systemd/system/${unit}" ]]; then
        systemctl disable --now "${unit}" >/dev/null 2>&1 || true
        rm -f "/etc/systemd/system/${unit}"
    fi
done
systemctl daemon-reload >/dev/null 2>&1 || true

# 3. Remove binaries, PAM module, desktop integration, and /usr/share/faceunlock/.
echo "  [3/4] Removing installed binaries, PAM module, models, and desktop files..."
rm -f \
    /usr/bin/charoface \
    /usr/bin/charoface-gui \
    /usr/bin/faceunlock-ctl \
    /usr/bin/faceunlockd \
    /usr/bin/faceunlock-gui \
    /usr/lib/security/pam_faceunlock.so \
    /usr/lib/x86_64-linux-gnu/security/pam_faceunlock.so \
    /usr/share/applications/charofaceunlock.desktop \
    /usr/share/icons/hicolor/512x512/apps/charofaceunlock.png

rm -rf /usr/share/faceunlock /run/charoface

if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
fi
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database -q /usr/share/applications || true
fi

# 4. Protect /var/lib/charoface/ unless --purge-data is explicitly requested.
if [[ "${PURGE_DATA}" == true ]]; then
    if [[ -d /var/lib/charoface ]]; then
        do_purge=true
        if [[ "${ASSUME_YES}" == false ]]; then
            read -r -p "Permanently delete all enrolled face profiles in /var/lib/charoface/? [y/N]: " ans
            if [[ ! "${ans:-N}" =~ ^[Yy]$ ]]; then
                do_purge=false
            fi
        fi
        if [[ "${do_purge}" == true ]]; then
            rm -rf /var/lib/charoface
            echo "  [4/4] Deleted /var/lib/charoface/ (--purge-data)."
        else
            echo "  [4/4] Preserved enrolled face profiles in /var/lib/charoface/."
        fi
    else
        echo "  [4/4] No enrolled face profiles found in /var/lib/charoface/."
    fi
else
    if [[ -d /var/lib/charoface ]]; then
        echo "  [4/4] Preserved enrolled face profiles in /var/lib/charoface/ (pass --purge-data to delete)."
    else
        echo "  [4/4] Complete."
    fi
fi

echo ""
echo "Charo Face Unlock has been uninstalled."
