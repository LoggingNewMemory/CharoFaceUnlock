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
# Simple pre-built GitHub Release installer for Charo Face Unlock.
# Installs binaries, PAM module, desktop app, licenses, and SHA-256 verified
# ONNX models while preserving any existing user profiles in /var/lib/charoface/.
# Users configure their face profile and unlock services directly in Charo Face Unlock (GUI).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKIP_VERIFY=false

usage() {
    cat <<'EOF'
Usage: sudo ./install.sh [OPTIONS]

Installs Charo Face Unlock on your system:
  1. Verifies release archive integrity against SHA256SUMS
  2. Installs binaries, PAM module, desktop app, licenses, and uninstall.sh
  3. Downloads/verifies the 7 ONNX models in /usr/share/faceunlock/models/ (root:root, 0644)
  4. Enables and starts the background charoface service

After installation, open "Charo Face Unlock" from your application menu
(or run 'charoface-gui') to enroll your face and choose where to enable Face Unlock.

Options:
  --skip-verify   Skip SHA256SUMS archive verification
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-verify)
            SKIP_VERIFY=true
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

echo "Installing Charo Face Unlock..."

# 1. Verify release archive checksums
if [[ "${SKIP_VERIFY}" == false && -f "${ROOT_DIR}/SHA256SUMS" ]]; then
    echo ""
    echo "==> [1/4] Verifying release files..."
    (cd "${ROOT_DIR}" && sha256sum -c SHA256SUMS --quiet)
else
    echo ""
    echo "==> [1/4] Skipping checksum verification."
fi

# Clean up legacy faceunlockd / faceunlock-gui and migrate profiles safely
if systemctl list-unit-files faceunlockd.service >/dev/null 2>&1; then
    systemctl disable --now faceunlockd.service >/dev/null 2>&1 || true
    rm -f /etc/systemd/system/faceunlockd.service
fi
rm -f /usr/bin/faceunlockd /usr/bin/faceunlock-gui

if [[ -d /var/lib/faceunlockd/users ]]; then
    install -o root -g root -dm700 /var/lib/charoface /var/lib/charoface/users
    for prof in /var/lib/faceunlockd/users/*.bin; do
        if [[ -f "${prof}" ]]; then
            base="$(basename "${prof}")"
            if [[ ! -f "/var/lib/charoface/users/${base}" ]]; then
                cp -a "${prof}" "/var/lib/charoface/users/${base}"
                chown root:root "/var/lib/charoface/users/${base}"
                chmod 600 "/var/lib/charoface/users/${base}"
            fi
        fi
    done
    rm -rf /var/lib/faceunlockd
fi

# Ensure profile directory exists without touching existing enrolled face data
install -o root -g root -dm700 /var/lib/charoface /var/lib/charoface/users

# 2. Install binaries, PAM module, desktop app, helper scripts, and licenses
echo ""
echo "==> [2/4] Installing Charo Face Unlock binaries and desktop app..."
install -o root -g root -Dm755 "${ROOT_DIR}/bin/charoface" /usr/bin/charoface
install -o root -g root -Dm755 "${ROOT_DIR}/bin/faceunlock-ctl" /usr/bin/faceunlock-ctl
if [[ -f "${ROOT_DIR}/bin/charoface-gui" ]]; then
    install -o root -g root -Dm755 "${ROOT_DIR}/bin/charoface-gui" /usr/bin/charoface-gui
    install -o root -g root -Dm644 "${ROOT_DIR}/share/charofaceunlock.desktop" /usr/share/applications/charofaceunlock.desktop
    if [[ -f "${ROOT_DIR}/share/charofaceunlock.png" ]]; then
        install -o root -g root -Dm644 "${ROOT_DIR}/share/charofaceunlock.png" /usr/share/icons/hicolor/512x512/apps/charofaceunlock.png
        if command -v gtk-update-icon-cache >/dev/null 2>&1; then
            gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
        fi
    fi
    if command -v update-desktop-database >/dev/null 2>&1; then
        update-desktop-database -q /usr/share/applications || true
    fi
fi

PAM_DIR="/usr/lib/security"
if [[ -d /usr/lib/x86_64-linux-gnu/security && ! -d /usr/lib/security ]]; then
    PAM_DIR="/usr/lib/x86_64-linux-gnu/security"
fi
install -o root -g root -Dm755 "${ROOT_DIR}/lib/pam_faceunlock.so" "${PAM_DIR}/pam_faceunlock.so"

install -o root -g root -dm755 /usr/share/faceunlock /usr/share/faceunlock/models /usr/share/faceunlock/LICENSES
install -o root -g root -Dm755 "${ROOT_DIR}/setup.sh" /usr/share/faceunlock/setup.sh
install -o root -g root -Dm755 "${ROOT_DIR}/uninstall.sh" /usr/share/faceunlock/uninstall.sh
install -o root -g root -Dm755 "${ROOT_DIR}/download_model.sh" /usr/share/faceunlock/download_model.sh
for doc in LICENSE MODELS.md CREDITS.md; do
    if [[ -f "${ROOT_DIR}/${doc}" ]]; then
        install -o root -g root -Dm644 "${ROOT_DIR}/${doc}" "/usr/share/faceunlock/${doc}"
    fi
done
if [[ -d "${ROOT_DIR}/LICENSES" ]]; then
    for lic in "${ROOT_DIR}/LICENSES/"*; do
        if [[ -f "${lic}" ]]; then
            install -o root -g root -Dm644 "${lic}" "/usr/share/faceunlock/LICENSES/$(basename "${lic}")"
        fi
    done
fi

# 3. Install bundled models (if present) or fetch missing models with SHA-256 verification
echo ""
echo "==> [3/4] Installing and verifying ONNX models..."
ALL_MODELS=(
    yunet.onnx
    minifasnet_v2.onnx
    minifasnet_v1se.onnx
    mobilefacenet.onnx
    facemesh.onnx
    eye_state.onnx
    face_attrib_net.onnx
)
for model in "${ALL_MODELS[@]}"; do
    if [[ -f "${ROOT_DIR}/models/${model}" ]]; then
        install -o root -g root -Dm644 "${ROOT_DIR}/models/${model}" "/usr/share/faceunlock/models/${model}"
    fi
done

if ! /usr/share/faceunlock/download_model.sh --verify --dir /usr/share/faceunlock/models >/dev/null 2>&1; then
    /usr/share/faceunlock/download_model.sh --dir /usr/share/faceunlock/models
fi

chown -R root:root /usr/share/faceunlock/models
chmod 755 /usr/share/faceunlock/models
chmod 644 /usr/share/faceunlock/models/*.onnx

# 4. Enable and start background service
echo ""
echo "==> [4/4] Starting background service..."
install -o root -g root -Dm644 "${ROOT_DIR}/share/charoface.service" /etc/systemd/system/charoface.service
systemctl daemon-reload
systemctl enable charoface.service >/dev/null 2>&1 || true
systemctl restart charoface.service

ping_out=""
for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ping_out="$(/usr/bin/faceunlock-ctl ping 2>/dev/null)"; then
        break
    fi
    sleep 0.15
done

echo ""
echo "Charo Face Unlock is installed!"
if [[ -n "${ping_out}" ]]; then
    echo "  Service:   Running"
else
    echo "  Service:   Check 'systemctl status charoface'"
fi
echo "  Next step: Open 'Charo Face Unlock' from your app menu (or run 'charoface-gui')"
echo "             to set up your face and choose where to enable Face Unlock."
echo "  Uninstall: sudo /usr/share/faceunlock/uninstall.sh"
