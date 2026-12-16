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
# Installs binaries, ONNX models, pam_faceunlock.so, and faceunlockd.service.
# Does NOT modify /etc/pam.d/* automatically — use sudo ./setup.sh or review packaging/pam.d/* first.

set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
    echo "Please run as root: sudo ./packaging/install.sh" >&2
    exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_DIR="${ROOT_DIR}/target/release"

for artifact in faceunlockd faceunlock-ctl libpam_faceunlock.so; do
    if [[ ! -f "${RELEASE_DIR}/${artifact}" ]]; then
        echo "Missing ${RELEASE_DIR}/${artifact}. Run 'cargo build --release --workspace' first." >&2
        exit 1
    fi
done

install -Dm755 "${RELEASE_DIR}/faceunlockd" /usr/bin/faceunlockd
install -Dm755 "${RELEASE_DIR}/faceunlock-ctl" /usr/bin/faceunlock-ctl
if [[ -f "${RELEASE_DIR}/faceunlock-gui" ]]; then
    install -Dm755 "${RELEASE_DIR}/faceunlock-gui" /usr/bin/faceunlock-gui
    install -Dm644 "${ROOT_DIR}/packaging/charofaceunlock.desktop" /usr/share/applications/charofaceunlock.desktop
    if [[ -f "${ROOT_DIR}/Designs/Icon.png" ]]; then
        install -Dm644 "${ROOT_DIR}/Designs/Icon.png" /usr/share/icons/hicolor/512x512/apps/charofaceunlock.png
        if command -v gtk-update-icon-cache >/dev/null 2>&1; then
            gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
        fi
    fi
fi
install -Dm755 "${ROOT_DIR}/setup.sh" /usr/share/faceunlock/setup.sh

# Install bundled ONNX Runtime shared library if present next to release binaries.
if [[ -f "${RELEASE_DIR}/libonnxruntime.so" ]]; then
    install -Dm755 "${RELEASE_DIR}/libonnxruntime.so" /usr/lib/libonnxruntime.so
    ldconfig
fi

# Install PAM shared object (Arch/Fedora: /usr/lib/security, Debian/Ubuntu: /usr/lib/x86_64-linux-gnu/security).
PAM_DIR="/usr/lib/security"
if [[ -d /usr/lib/x86_64-linux-gnu/security && ! -d /usr/lib/security ]]; then
    PAM_DIR="/usr/lib/x86_64-linux-gnu/security"
fi
install -Dm755 "${RELEASE_DIR}/libpam_faceunlock.so" "${PAM_DIR}/pam_faceunlock.so"

# Install ONNX models to /usr/share/faceunlock/models/.
install -dm755 /usr/share/faceunlock/models
missing_models=0
for model in yunet.onnx minifasnet_v2.onnx minifasnet_v1se.onnx mobilefacenet.onnx facemesh.onnx; do
    if [[ -f "${ROOT_DIR}/models/${model}" ]]; then
        install -Dm644 "${ROOT_DIR}/models/${model}" "/usr/share/faceunlock/models/${model}"
    else
        echo "Warning: models/${model} not found; run './download_model.sh' first." >&2
        ((missing_models++)) || true
    fi
done

if (( missing_models > 0 )); then
    echo "Error: ${missing_models} required ONNX model(s) are missing in ${ROOT_DIR}/models/." >&2
    echo "Run './download_model.sh' and then re-run this installer." >&2
    exit 1
fi

# Install systemd unit and enable daemon.
install -Dm644 "${ROOT_DIR}/packaging/faceunlockd.service" /etc/systemd/system/faceunlockd.service
systemctl daemon-reload
systemctl enable --now faceunlockd.service

echo ""
echo "Installed CharoFaceUnlock!"
echo "Next steps:"
echo "  1. Enroll your face:    sudo faceunlock-ctl enroll \$SUDO_USER"
echo "  2. Verify daemon IPC:   sudo faceunlock-ctl ping && sudo faceunlock-ctl auth \$SUDO_USER"
echo "  3. Configure PAM:       sudo ./setup.sh"
echo "     (Keep an active root TTY open while testing /etc/pam.d/* changes!)"
