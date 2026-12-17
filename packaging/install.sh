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
# Installs binaries, ONNX models, pam_faceunlock.so, and charoface.service.
# Does NOT modify /etc/pam.d/* automatically — use sudo ./setup.sh or review packaging/pam.d/* first.

set -euo pipefail

if [[ "${EUID}" -ne 0 ]]; then
    echo "Please run as root: sudo ./packaging/install.sh" >&2
    exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RELEASE_DIR="${ROOT_DIR}/target/release"

for artifact in charoface faceunlock-ctl libpam_faceunlock.so; do
    if [[ ! -f "${RELEASE_DIR}/${artifact}" ]]; then
        echo "Missing ${RELEASE_DIR}/${artifact}. Run 'cargo build --release --workspace' first." >&2
        exit 1
    fi
done

# Clean up legacy faceunlockd / faceunlock-gui installation and migrate enrolled user profiles.
if systemctl list-unit-files faceunlockd.service >/dev/null 2>&1; then
    systemctl disable --now faceunlockd.service >/dev/null 2>&1 || true
    rm -f /etc/systemd/system/faceunlockd.service
fi
rm -f /usr/bin/faceunlockd /usr/bin/faceunlock-gui

if [[ -d /var/lib/faceunlockd/users ]]; then
    install -dm700 /var/lib/charoface /var/lib/charoface/users
    for prof in /var/lib/faceunlockd/users/*.bin; do
        if [[ -f "${prof}" ]]; then
            base="$(basename "${prof}")"
            if [[ ! -f "/var/lib/charoface/users/${base}" ]]; then
                cp -a "${prof}" "/var/lib/charoface/users/${base}"
                chmod 600 "/var/lib/charoface/users/${base}"
                echo "Migrated enrolled profile: ${base} -> /var/lib/charoface/users/${base}"
            fi
        fi
    done
    rm -rf /var/lib/faceunlockd
fi

install -o root -g root -Dm755 "${RELEASE_DIR}/charoface" /usr/bin/charoface
install -o root -g root -Dm755 "${RELEASE_DIR}/faceunlock-ctl" /usr/bin/faceunlock-ctl
if [[ -f "${RELEASE_DIR}/charoface-gui" ]]; then
    install -o root -g root -Dm755 "${RELEASE_DIR}/charoface-gui" /usr/bin/charoface-gui
    install -o root -g root -Dm644 "${ROOT_DIR}/packaging/charofaceunlock.desktop" /usr/share/applications/charofaceunlock.desktop
    if [[ -f "${ROOT_DIR}/Designs/Icon.png" ]]; then
        install -o root -g root -Dm644 "${ROOT_DIR}/Designs/Icon.png" /usr/share/icons/hicolor/512x512/apps/charofaceunlock.png
        if command -v gtk-update-icon-cache >/dev/null 2>&1; then
            gtk-update-icon-cache -q -t -f /usr/share/icons/hicolor || true
        fi
    fi
fi
install -o root -g root -dm755 /usr/share/faceunlock /usr/share/faceunlock/models /usr/share/faceunlock/LICENSES
install -o root -g root -Dm755 "${ROOT_DIR}/setup.sh" /usr/share/faceunlock/setup.sh
if [[ -f "${ROOT_DIR}/uninstall.sh" ]]; then
    install -o root -g root -Dm755 "${ROOT_DIR}/uninstall.sh" /usr/share/faceunlock/uninstall.sh
fi
if [[ -f "${ROOT_DIR}/download_model.sh" ]]; then
    install -o root -g root -Dm755 "${ROOT_DIR}/download_model.sh" /usr/share/faceunlock/download_model.sh
fi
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

# Install bundled ONNX Runtime shared library if present next to release binaries.
if [[ -f "${RELEASE_DIR}/libonnxruntime.so" ]]; then
    install -o root -g root -Dm755 "${RELEASE_DIR}/libonnxruntime.so" /usr/lib/libonnxruntime.so
    ldconfig
fi

# Install PAM shared object (Arch/Fedora: /usr/lib/security, Debian/Ubuntu: /usr/lib/x86_64-linux-gnu/security).
PAM_DIR="/usr/lib/security"
if [[ -d /usr/lib/x86_64-linux-gnu/security && ! -d /usr/lib/security ]]; then
    PAM_DIR="/usr/lib/x86_64-linux-gnu/security"
fi
install -o root -g root -Dm755 "${RELEASE_DIR}/libpam_faceunlock.so" "${PAM_DIR}/pam_faceunlock.so"

# Install ONNX models to /usr/share/faceunlock/models/ (locked root:root, 0644).
missing_models=0
for model in yunet.onnx minifasnet_v2.onnx minifasnet_v1se.onnx mobilefacenet.onnx facemesh.onnx eye_state.onnx face_attrib_net.onnx; do
    if [[ -f "${ROOT_DIR}/models/${model}" ]]; then
        install -o root -g root -Dm644 "${ROOT_DIR}/models/${model}" "/usr/share/faceunlock/models/${model}"
    else
        echo "Warning: models/${model} not found; run './download_model.sh' first." >&2
        ((missing_models++)) || true
    fi
done
chown -R root:root /usr/share/faceunlock/models
chmod 755 /usr/share/faceunlock/models

if (( missing_models > 0 )); then
    echo "Error: ${missing_models} required ONNX model(s) are missing in ${ROOT_DIR}/models/." >&2
    echo "Run './download_model.sh' and then re-run this installer." >&2
    exit 1
fi

# Install systemd unit and enable daemon.
install -Dm644 "${ROOT_DIR}/packaging/charoface.service" /etc/systemd/system/charoface.service
systemctl daemon-reload
systemctl enable --now charoface.service

echo ""
echo "Installed CharoFaceUnlock!"
echo "Next steps:"
echo "  1. Enroll your face:    sudo faceunlock-ctl enroll \$SUDO_USER"
echo "  2. Verify daemon IPC:   sudo faceunlock-ctl ping && sudo faceunlock-ctl auth \$SUDO_USER"
echo "  3. Configure PAM:       sudo ./setup.sh"
echo "     (Keep an active root TTY open while testing /etc/pam.d/* changes!)"
