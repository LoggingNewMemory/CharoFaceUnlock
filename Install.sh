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
# Source installer for Charo Face Unlock.
# Downloads models, builds the Rust workspace, installs binaries & service,
# and lets the user configure everything visually in Charo Face Unlock (GUI).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SKIP_MODELS=false
SKIP_BUILD=false

usage() {
    cat <<'EOF'
Usage: ./Install.sh [OPTIONS]

Builds and installs Charo Face Unlock from source:
  1. Downloads and SHA-256 verifies the 7 required ONNX models (./download_model.sh)
  2. Builds all workspace crates in release mode (daemon, CLI, PAM module, GUI)
  3. Installs binaries, PAM module, desktop app, licenses, models, and charoface.service

After installation, open "Charo Face Unlock" from your app menu (or run 'charoface-gui')
to set up your face and choose where to enable Face Unlock.

Options:
  --skip-models   Skip ./download_model.sh
  --skip-build    Skip 'cargo build --release --workspace'
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-models)
            SKIP_MODELS=true
            shift
            ;;
        --skip-build)
            SKIP_BUILD=true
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

BUILD_USER=""
if [[ "${EUID}" -eq 0 && -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
    BUILD_USER="${SUDO_USER}"
fi

run_as_user() {
    if [[ -n "${BUILD_USER}" ]]; then
        sudo -u "${BUILD_USER}" -- env "PATH=${PATH}" "$@"
    else
        "$@"
    fi
}

run_as_root() {
    if [[ "${EUID}" -eq 0 ]]; then
        "$@"
    else
        sudo "$@"
    fi
}

step() {
    echo ""
    echo "==> $1"
}

if [[ "${SKIP_BUILD}" == false ]]; then
    if ! run_as_user bash -lc 'command -v cargo >/dev/null 2>&1'; then
        echo "Error: 'cargo' not found. Install the Rust toolchain (https://rustup.rs) first." >&2
        exit 1
    fi
fi

if [[ "${EUID}" -ne 0 ]] && ! command -v sudo >/dev/null 2>&1; then
    echo "Error: 'sudo' is required to install system binaries, PAM modules, and systemd units." >&2
    exit 1
fi

echo "Charo Face Unlock Installer"

if [[ "${SKIP_MODELS}" == false ]]; then
    step "[1/3] Downloading and verifying ONNX models..."
    run_as_user "${ROOT_DIR}/download_model.sh"
else
    step "[1/3] Skipping model download (--skip-models)."
fi

if [[ "${SKIP_BUILD}" == false ]]; then
    step "[2/3] Building Charo Face Unlock (release)..."
    run_as_user bash -lc "cd '${ROOT_DIR}' && cargo build --release --workspace"
else
    step "[2/3] Skipping release build (--skip-build)."
fi

step "[3/3] Installing binaries, desktop app, models, and charoface service..."
run_as_root "${ROOT_DIR}/packaging/install.sh"
run_as_root systemctl restart charoface.service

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
