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

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SKIP_MODELS=false
SKIP_BUILD=false
SKIP_PAM=false
SKIP_ENROLL=false
NON_INTERACTIVE=false
MODE=""
TIMEOUT_MS=""
SERVICES_CSV=""

usage() {
    cat <<'EOF'
Usage: ./Install.sh [OPTIONS]

End-to-end installer for CharoFaceUnlock:
  1. Downloads and SHA-256 verifies the 5 required ONNX models (./download_model.sh)
  2. Builds all workspace crates in release mode (daemon, CLI, PAM module, GUI)
  3. Installs binaries, PAM shared library, desktop icon/launcher, models, and systemd daemon
  4. Configures Linux-PAM services via setup.sh (including KDE Plasma 6.8+ kde-face direct unlock)
  5. Offers first-time face enrollment if no profile exists yet

Run as your normal user (sudo will be requested only for system installation steps).

Options:
  --mode <passive-and-blink|blink|noblink>
                          Liveness mode passed to setup.sh
  --timeout <ms>          PAM timeout in ms passed to setup.sh (default: 5000)
  --services <list>       Comma-separated PAM services (e.g. kde,polkit-1,sudo)
  --skip-models           Skip ./download_model.sh
  --skip-build            Skip 'cargo build --release --workspace'
  --skip-pam              Install/update binaries & daemon only (do not edit /etc/pam.d/*)
  --skip-enroll           Skip the enrollment prompt
  -y, --yes               Non-interactive install with recommended defaults
  -h, --help              Show this help message

Examples:
  ./Install.sh                                  # Full interactive install
  ./Install.sh --skip-pam --skip-enroll         # Rebuild & update installed binaries/daemon only
  ./Install.sh -y --mode passive-and-blink      # Unattended install with defaults
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        --timeout)
            TIMEOUT_MS="${2:-}"
            shift 2
            ;;
        --services)
            SERVICES_CSV="${2:-}"
            shift 2
            ;;
        --skip-models)
            SKIP_MODELS=true
            shift
            ;;
        --skip-build)
            SKIP_BUILD=true
            shift
            ;;
        --skip-pam)
            SKIP_PAM=true
            shift
            ;;
        --skip-enroll)
            SKIP_ENROLL=true
            shift
            ;;
        -y|--yes)
            NON_INTERACTIVE=true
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

# Determine non-root owner when invoked via sudo so Cargo builds keep user ownership & toolchain.
BUILD_USER=""
TARGET_USER="${USER:-root}"
if [[ "${EUID}" -eq 0 && -n "${SUDO_USER:-}" && "${SUDO_USER}" != "root" ]]; then
    BUILD_USER="${SUDO_USER}"
    TARGET_USER="${SUDO_USER}"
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

# Preflight checks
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

echo "CharoFaceUnlock Installer"
echo "Workspace: ${ROOT_DIR}"
echo "Target user: ${TARGET_USER}"

# 1. Download & verify ONNX models
if [[ "${SKIP_MODELS}" == false ]]; then
    step "[1/5] Downloading and verifying ONNX models..."
    run_as_user "${ROOT_DIR}/download_model.sh"
else
    step "[1/5] Skipping model download (--skip-models)."
fi

# 2. Build all workspace crates in release mode
if [[ "${SKIP_BUILD}" == false ]]; then
    step "[2/5] Building CharoFaceUnlock workspace (release)..."
    run_as_user bash -lc "cd '${ROOT_DIR}' && cargo build --release --workspace"
else
    step "[2/5] Skipping release build (--skip-build)."
fi

# 3. Install binaries, PAM module, models, desktop icon/launcher, and systemd daemon
step "[3/5] Installing binaries, PAM module, desktop app, and faceunlockd service..."
run_as_root "${ROOT_DIR}/packaging/install.sh"
run_as_root systemctl restart faceunlockd.service

# 4. Configure PAM services
if [[ "${SKIP_PAM}" == false ]]; then
    step "[4/5] Configuring Linux-PAM services..."
    setup_args=("--skip-install" "--sync-services")
    [[ -n "${MODE}" ]] && setup_args+=("--mode" "${MODE}")
    [[ -n "${TIMEOUT_MS}" ]] && setup_args+=("--timeout" "${TIMEOUT_MS}")
    [[ -n "${SERVICES_CSV}" ]] && setup_args+=("--services" "${SERVICES_CSV}")
    [[ "${NON_INTERACTIVE}" == true ]] && setup_args+=("-y")

    if [[ "${NON_INTERACTIVE}" == false && -z "${MODE}" && -z "${SERVICES_CSV}" ]]; then
        # Interactive PAM setup via setup.sh menu
        run_as_root "${ROOT_DIR}/setup.sh" --skip-install
    else
        run_as_root "${ROOT_DIR}/setup.sh" "${setup_args[@]}"
    fi
else
    step "[4/5] Skipping PAM configuration (--skip-pam)."
fi

# 5. Optional first-time face enrollment
if [[ "${SKIP_ENROLL}" == false && "${TARGET_USER}" != "root" ]]; then
    step "[5/5] Checking face enrollment for '${TARGET_USER}'..."
    if run_as_root test -f "/var/lib/faceunlockd/users/${TARGET_USER}.bin"; then
        echo "  Profile already exists at /var/lib/faceunlockd/users/${TARGET_USER}.bin."
        echo "  Use 'faceunlock-gui' or 'sudo faceunlock-ctl enroll ${TARGET_USER} --glasses' to update."
    elif [[ "${NON_INTERACTIVE}" == true ]]; then
        echo "  No profile found yet. Enroll later via 'faceunlock-gui' or 'sudo faceunlock-ctl enroll ${TARGET_USER}'."
    else
        read -r -p "Enroll your face now via CLI? (Or choose 'n' to enroll visually in faceunlock-gui) [Y/n]: " enroll_ans
        if [[ "${enroll_ans:-Y}" =~ ^[Yy]$ ]]; then
            run_as_root /usr/bin/faceunlock-ctl enroll "${TARGET_USER}"
        fi
    fi
else
    step "[5/5] Skipping enrollment check."
fi

echo ""
echo "CharoFaceUnlock installation complete!"
if /usr/bin/faceunlock-ctl ping >/dev/null 2>&1; then
    echo "  Daemon IPC:  OK ($(/usr/bin/faceunlock-ctl ping))"
else
    echo "  Daemon IPC:  Check 'systemctl status faceunlockd'"
fi
echo "  Launch GUI:  faceunlock-gui (or open CharoFaceUnlock from your application menu)"
echo "  PAM tools:   sudo ./setup.sh   |   Rollback: sudo ./setup.sh --remove-pam"
