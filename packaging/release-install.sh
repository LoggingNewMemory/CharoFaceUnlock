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
# Pre-built GitHub Release installer for Charo Face Unlock.
# Installs binaries, PAM module, systemd daemon, desktop entry, licenses,
# and SHA-256 verified ONNX models (bundled or fetched from upstream) while
# preserving any existing enrolled user profiles in /var/lib/charoface/.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SKIP_PAM=false
SKIP_VERIFY=false
NON_INTERACTIVE=false
MODE=""
TIMEOUT_MS=""
SERVICES_CSV=""

usage() {
    cat <<'EOF'
Usage: sudo ./install.sh [OPTIONS]

Installs Charo Face Unlock from this pre-built release archive:
  1. Verifies release archive integrity against SHA256SUMS
  2. Installs binaries, PAM shared library, desktop icon/launcher, licenses, and uninstall.sh
  3. Installs and locks ONNX models in /usr/share/faceunlock/models/ (root:root, mode 0644),
     fetching any models not bundled in this archive via ./download_model.sh
  4. Enables and starts charoface.service (preserving /var/lib/charoface/ user profiles)
  5. Configures Linux-PAM services via setup.sh (interactive menu by default)

Options:
  --mode <passive-and-blink|blink|noblink>
                          Liveness mode passed to setup.sh
  --timeout <ms>          PAM timeout in ms passed to setup.sh (default: 5000)
  --services <list>       Comma-separated PAM services (e.g. kde,polkit-1,sudo)
  --skip-pam              Install/update binaries, models & daemon only (do not edit /etc/pam.d/*)
  --skip-verify           Skip SHA256SUMS archive verification
  -y, --yes               Non-interactive install with recommended defaults
  -h, --help              Show this help message

Examples:
  sudo ./install.sh                                  # Interactive install
  sudo ./install.sh --skip-pam                       # Upgrade binaries & daemon only
  sudo ./install.sh -y --mode passive-and-blink      # Unattended install with defaults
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
        --skip-pam)
            SKIP_PAM=true
            shift
            ;;
        --skip-verify)
            SKIP_VERIFY=true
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

if [[ "${EUID}" -ne 0 ]]; then
    echo "Please run as root: sudo $0 $*" >&2
    exit 1
fi

echo "Charo Face Unlock Release Installer"

# 1. Verify release archive checksums
if [[ "${SKIP_VERIFY}" == false && -f "${ROOT_DIR}/SHA256SUMS" ]]; then
    echo ""
    echo "==> [1/5] Verifying release file checksums (SHA256SUMS)..."
    (cd "${ROOT_DIR}" && sha256sum -c SHA256SUMS --quiet)
    echo "    All release files verified."
else
    echo ""
    echo "==> [1/5] Skipping SHA256SUMS verification."
fi

# 2. Clean up legacy faceunlockd / faceunlock-gui and migrate profiles safely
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
                echo "    Migrated enrolled profile: ${base}"
            fi
        fi
    done
    rm -rf /var/lib/faceunlockd
fi

# Ensure profile directory exists without touching existing user data
install -o root -g root -dm700 /var/lib/charoface /var/lib/charoface/users

# 3. Install binaries, PAM module, desktop integration, helper scripts, and license notices
echo ""
echo "==> [2/5] Installing binaries, PAM module, desktop app, and license notices..."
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

# 4. Install bundled models (if present) and fetch any remaining models with SHA-256 verification
echo ""
echo "==> [3/5] Installing and verifying ONNX models in /usr/share/faceunlock/models/..."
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

# Download any missing models (e.g. mobilefacenet.onnx in clean releases) and verify all 7 SHA-256 hashes.
if ! /usr/share/faceunlock/download_model.sh --verify --dir /usr/share/faceunlock/models >/dev/null 2>&1; then
    /usr/share/faceunlock/download_model.sh --dir /usr/share/faceunlock/models
fi

# Lock model directory & files to root:root read-only (0644) so non-root processes cannot tamper with weights.
chown -R root:root /usr/share/faceunlock/models
chmod 755 /usr/share/faceunlock/models
chmod 644 /usr/share/faceunlock/models/*.onnx

# 5. Install and restart systemd service
echo ""
echo "==> [4/5] Enabling and starting charoface.service..."
install -o root -g root -Dm644 "${ROOT_DIR}/share/charoface.service" /etc/systemd/system/charoface.service
systemctl daemon-reload
systemctl enable charoface.service >/dev/null 2>&1 || true
systemctl restart charoface.service

# 6. Configure PAM services
if [[ "${SKIP_PAM}" == false ]]; then
    echo ""
    echo "==> [5/5] Configuring Linux-PAM services..."
    setup_args=("--skip-install" "--sync-services")
    [[ -n "${MODE}" ]] && setup_args+=("--mode" "${MODE}")
    [[ -n "${TIMEOUT_MS}" ]] && setup_args+=("--timeout" "${TIMEOUT_MS}")
    [[ -n "${SERVICES_CSV}" ]] && setup_args+=("--services" "${SERVICES_CSV}")
    [[ "${NON_INTERACTIVE}" == true ]] && setup_args+=("-y")

    if [[ "${NON_INTERACTIVE}" == false && -z "${MODE}" && -z "${SERVICES_CSV}" ]]; then
        /usr/share/faceunlock/setup.sh --skip-install
    else
        /usr/share/faceunlock/setup.sh "${setup_args[@]}"
    fi
else
    echo ""
    echo "==> [5/5] Skipping PAM configuration (--skip-pam)."
fi

echo ""
echo "Charo Face Unlock installed successfully!"
ping_out=""
for _ in 1 2 3 4 5 6 7 8 9 10; do
    if ping_out="$(/usr/bin/faceunlock-ctl ping 2>/dev/null)"; then
        break
    fi
    sleep 0.15
done
if [[ -n "${ping_out}" ]]; then
    echo "  Service:    Running (${ping_out})"
else
    echo "  Service:    Check 'systemctl status charoface'"
fi
echo "  Open app:   charoface-gui (or launch 'Charo Face Unlock' from your application menu)"
echo "  Uninstall:  sudo /usr/share/faceunlock/uninstall.sh"
