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
PAM_DIR="${CHARO_PAM_DIR:-/etc/pam.d}"
VENDOR_PAM_DIR="${CHARO_VENDOR_PAM_DIR:-/usr/lib/pam.d}"

ALL_CANDIDATE_SERVICES=("kde" "polkit-1" "sudo" "plasmalogin" "sddm")

MODE=""
TIMEOUT_MS="5000"
SERVICES_CSV=""
SYNC_SERVICES=false
SKIP_INSTALL=false
REMOVE_PAM=false
NON_INTERACTIVE=false

usage() {
    cat <<'EOF'
Usage: sudo ./setup.sh [OPTIONS]

Interactive numbered menu (or CLI flags) for CharoFaceUnlock installation and
safe, idempotent /etc/pam.d/* configuration.

Options:
  --mode <blink|noblink|passive-and-blink>
                          Liveness mode written to PAM configs
  --timeout <ms>          PAM face unlock timeout in ms (default: 5000)
  --services <list>       Comma-separated PAM services (e.g. kde,polkit-1,sudo)
  --sync-services         Also remove pam_faceunlock.so from any unselected PAM services
  --skip-install          Skip running packaging/install.sh (only update PAM files)
  --remove-pam            Remove pam_faceunlock.so from all configured PAM files
  -y, --yes               Non-interactive mode
  -h, --help              Show this help message

Examples:
  sudo ./setup.sh                                      # Numbered interactive menu
  sudo ./setup.sh --skip-install --mode noblink --services kde -y
  sudo ./setup.sh --remove-pam
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        --timeout)
            TIMEOUT_MS="${2:-5000}"
            shift 2
            ;;
        --services)
            SERVICES_CSV="${2:-}"
            shift 2
            ;;
        --sync-services)
            SYNC_SERVICES=true
            shift
            ;;
        --skip-install)
            SKIP_INSTALL=true
            shift
            ;;
        --remove-pam)
            REMOVE_PAM=true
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

if [[ "${EUID}" -ne 0 && "${PAM_DIR}" == "/etc/pam.d" ]]; then
    echo "Please run as root: sudo ./setup.sh" >&2
    exit 1
fi

if ! [[ "${TIMEOUT_MS}" =~ ^[0-9]+$ ]] || (( TIMEOUT_MS < 500 || TIMEOUT_MS > 30000 )); then
    echo "Error: --timeout must be an integer between 500 and 30000 (got '${TIMEOUT_MS}')." >&2
    exit 2
fi

mode_to_pam_arg() {
    case "$1" in
        blink)
            echo "blink"
            ;;
        noblink|passive|no-blink)
            echo "noblink"
            ;;
        passive-and-blink|both)
            echo "policy=passive-and-blink"
            ;;
        *)
            echo "Error: invalid mode '$1' (expected: blink, noblink, passive-and-blink)." >&2
            exit 2
            ;;
    esac
}

service_exists() {
    local svc="$1"
    [[ -f "${PAM_DIR}/${svc}" || -f "${VENDOR_PAM_DIR}/${svc}" ]]
}

supports_kde_face() {
    if [[ -n "${CHARO_KDE_FACE:-}" ]]; then
        [[ "${CHARO_KDE_FACE}" == "1" || "${CHARO_KDE_FACE}" == "true" ]]
        return $?
    fi
    local bin
    for bin in /usr/lib/kscreenlocker_greet /usr/libexec/kscreenlocker_greet /usr/lib/x86_64-linux-gnu/libexec/kscreenlocker_greet; do
        if [[ -f "${bin}" ]] && grep -aq 'kde-face' "${bin}" 2>/dev/null; then
            return 0
        fi
    done
    return 1
}

set_kde_face_config() {
    local enabled="$1"
    # Avoid mutating the real user's Plasma config during isolated CHARO_PAM_DIR dry runs.
    if [[ "${PAM_DIR}" != "/etc/pam.d" ]]; then
        echo "  [DRY-RUN]  kscreenlockerrc [Authenticators] Face=${enabled}"
        return 0
    fi

    local target_user="${SUDO_USER:-}"
    if [[ -z "${target_user}" && -n "${PKEXEC_UID:-}" ]]; then
        target_user="$(id -nu "${PKEXEC_UID}" 2>/dev/null || true)"
    fi
    if [[ -z "${target_user}" || "${target_user}" == "root" ]]; then
        echo "  [NOTE]     Run as your user: kwriteconfig6 --file kscreenlockerrc --group Authenticators --key Face ${enabled}"
        return 0
    fi

    if ! command -v kwriteconfig6 >/dev/null 2>&1; then
        echo "  [NOTE]     kwriteconfig6 not found; set [Authenticators] Face=${enabled} in ~${target_user}/.config/kscreenlockerrc"
        return 0
    fi

    if [[ "${enabled}" == "true" ]]; then
        sudo -u "${target_user}" kwriteconfig6 --file kscreenlockerrc --group Authenticators --key Face true
        echo "  [UPDATED]  ~${target_user}/.config/kscreenlockerrc -> [Authenticators] Face=true"
    else
        sudo -u "${target_user}" kwriteconfig6 --file kscreenlockerrc --group Authenticators --key Face --delete
        echo "  [REMOVED]  ~${target_user}/.config/kscreenlockerrc -> [Authenticators] Face"
    fi
}

apply_kde_face_service() {
    local pam_line="$1"
    local target="${PAM_DIR}/kde-face"

    mkdir -p "${PAM_DIR}"

    # Remove any legacy pam_faceunlock.so entry from /etc/pam.d/kde so face unlock does not run twice
    # or trigger kscreenlocker's interactive "Unlock" confirmation button.
    remove_from_pam_service "kde"

    local tmp
    tmp="$(mktemp)"
    cat > "${tmp}" <<EOF
#%PAM-1.0
# Managed by CharoFaceUnlock (setup.sh) for KDE Plasma 6.8+ native direct face unlock.
# Runs in parallel with ${PAM_DIR}/kde (password). Keep 'auth required pam_deny.so' so
# PAM_IGNORE (timeout, low light, spoof, or daemon offline) always fails closed here.

${pam_line}
auth       required     pam_deny.so
auth       required     pam_env.so

account    include      system-local-login
password   required     pam_deny.so
session    include      system-local-login
EOF
    chmod 644 "${tmp}"
    mv "${tmp}" "${target}"
    echo "  [UPDATED]  ${target} (native direct unlock) -> ${pam_line}"

    set_kde_face_config "true"
}

detect_available_services() {
    AVAILABLE_SERVICES=()
    for svc in "${ALL_CANDIDATE_SERVICES[@]}"; do
        if service_exists "${svc}"; then
            AVAILABLE_SERVICES+=("${svc}")
        fi
    done
}

remove_from_pam_service() {
    local svc="$1"
    local target="${PAM_DIR}/${svc}"
    local backup="${target}.charofaceunlock.bak"

    if [[ ! -f "${target}" ]]; then
        return 0
    fi
    if ! grep -q 'pam_faceunlock\.so' "${target}"; then
        return 0
    fi

    if [[ -f "${backup}" ]]; then
        cp -a "${backup}" "${target}"
        rm -f "${backup}"
        echo "  [RESTORED] ${target} from original backup"
    else
        local tmp
        tmp="$(mktemp)"
        grep -v 'pam_faceunlock\.so' "${target}" > "${tmp}"
        chmod 644 "${tmp}"
        mv "${tmp}" "${target}"
        echo "  [REMOVED]  pam_faceunlock.so from ${target}"
    fi
}

remove_all_pam() {
    echo "Removing pam_faceunlock.so from ${PAM_DIR}..."
    for svc in "${ALL_CANDIDATE_SERVICES[@]}"; do
        remove_from_pam_service "${svc}"
    done
    if [[ -f "${PAM_DIR}/kde-face" ]] && grep -q 'pam_faceunlock\.so' "${PAM_DIR}/kde-face"; then
        rm -f "${PAM_DIR}/kde-face"
        echo "  [REMOVED]  ${PAM_DIR}/kde-face"
        set_kde_face_config "false"
    fi
    echo "Done."
}

apply_to_pam_service() {
    local svc="$1"
    local pam_line="$2"

    if [[ "${svc}" == "kde-face" ]] || { [[ "${svc}" == "kde" ]] && supports_kde_face; }; then
        apply_kde_face_service "${pam_line}"
        return 0
    fi

    local target="${PAM_DIR}/${svc}"
    local vendor="${VENDOR_PAM_DIR}/${svc}"
    local backup="${target}.charofaceunlock.bak"

    mkdir -p "${PAM_DIR}"

    if [[ ! -f "${target}" ]]; then
        if [[ -f "${vendor}" ]]; then
            cp -a "${vendor}" "${target}"
            echo "  [COPIED]   ${vendor} -> ${target}"
        else
            echo "  [SKIP]     ${svc}: neither ${target} nor ${vendor} exists on this system."
            return 0
        fi
    fi

    # Save an untouched backup once before the very first CharoFaceUnlock modification.
    if [[ ! -f "${backup}" ]] && ! grep -q 'pam_faceunlock\.so' "${target}"; then
        cp -a "${target}" "${backup}"
    fi

    local tmp
    tmp="$(mktemp)"
    awk -v line="${pam_line}" '
        /pam_faceunlock\.so/ { next }
        !inserted && $1 ~ /^-?auth$/ {
            print line
            inserted = 1
        }
        { print }
        END {
            if (!inserted) {
                print line
            }
        }
    ' "${target}" > "${tmp}"

    chmod 644 "${tmp}"
    mv "${tmp}" "${target}"
    echo "  [UPDATED]  ${target} -> ${pam_line}"
}

prompt_liveness_mode() {
    echo ""
    echo "Select liveness mode for PAM authentication:"
    echo "  1) passive-and-blink — MiniFASNet + eye-point blink (layered protection, recommended)"
    echo "  2) blink             — eye-point blink only (photo-proof, glare-tolerant)"
    echo "  3) noblink           — hands-free passive MiniFASNet only (no blink)"
    read -r -p "Choice [1-3] (default: 1): " choice
    case "${choice:-1}" in
        1) MODE="passive-and-blink" ;;
        2) MODE="blink" ;;
        3) MODE="noblink" ;;
        *)
            echo "Invalid choice: ${choice}" >&2
            exit 2
            ;;
    esac
}

prompt_pam_services() {
    detect_available_services
    if [[ ${#AVAILABLE_SERVICES[@]} -eq 0 ]]; then
        echo "No supported PAM services found in ${PAM_DIR} or ${VENDOR_PAM_DIR}." >&2
        exit 1
    fi

    local desktop_list=()
    local desktop_sudo_list=()
    for svc in "kde" "polkit-1"; do
        service_exists "${svc}" && desktop_list+=("${svc}")
    done
    for svc in "kde" "polkit-1" "sudo"; do
        service_exists "${svc}" && desktop_sudo_list+=("${svc}")
    done

    echo ""
    echo "Select PAM services to configure (keep a root shell open when testing):"
    echo "  1) Desktop recommended (${desktop_list[*]:-none})"
    echo "  2) Desktop + terminal  (${desktop_sudo_list[*]:-none})"
    echo "  3) All detected        (${AVAILABLE_SERVICES[*]})"
    echo "  4) Custom selection"
    read -r -p "Choice [1-4] (default: 1): " svc_choice

    SELECTED_SERVICES=()
    case "${svc_choice:-1}" in
        1)
            SELECTED_SERVICES=("${desktop_list[@]}")
            ;;
        2)
            SELECTED_SERVICES=("${desktop_sudo_list[@]}")
            ;;
        3)
            SELECTED_SERVICES=("${AVAILABLE_SERVICES[@]}")
            ;;
        4)
            echo ""
            echo "Available PAM services:"
            local i=1
            for svc in "${AVAILABLE_SERVICES[@]}"; do
                echo "  ${i}) ${svc}"
                ((i++))
            done
            read -r -p "Enter numbers separated by spaces (e.g. 1 2): " nums
            for num in ${nums//,/ }; do
                if [[ "${num}" =~ ^[0-9]+$ ]] && (( num >= 1 && num <= ${#AVAILABLE_SERVICES[@]} )); then
                    SELECTED_SERVICES+=("${AVAILABLE_SERVICES[$((num - 1))]}")
                else
                    echo "Invalid service number: ${num}" >&2
                    exit 2
                fi
            done
            ;;
        *)
            echo "Invalid choice: ${svc_choice}" >&2
            exit 2
            ;;
    esac
}

run_enroll_menu() {
    local target_user="${SUDO_USER:-root}"
    echo ""
    echo "Face enrollment for '${target_user}':"
    echo "  1) Enroll standard + prompt for glasses"
    echo "  2) Add / update glasses appearance only"
    echo "  3) List enrolled profiles"
    read -r -p "Choice [1-3] (default: 1): " e_choice
    case "${e_choice:-1}" in
        1) faceunlock-ctl enroll "${target_user}" ;;
        2) faceunlock-ctl enroll "${target_user}" --glasses ;;
        3) faceunlock-ctl list ;;
        *)
            echo "Invalid choice: ${e_choice}" >&2
            exit 2
            ;;
    esac
}

if [[ "${REMOVE_PAM}" == true ]]; then
    remove_all_pam
    exit 0
fi

# Interactive main menu when invoked standalone without --skip-install or explicit CLI flags.
HAS_SOURCE_INSTALLER=false
if [[ -x "${ROOT_DIR}/packaging/install.sh" ]]; then
    HAS_SOURCE_INSTALLER=true
fi

if [[ "${NON_INTERACTIVE}" == false && "${SKIP_INSTALL}" == false && -z "${MODE}" && -z "${SERVICES_CSV}" ]]; then
    echo "=== Charo Face Unlock Setup ==="
    if [[ "${HAS_SOURCE_INSTALLER}" == true ]]; then
        echo "  1) Full setup (install/update binaries & models + configure PAM)"
    else
        echo "  1) Configure PAM services & liveness mode"
    fi
    echo "  2) Switch PAM liveness mode (blink / noblink / passive-and-blink)"
    echo "  3) Enroll or manage face profile (with/without glasses)"
    echo "  4) Remove Charo Face Unlock from ${PAM_DIR}"
    echo "  5) Exit"
    read -r -p "Choice [1-5] (default: 1): " action
    case "${action:-1}" in
        1)
            if [[ "${HAS_SOURCE_INSTALLER}" == false ]]; then
                SKIP_INSTALL=true
            fi
            ;;
        2)
            SKIP_INSTALL=true
            ;;
        3)
            run_enroll_menu
            exit 0
            ;;
        4)
            remove_all_pam
            exit 0
            ;;
        5)
            exit 0
            ;;
        *)
            echo "Invalid choice: ${action}" >&2
            exit 2
            ;;
    esac
fi

if [[ "${SKIP_INSTALL}" == false && "${HAS_SOURCE_INSTALLER}" == true ]]; then
    if ! "${ROOT_DIR}/download_model.sh" --verify >/dev/null 2>&1; then
        echo "Missing or incomplete ONNX models in ${ROOT_DIR}/models/; running ./download_model.sh..."
        "${ROOT_DIR}/download_model.sh"
    fi
    "${ROOT_DIR}/packaging/install.sh"
    systemctl restart charoface
fi

if [[ -z "${MODE}" ]]; then
    if [[ "${NON_INTERACTIVE}" == true ]]; then
        MODE="passive-and-blink"
    else
        prompt_liveness_mode
    fi
fi

PAM_MODE_ARG="$(mode_to_pam_arg "${MODE}")"
PAM_LINE="auth       sufficient   pam_faceunlock.so timeout=${TIMEOUT_MS} ${PAM_MODE_ARG}"

SELECTED_SERVICES=()
if [[ -n "${SERVICES_CSV}" ]]; then
    IFS=',' read -ra SELECTED_SERVICES <<< "${SERVICES_CSV}"
elif [[ "${NON_INTERACTIVE}" == true ]]; then
    for svc in "kde" "polkit-1"; do
        service_exists "${svc}" && SELECTED_SERVICES+=("${svc}")
    done
else
    prompt_pam_services
fi

if [[ ${#SELECTED_SERVICES[@]} -eq 0 ]]; then
    echo "No PAM services selected; nothing modified."
    exit 0
fi

echo ""
echo "Applying PAM configuration (${PAM_MODE_ARG}, timeout=${TIMEOUT_MS}ms):"
for svc in "${SELECTED_SERVICES[@]}"; do
    svc_trimmed="${svc// /}"
    [[ -n "${svc_trimmed}" ]] && apply_to_pam_service "${svc_trimmed}" "${PAM_LINE}"
done

if [[ "${SYNC_SERVICES}" == true ]]; then
    for candidate in "${ALL_CANDIDATE_SERVICES[@]}"; do
        is_selected=false
        for svc in "${SELECTED_SERVICES[@]}"; do
            svc_trimmed="${svc// /}"
            if [[ "${svc_trimmed}" == "${candidate}" ]] || { [[ "${candidate}" == "kde" && "${svc_trimmed}" == "kde-face" ]]; }; then
                is_selected=true
                break
            fi
        done
        if [[ "${is_selected}" == false ]]; then
            remove_from_pam_service "${candidate}"
            if [[ "${candidate}" == "kde" && -f "${PAM_DIR}/kde-face" ]] && grep -q 'pam_faceunlock\.so' "${PAM_DIR}/kde-face"; then
                rm -f "${PAM_DIR}/kde-face"
                echo "  [REMOVED]  ${PAM_DIR}/kde-face"
                set_kde_face_config "false"
            fi
        fi
    done
fi

echo ""
echo "Setup complete! Re-run 'sudo ./setup.sh' anytime to switch modes or remove PAM entries."
