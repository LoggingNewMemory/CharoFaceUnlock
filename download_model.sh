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
MODELS_DIR="${ROOT_DIR}/models"
FORCE=false
VERIFY_ONLY=false

usage() {
    cat <<'EOF'
Usage: ./download_model.sh [OPTIONS]

Downloads and verifies (SHA-256) the 7 pre-trained ONNX models required by
CharoFaceUnlock (~62 MB total):
  - yunet.onnx           (Face detection + 5-point landmarks, ~228 KB)
  - minifasnet_v2.onnx   (Passive anti-spoofing 2.7x crop, ~1.7 MB)
  - minifasnet_v1se.onnx (Passive anti-spoofing 4.0x crop, ~1.7 MB)
  - mobilefacenet.onnx   (512-d ArcFace face embeddings, ~13 MB)
  - facemesh.onnx        (MediaPipe 468-pt landmarks for enrollment head pose, ~2.4 MB)
  - eye_state.onnx       (MRL Eye open/closed CNN for glare-resistant blink auth, ~660 KB)
  - face_attrib_net.onnx (Qualcomm FaceAttribNet for enrollment glasses detection, ~42 MB)

Options:
  --dir <path>   Destination directory (default: ./models)
  --force        Re-download all models even if valid copies already exist
  --verify       Verify existing model checksums without downloading
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)
            MODELS_DIR="${2:-}"
            if [[ -z "${MODELS_DIR}" ]]; then
                echo "Error: --dir requires a path argument." >&2
                exit 2
            fi
            shift 2
            ;;
        --force)
            FORCE=true
            shift
            ;;
        --verify)
            VERIFY_ONLY=true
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

# Format: "filename|sha256|url"
MODELS=(
    "yunet.onnx|8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4|https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    "minifasnet_v2.onnx|d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b|https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/minifasnet_v2.onnx"
    "minifasnet_v1se.onnx|ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676|https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV1SE.onnx"
    "mobilefacenet.onnx|9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f|https://huggingface.co/deepghs/insightface/resolve/main/buffalo_s/w600k_mbf.onnx"
    "facemesh.onnx|3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f|https://github.com/yakhyo/mediapipe-face-mesh-onnx/releases/download/weights/face_mesh_Nx3x192x192.onnx"
    "eye_state.onnx|1442d1419fe718e055cb080951d404b00bc934c7f5cf9a69c505783726a0d35e|https://huggingface.co/ankitkpandey/eyeguard/resolve/main/eye_state.onnx"
    "face_attrib_net.onnx|1bf7c6453bec2fb28e0830f3a76dceb9ffd020124f87b28da5355940a7bc6e48|https://github.com/yakhyo/face-attribute/releases/download/weights/face_attrib_net.onnx"
)

compute_sha256() {
    local file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "${file}" | awk '{print $1}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "${file}" | awk '{print $1}'
    else
        echo "Error: neither 'sha256sum' nor 'shasum' is installed." >&2
        exit 1
    fi
}

download_file() {
    local url="$1"
    local dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fSL --retry 3 --retry-delay 2 --progress-bar "${url}" -o "${dest}"
    elif command -v wget >/dev/null 2>&1; then
        wget -q --show-progress --tries=3 -O "${dest}" "${url}"
    else
        echo "Error: neither 'curl' nor 'wget' is installed." >&2
        exit 1
    fi
}

mkdir -p "${MODELS_DIR}"

failures=0
for entry in "${MODELS[@]}"; do
    IFS='|' read -r filename expected_sha url <<< "${entry}"
    target="${MODELS_DIR}/${filename}"

    if [[ "${VERIFY_ONLY}" == true ]]; then
        if [[ ! -f "${target}" ]]; then
            echo "[MISSING]  ${filename}"
            ((failures++)) || true
            continue
        fi
        actual_sha="$(compute_sha256 "${target}")"
        if [[ "${actual_sha}" == "${expected_sha}" ]]; then
            echo "[OK]       ${filename}"
        else
            echo "[MISMATCH] ${filename} (expected ${expected_sha}, got ${actual_sha})" >&2
            ((failures++)) || true
        fi
        continue
    fi

    if [[ "${FORCE}" == false && -f "${target}" ]]; then
        actual_sha="$(compute_sha256 "${target}")"
        if [[ "${actual_sha}" == "${expected_sha}" ]]; then
            echo "[SKIP]     ${filename} (already exists and SHA-256 matches)"
            continue
        else
            echo "[RE-FETCH] ${filename} (checksum mismatch, downloading fresh copy)"
        fi
    fi

    echo "[FETCH]    ${filename} <- ${url}"
    tmp="${target}.part"
    rm -f "${tmp}"
    if ! download_file "${url}" "${tmp}"; then
        rm -f "${tmp}"
        echo "[ERROR]    Failed to download ${filename}" >&2
        ((failures++)) || true
        continue
    fi

    actual_sha="$(compute_sha256 "${tmp}")"
    if [[ "${actual_sha}" != "${expected_sha}" ]]; then
        rm -f "${tmp}"
        echo "[ERROR]    SHA-256 mismatch for ${filename}:" >&2
        echo "             expected: ${expected_sha}" >&2
        echo "             actual:   ${actual_sha}" >&2
        ((failures++)) || true
        continue
    fi

    mv "${tmp}" "${target}"
    chmod 644 "${target}"
    echo "[VERIFIED] ${filename} ($(du -h "${target}" | cut -f1))"
done

if (( failures > 0 )); then
    echo ""
    echo "${failures} model(s) failed verification." >&2
    exit 1
fi

echo ""
echo "All 7 ONNX models are ready in ${MODELS_DIR}."
