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
# Builds a zstd-compressed GitHub Release archive (.tar.zst) + SHA-256 manifest.
#
# Model bundling modes:
#   default (recommended for public GitHub Releases):
#     Code + binaries + LICENSES/ + install.sh + uninstall.sh + download_model.sh.
#     Does NOT redistribute third-party ONNX weights; install.sh fetches & verifies them.
#   --bundle-permissive-models:
#     Bundles the 6 permissively licensed models (MIT, Apache-2.0, BSD-3-Clause) and
#     leaves only mobilefacenet.onnx (non-commercial) to be fetched by download_model.sh.
#   --all-in-one:
#     Bundles all 7 verified ONNX models into a single offline archive (includes full
#     LICENSES/ and THIRD_PARTY_NOTICE.md; note InsightFace non-commercial terms).

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT_DIR}/dist"
ARCH="$(uname -m)"
VERSION=""
BUNDLE_MODE="clean"
SKIP_BUILD=false

usage() {
    cat <<'EOF'
Usage: ./packaging/build-release.sh [OPTIONS]

Packages Charo Face Unlock into a zstd-compressed GitHub Release tarball (.tar.zst)
containing pre-built binaries, install.sh, uninstall.sh, setup.sh, download_model.sh,
LICENSES/, MODELS.md, CREDITS.md, and SHA256SUMS.

Options:
  --version <ver>            Release version tag (default: read from Cargo.toml, e.g. 0.1.0)
  --out-dir <dir>            Output directory (default: ./dist)
  --bundle-permissive-models Bundle the 6 MIT/Apache-2.0/BSD-3-Clause models (auto-fetch mobilefacenet.onnx)
  --all-in-one               Bundle all 7 ONNX models (note InsightFace non-commercial terms)
  --skip-build               Reuse existing target/release binaries without rebuilding
  -h, --help                 Show this help message

Examples:
  ./packaging/build-release.sh                                # Recommended clean GitHub Release
  ./packaging/build-release.sh --version 1.0.0 --bundle-permissive-models
  ./packaging/build-release.sh --version 1.0.0 --all-in-one   # Offline all-in-one bundle
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --version)
            VERSION="${2:-}"
            shift 2
            ;;
        --out-dir)
            OUT_DIR="${2:-}"
            shift 2
            ;;
        --bundle-permissive-models)
            BUNDLE_MODE="permissive"
            shift
            ;;
        --all-in-one)
            BUNDLE_MODE="all-in-one"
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

if [[ -z "${VERSION}" ]]; then
    VERSION="$(awk -F'"' '/^version[[:space:]]*=/ {print $2; exit}' "${ROOT_DIR}/Cargo.toml")"
fi
VERSION="${VERSION#v}"

if ! command -v zstd >/dev/null 2>&1; then
    echo "Error: 'zstd' is required to create .tar.zst release archives." >&2
    exit 1
fi

if [[ "${SKIP_BUILD}" == false ]]; then
    echo "==> Building release workspace..."
    (cd "${ROOT_DIR}" && cargo build --release --workspace)
fi

RELEASE_DIR="${ROOT_DIR}/target/release"
for artifact in charoface charoface-gui faceunlock-ctl libpam_faceunlock.so; do
    if [[ ! -f "${RELEASE_DIR}/${artifact}" ]]; then
        echo "Error: missing ${RELEASE_DIR}/${artifact}. Run without --skip-build." >&2
        exit 1
    fi
done

SUFFIX=""
case "${BUNDLE_MODE}" in
    clean) SUFFIX="" ;;
    permissive) SUFFIX="-with-permissive-models" ;;
    all-in-one) SUFFIX="-all-in-one" ;;
esac

PKG_NAME="charoface-v${VERSION}-linux-${ARCH}${SUFFIX}"
STAGE_ROOT="$(mktemp -d)"
trap 'rm -rf "${STAGE_ROOT}"' EXIT
STAGE="${STAGE_ROOT}/${PKG_NAME}"

mkdir -p \
    "${STAGE}/bin" \
    "${STAGE}/lib" \
    "${STAGE}/share" \
    "${STAGE}/LICENSES"

echo "==> Staging ${PKG_NAME} (mode: ${BUNDLE_MODE})..."

# Pre-built binaries & PAM shared object (strip debug symbols on staged copies to shrink release size)
install -m755 "${RELEASE_DIR}/charoface" "${STAGE}/bin/charoface"
install -m755 "${RELEASE_DIR}/charoface-gui" "${STAGE}/bin/charoface-gui"
install -m755 "${RELEASE_DIR}/faceunlock-ctl" "${STAGE}/bin/faceunlock-ctl"
install -m755 "${RELEASE_DIR}/libpam_faceunlock.so" "${STAGE}/lib/pam_faceunlock.so"

if command -v strip >/dev/null 2>&1; then
    strip --strip-unneeded "${STAGE}/bin/charoface" "${STAGE}/bin/charoface-gui" "${STAGE}/bin/faceunlock-ctl" "${STAGE}/lib/pam_faceunlock.so" || true
fi

# Systemd service, desktop entry, and icon
install -m644 "${ROOT_DIR}/packaging/charoface.service" "${STAGE}/share/charoface.service"
install -m644 "${ROOT_DIR}/packaging/charofaceunlock.desktop" "${STAGE}/share/charofaceunlock.desktop"
install -m644 "${ROOT_DIR}/Designs/Icon.png" "${STAGE}/share/charofaceunlock.png"

# Top-level installer, uninstaller, PAM setup, and model downloader
install -m755 "${ROOT_DIR}/packaging/release-install.sh" "${STAGE}/install.sh"
install -m755 "${ROOT_DIR}/uninstall.sh" "${STAGE}/uninstall.sh"
install -m755 "${ROOT_DIR}/setup.sh" "${STAGE}/setup.sh"
install -m755 "${ROOT_DIR}/download_model.sh" "${STAGE}/download_model.sh"

# Documentation & full third-party license texts
install -m644 "${ROOT_DIR}/LICENSE" "${STAGE}/LICENSE"
install -m644 "${ROOT_DIR}/README.md" "${STAGE}/README.md"
install -m644 "${ROOT_DIR}/MODELS.md" "${STAGE}/MODELS.md"
install -m644 "${ROOT_DIR}/CREDITS.md" "${STAGE}/CREDITS.md"
cp -a "${ROOT_DIR}/LICENSES/." "${STAGE}/LICENSES/"

# Optional model bundling (verify checksums before packaging)
PERMISSIVE_MODELS=(
    yunet.onnx
    minifasnet_v2.onnx
    minifasnet_v1se.onnx
    facemesh.onnx
    eye_state.onnx
    face_attrib_net.onnx
)
ALL_MODELS=("${PERMISSIVE_MODELS[@]}" mobilefacenet.onnx)

if [[ "${BUNDLE_MODE}" != "clean" ]]; then
    echo "==> Verifying local models before bundling..."
    "${ROOT_DIR}/download_model.sh" --verify --dir "${ROOT_DIR}/models"
    mkdir -p "${STAGE}/models"
    if [[ "${BUNDLE_MODE}" == "permissive" ]]; then
        for m in "${PERMISSIVE_MODELS[@]}"; do
            install -m644 "${ROOT_DIR}/models/${m}" "${STAGE}/models/${m}"
        done
    else
        for m in "${ALL_MODELS[@]}"; do
            install -m644 "${ROOT_DIR}/models/${m}" "${STAGE}/models/${m}"
        done
    fi
fi

# Generate internal SHA256SUMS manifest covering every packaged file
echo "==> Generating internal SHA256SUMS..."
(
    cd "${STAGE}"
    find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sed 's| \./| |' > SHA256SUMS
)

# Compress with zstd (fast extraction + strong compression)
mkdir -p "${OUT_DIR}"
ARCHIVE_PATH="${OUT_DIR}/${PKG_NAME}.tar.zst"
echo "==> Compressing ${ARCHIVE_PATH}..."
tar -C "${STAGE_ROOT}" -cf - "${PKG_NAME}" | zstd -T0 -15 -f -o "${ARCHIVE_PATH}"

(
    cd "${OUT_DIR}"
    sha256sum "$(basename "${ARCHIVE_PATH}")" > "$(basename "${ARCHIVE_PATH}").sha256"
)

echo ""
echo "Release package ready:"
echo "  Archive:  ${ARCHIVE_PATH} ($(du -h "${ARCHIVE_PATH}" | cut -f1))"
echo "  Checksum: ${ARCHIVE_PATH}.sha256"
echo ""
echo "End-user installation:"
echo "  tar --zstd -xf $(basename "${ARCHIVE_PATH}")"
echo "  cd ${PKG_NAME} && sudo ./install.sh"
