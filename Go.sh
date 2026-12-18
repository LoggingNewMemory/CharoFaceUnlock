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

# Fast local deploy: builds the release workspace, installs the binaries
# (including /usr/bin/charoface-gui), and restarts charoface.
# Pass --skip-build to reuse existing target/release binaries.
# Pass --run to launch the installed GUI (/usr/bin/charoface-gui) afterwards.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKIP_BUILD=false
RUN_APP=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build)
            SKIP_BUILD=true
            shift
            ;;
        --run)
            RUN_APP=true
            shift
            ;;
        -h|--help)
            cat <<'EOF'
Usage: ./Go.sh [OPTIONS]

Builds and installs Charo Face Unlock locally for testing.

Options:
  --skip-build   Reuse existing target/release binaries without rebuilding
  --run          Launch /usr/bin/charoface-gui after installation
  -h, --help     Show this help message
EOF
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

if [[ "${SKIP_BUILD}" == false ]]; then
    (cd "${ROOT_DIR}" && cargo build --release --workspace)
fi

sudo "${ROOT_DIR}/packaging/install.sh"
sudo systemctl restart charoface

if [[ "${RUN_APP}" == true ]]; then
    /usr/bin/charoface-gui >/dev/null 2>&1 &
fi
