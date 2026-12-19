<img width="1920" height="1080" alt="Banner" src="https://github.com/user-attachments/assets/be18aa51-64c3-4668-97d5-fc29ece846a0" />

Rust-based, low-latency 2D RGB face unlock system for Linux desktops (KDE Plasma `kscreenlocker`, `plasmalogin`, `sddm`, `polkit-1`, and `sudo`).

CharoFaceUnlock separates heavy computer vision inference from Linux-PAM: a lightweight C-ABI PAM module (`pam_faceunlock.so`) communicates over a Unix Domain Socket with a persistent systemd daemon (`charoface`) that keeps pre-trained ONNX models loaded in memory and opens the V4L2 webcam only on demand.

## ⚠️ Security Warning

> **CharoFaceUnlock is a convenience feature, not a high-assurance biometric authenticator.** It relies on a single 2D RGB webcam and heuristic software anti-spoofing. Treat it as a faster way to enter your password-backed login, never as a replacement for one. Do **not** use it as the sole authentication factor for high-value accounts, `sudo`/root, full-disk encryption, or shared machines.

- **2D RGB is inherently weaker than 3D/IR biometrics.** Unlike Face ID or Windows Hello (structured light / infrared depth), a normal webcam has no depth or infrared sensing. It can potentially be fooled by high-resolution printed photos, phone screens or video replays, 3D masks, deepfakes, or a close look-alike/twin. The bundled MiniFASNet passive checks, blink verification, and landmark parallax raise the bar, but they are not certified Presentation Attack Detection (ISO/IEC 30107) and this project has not undergone an independent security audit.
- **False accepts are possible, and false rejects are common.** Accuracy varies with lighting, camera quality, face angle, eyeglasses, facial hair, aging, and configured thresholds. A false accept unlocks the account; a false reject simply falls back. Always keep a password fallback enabled, keep a root TTY (`Ctrl+Alt+F3`) open while editing `/etc/pam.d/*`, and test before relying on it.
- **Prefer `passive-and-blink`; `noblink` is the weakest mode.** `noblink` performs only a passive texture/context check and can be fooled by bright close-up OLED phone photos or video replays. Do not enable face unlock for `sudo` unless you accept that a successful spoof grants root.
- **PAM fails open (`PAM_IGNORE`) on failure.** Timeouts, low light, daemon/camera errors, and unrecognized faces fall through to the password prompt. This is intentional for lockout safety, but it means face unlock must be layered with a strong password; never remove password fallback from your PAM configuration.
- **Keep the daemon's local defaults.** `charoface` uses `SO_PEERCRED` (`RootOrSelf`) so root services can authenticate any user while unprivileged peers can only authenticate their own UID. Never run `charoface --allow-non-root` (`AllowAnyLocal`) outside development/testing, and restrict access to `/run/charoface/charoface.sock` and `/etc/pam.d/`. Anyone with root privileges on the machine can already bypass any login mechanism.
- **Biometric profiles are sensitive data.** Enrollment stores 512-dimensional face embeddings (not raw images) in `/var/lib/charoface/users` (`0700` directory, `0600` files); raw camera frames stay in RAM only and all inference is local. Embeddings are biometric identifiers and cannot be changed like a password: protect backups, do not share the files, and delete them with `sudo ./uninstall.sh --purge-data` if no longer needed.
- **No warranty.** This is a community, hobbyist project provided under GPL-3.0-or-later without any warranty of security or fitness. You are responsible for deciding whether face unlock is appropriate for your threat model.

## Features

- **Native Rust + ONNX Runtime pipeline**: Direct V4L2 camera capture (`YUYV` / `MJPG` / `RGB3` / `BGR3`), YuNet face detection, Umeyama 5-point affine alignment, MobileFaceNet 512-d ArcFace embeddings, MiniFASNet dual-scale passive anti-spoofing, batched MRL eye-state CNN blink verification, and MediaPipe FaceMesh enrollment pose guidance.
- **Zero-bloat PAM module**: `pam_faceunlock.so` links only `libpam`, `libgcc_s`, and `libc` — no ONNX Runtime, OpenCV, or Tokio inside login/lockscreen host processes. Fails open (`PAM_IGNORE`) on timeout, low light, or daemon outage so password fallback always works.
- **Dual-appearance enrollment (with and without glasses)**: Multi-angle 5-pose enrollment (`Center`, `Up`, `Down`, `Left`, `Right`) gated by a live blink challenge, with optional second-pass enrollment for eyeglasses and glasses-aware blink calibration.
- **Configurable liveness modes per PAM service**: Switch cleanly between `blink`, `noblink` (hands-free passive MiniFASNet), and `passive-and-blink` using `setup.sh`.
- **Kernel peer credential verification**: `charoface` verifies callers with `SO_PEERCRED` (`RootOrSelf` by default) so non-root `kscreenlocker_greet` can authenticate only its own UID while blocking cross-user authentication requests.

## Architecture

| Crate | Purpose |
| --- | --- |
| `faceunlock-core` | Shared geometry, Umeyama affine math, L2-normalized embeddings, 468-pt landmarks/EAR, `UserProfile` binary storage (`0600` atomic writes), and IPC protocol. |
| `faceunlock-vision` | V4L2 MMAP camera capture, YuNet detector, MiniFASNet ensemble (`2.7x` + `4.0x` square crops), MobileFaceNet embedder, MediaPipe FaceMesh, hardened `BlinkVerifier`, and enrollment state machine. |
| `faceunlock-ctl` | CLI for face enrollment (`enroll`), live local testing (`verify`), profile management (`list`, `remove`), and daemon checks (`ping`, `auth`). |
| `charoface` | Persistent systemd daemon preloading all ONNX models (~70–100 ms startup), serving `/run/charoface/charoface.sock`, and managing on-demand webcam access. |
| `pam-faceunlock` | Minimal `cdylib` (`pam_faceunlock.so`) implementing `pam_sm_authenticate` and `pam_sm_setcred`. |
| `charoface-gui` | Native Rust desktop app (`eframe` / `egui`) with live on-demand V4L2 preview, in-app 5-angle + glasses enrollment, PAM toggles, and liveness mode switcher. |

## Requirements

- Linux with systemd, Linux-PAM, and a V4L2 webcam (`/dev/video0`)
- Rust toolchain (`cargo` / `rustc`, Edition 2024)
- `curl` or `wget` and `sha256sum` (for downloading and verifying ONNX models)
- Standard C build tools (`gcc` / `libpam` runtime)

## Quick Start

### Install From GitHub Release (Pre-built, No Rust Required)

Download the latest `charoface-v*-linux-x86_64.zip` and `.sha256` from **GitHub Releases**, then run:

```bash
sha256sum -c charoface-v*-linux-x86_64.zip.sha256
unzip charoface-v*-linux-x86_64.zip
cd charoface-v*-linux-x86_64
sudo ./install.sh
```

`install.sh` verifies `SHA256SUMS`, installs the pre-built binaries, PAM module, desktop app, licenses, and `uninstall.sh`, fetches and verifies the ONNX models into `/usr/share/faceunlock/models/` (`root:root`, mode `0644`), and starts the background service. Then open **Charo Face Unlock** from your app menu (or run `charoface-gui`) to enroll your face and toggle where Face Unlock is enabled.

### Build & Install From Source (One-Command)

```bash
git clone https://github.com/KanaWesleyYamada/CharoFaceUnlock.git
cd CharoFaceUnlock
./Install.sh
```

`Install.sh` downloads and SHA-256 verifies all 7 ONNX models (~61 MiB; see [MODELS.md](MODELS.md)), builds the Rust workspace in release mode, installs the binaries, desktop app, and `charoface.service`. Open **Charo Face Unlock** (`charoface-gui`) afterward to enroll your face and enable unlock services.

### Manual Step-by-Step Setup

#### 1. Download ONNX models

The repository does not track binary `.onnx` weights. Run `download_model.sh` to fetch all 7 required models (~61 MiB total; only 5 models / ~17 MiB are loaded by the background `charoface` daemon) and verify their SHA-256 checksums. See [MODELS.md](MODELS.md) for the full SHA-256 manifest, upstream provenance, and license audit.

```bash
git clone https://github.com/KanaWesleyYamada/CharoFaceUnlock.git
cd CharoFaceUnlock
./download_model.sh
```

| Model file | Role | Size | License |
| --- | --- | --- | --- |
| `models/yunet.onnx` | Face detection + 5-point landmarks (`face_detection_yunet_2023mar`) | ~227 KiB | MIT |
| `models/minifasnet_v2.onnx` | Passive anti-spoofing (`2.7x` crop) | ~1.7 MiB | Apache-2.0 |
| `models/minifasnet_v1se.onnx` | Passive anti-spoofing (`4.0x` crop) | ~1.7 MiB | Apache-2.0 |
| `models/mobilefacenet.onnx` | 512-d ArcFace face recognition (`w600k_mbf`) | ~13 MiB | Non-Commercial\* |
| `models/eye_state.onnx` | MRL Eye-State CNN (`[2, 1, 32, 32]` batched) for glare-resistant blink verification | ~659 KiB | MIT |
| `models/facemesh.onnx` | MediaPipe 468-point landmarks for 5-angle enrollment head pose *(enrollment only)* | ~2.4 MiB | Apache-2.0 |
| `models/face_attrib_net.onnx` | Qualcomm FaceAttribNet for glasses auto-detection + mask/sunglasses guardrails *(enrollment only)* | ~41 MiB | BSD-3-Clause |

*\*See [MODELS.md](MODELS.md) for full checksums and third-party model license details.*

### 2. Build in release mode

```bash
cargo build --release --workspace
```

### 3. Install binaries, daemon, and PAM configuration

Keep a root shell or TTY (`Ctrl+Alt+F3`) open whenever editing `/etc/pam.d/*`.

```bash
sudo ./setup.sh
```

The interactive numbered menu lets you:
1. Run full setup (verify/download models, install binaries & `pam_faceunlock.so`, start `charoface.service`, and configure PAM).
2. Switch PAM liveness mode (`blink`, `noblink`, `passive-and-blink`) at any time.
3. Enroll or manage user face profiles.
4. Cleanly revert all `/etc/pam.d/*` changes from `.charofaceunlock.bak` backups.

### 4. Enroll your face

```bash
sudo faceunlock-ctl enroll "$USER"
```

Follow the prompts to blink once and look `Center`, `Up`, `Down`, `Left`, and `Right`. At the end, `faceunlock-ctl` asks if you wear glasses and lets you enroll an alternate glasses appearance into the same profile.

You can also add or remove the glasses appearance later:

```bash
sudo faceunlock-ctl enroll "$USER" --glasses
sudo faceunlock-ctl remove "$USER" --glasses
```

### 5. Verify daemon IPC

```bash
sudo faceunlock-ctl ping
sudo faceunlock-ctl auth "$USER"
```

To test PAM directly without locking your session (requires `pamtester`):

```bash
sudo pamtester sudo "$USER" authenticate
```

## Liveness Modes

You can set the mode per PAM service via `sudo ./setup.sh` or directly on the `pam_faceunlock.so` line in `/etc/pam.d/*`:

| Mode | PAM argument | Security | UX |
| --- | --- | --- | --- |
| **Passive + Blink** (recommended) | `policy=passive-and-blink` | Strongest layered protection: MiniFASNet texture/context check + live symmetrical blink (blocks photos and handheld video replays) | Natural blink once while looking at the camera |
| **Blink** | `blink` | Blocks printed photos and static phone screens via live symmetrical blink (more tolerant of heavy monitor glare on eyeglasses) | Natural blink once while looking at the camera |
| **No Blink** | `noblink` | Passive MiniFASNet texture/context check only (can be fooled by bright close-up OLED phone photos) | Completely hands-free (~0.5–0.8 s) |

Example PAM line in `/etc/pam.d/kde`:

```pam
auth       sufficient   pam_faceunlock.so timeout=5000 policy=passive-and-blink
```

Supported PAM module arguments:
- `timeout=<ms>` — authentication timeout in milliseconds (`500`–`30000`, default `5000`)
- `blink` / `noblink` / `policy=passive|blink|passive-and-blink` — per-service liveness override
- `quiet` (or `silent`) — suppress PAM informational messages
- `socket=<path>` — custom daemon socket path

## KDE Plasma Notes

- **Lock screen (`kscreenlocker` / `Meta+L`)**: On Plasma 6.8+, `setup.sh` automatically configures KDE's native parallel `/etc/pam.d/kde-face` service and sets `[Authenticators] Face=true` in `~/.config/kscreenlockerrc` for **direct unlock without clicking an "Unlock" button**, keeping `/etc/pam.d/kde` pure password in parallel. Older Plasma versions fall back to `/etc/pam.d/kde`.
- **Boot login (`plasmalogin` / `sddm`)**: Display manager greeters do not start PAM until the login form is submitted. On the login screen, look at the camera and press **Enter** to trigger face unlock (your password is not required). SDDM themes also render PAM status messages (`onInformationMessage`) below the password field.
- **KWallet / GNOME Keyring**: Logging in on boot via face unlock bypasses password-based `pam_unix`, so encrypted wallets will not auto-unlock until entered once (standard behavior for all non-password PAM authenticators, including fingerprint readers).

## Useful Commands

```bash
# Re-verify ONNX model integrity
./download_model.sh --verify

# Non-interactive PAM mode switch
sudo ./setup.sh --skip-install --mode noblink --services kde,polkit-1 -y

# Remove pam_faceunlock.so from all configured PAM files and restore backups
sudo ./setup.sh --remove-pam

# Inspect daemon logs
journalctl -u charoface -f

# List enrolled profiles
sudo faceunlock-ctl list

# Run full Rust test suite and lint checks
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
```

## Packaging a GitHub Release

```bash
# Clean GitHub Release (recommended: pre-built binaries + LICENSES/ + auto-fetch models)
./packaging/build-release.sh --version 0.1.0

# Optional: bundle the 6 permissively licensed models (MIT/Apache-2.0/BSD-3-Clause)
# while fetching only mobilefacenet.onnx from upstream at install time
./packaging/build-release.sh --version 0.1.0 --bundle-permissive-models

# Optional: offline all-in-one bundle (all 7 models + LICENSES/ + THIRD_PARTY_NOTICE.md)
./packaging/build-release.sh --version 0.1.0 --all-in-one
```

Outputs a `.zip` release archive and `.sha256` checksum file in `dist/`.

## Uninstall

```bash
# Cleanly revert PAM, remove service/binaries/models, and preserve /var/lib/charoface/
sudo ./uninstall.sh
# (or from anywhere after install: sudo /usr/share/faceunlock/uninstall.sh)

# Also permanently delete enrolled face profiles in /var/lib/charoface/
sudo ./uninstall.sh --purge-data
```

## Credits

- `@TPSoe0D8xH76870` - Icon picture
- OnePlus & Xiaomi - Face unlock enroll UI reference
- Motorola - Reference about enroll with glasses

## License

CharoFaceUnlock program code is free software licensed under the **GNU General Public License v3.0 or later (GPL-3.0-or-later)**. See [LICENSE](LICENSE) for details.

Third-party pre-trained ONNX models are loaded externally at runtime (never embedded in binaries) and remain subject to their respective upstream licenses; see [MODELS.md](MODELS.md), [CREDITS.md](CREDITS.md), and [`LICENSES/THIRD_PARTY_NOTICE.md`](LICENSES/THIRD_PARTY_NOTICE.md). The application icon (`Designs/Icon.png`) is credited separately to `@TPSoe0D8xH76870`.

Copyright (C) 2026 Kana Wesley Yamada

## Support Me

- [SociaBuzz (Global)](https://sociabuzz.com/kanagawa_yamada/tribe)
- [QRIS (Local/ID)](https://t.me/KLAGen2/1166)
