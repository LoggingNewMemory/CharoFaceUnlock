# Credits & Attribution

## Author & Maintainer

- **Kana Wesley Yamada** — Creator and primary developer of **Charo Face Unlock** (licensed under GPL-3.0-or-later).

## Artwork

- **[@TPSoe0D8xH76870](https://x.com/TPSoe0D8xH76870)** — Application icon artwork (`Designs/Icon.png`).
  - *Note:* The icon artwork is separate from the GPL-3.0-or-later source code; see [`LICENSES/THIRD_PARTY_NOTICE.md`](LICENSES/THIRD_PARTY_NOTICE.md).

## Third-Party Pre-Trained ONNX Models

Charo Face Unlock loads external `.onnx` model files at runtime from `/usr/share/faceunlock/models/` (never compiled into binaries). Full checksums, origins, and license texts are provided in [`MODELS.md`](MODELS.md) and [`LICENSES/`](LICENSES/).

- **YuNet (`yunet.onnx`)** — Shiqi Yu & OpenCV Zoo (`MIT`)
- **Silent-Face Anti-Spoofing (`minifasnet_v2.onnx`, `minifasnet_v1se.onnx`)** — Minivision AI (`Apache-2.0`)
- **MediaPipe Face Mesh (`facemesh.onnx`)** — Google AI Edge / MediaPipe (`Apache-2.0`)
- **EyeGuard MRL Eye Classifier (`eye_state.onnx`)** — Ankit K. Pandey (`MIT`)
- **Qualcomm FaceAttribNet (`face_attrib_net.onnx`)** — Qualcomm Technologies, Inc. (`BSD-3-Clause`)
- **InsightFace MobileFaceNet (`mobilefacenet.onnx` / `w600k_mbf`)** — InsightFace / DeepInsight (`Non-Commercial Research / Personal Use Only`)

## Fonts & Core Libraries

- **Google Sans** (WOFF2 font bundled for desktop UI readability)
- **ONNX Runtime** (`ort`), **egui / eframe**, **tokio**, **v4l**, **zbus**, and the Rust open-source ecosystem.
