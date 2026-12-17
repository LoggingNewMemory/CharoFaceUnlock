# Third-Party Licenses & Distribution Notice

## 1. Separation of Program Code, Model Weights, and Artwork

- **Program Code (`charoface`, `charoface-gui`, `faceunlock-ctl`, `pam_faceunlock.so`, and shell scripts):**
  Copyright (C) 2026 Kana Wesley Yamada. Licensed under the **GNU General Public License v3.0 or later** (`LICENSES/GPL-3.0-or-later.txt`).
- **Pre-Trained ONNX Model Weights (`models/*.onnx`):**
  Model weights are **never embedded** inside compiled Rust binaries (zero `include_bytes!`). They are stored as separate read-only data files in `/usr/share/faceunlock/models/` (`root:root`, mode `0644`) and loaded at runtime through standard ONNX Runtime tensor I/O. Any compatible ONNX model can be swapped in by the user without rebuilding the software. Distribution alongside Charo Face Unlock constitutes mere aggregation; each model remains governed by its own upstream license listed below.
- **Application Icon (`Designs/Icon.png`):**
  Created by **@TPSoe0D8xH76870**. This artwork is credited separately and is **not** claimed under the GPL-3.0-or-later source code license.

---

## 2. Permissive Third-Party Models

### MIT License
Full license texts with copyright notices are included in this directory:
- `yunet.onnx` (`face_detection_yunet_2023mar.onnx`) — Shiqi Yu / OpenCV Zoo (`LICENSES/MIT-YuNet.txt`)
- `eye_state.onnx` — Ankit K. Pandey / `eyeguard` (`LICENSES/MIT-EyeGuard.txt`)

### BSD-3-Clause License
Full license text with copyright notice is included in this directory:
- `face_attrib_net.onnx` — Qualcomm Technologies, Inc. (`LICENSES/BSD-3-Clause-FaceAttribNet.txt`)

### Apache License 2.0
Full license text is included in `LICENSES/Apache-2.0.txt`. No model weights have been retrained, quantized, or modified by Charo Face Unlock; all files are unmodified upstream ONNX exports verified via SHA-256:
- `minifasnet_v2.onnx` — Minivision AI (`Silent-Face-Anti-Spoofing`, `2.7_80x80_MiniFASNetV2`)
- `minifasnet_v1se.onnx` — Minivision AI (`Silent-Face-Anti-Spoofing`, `4_0_0_80x80_MiniFASNetV1SE`)
- `facemesh.onnx` — Google AI Edge (`MediaPipe Face Mesh`)

---

## 3. Non-Commercial Third-Party Model Notice (`mobilefacenet.onnx`)

- **Model:** `mobilefacenet.onnx` (upstream InsightFace `buffalo_s` / `w600k_mbf.onnx`).
- **License Status:** While InsightFace source code is MIT-licensed, InsightFace restricts its pre-trained WebFace600K / `buffalo_s` model weights to **non-commercial research and personal use**.
- **Release Handling:** Standard Charo Face Unlock GitHub Releases do **not** bundle `mobilefacenet.onnx` inside the release tarball; instead, `install.sh` invokes `download_model.sh` so the end user downloads and SHA-256-verifies the file directly from upstream for personal/non-commercial use. If you require commercial redistribution, obtain a commercial license from InsightFace or place your own commercially licensed `112x112` 512-d ArcFace-compatible ONNX model at `/usr/share/faceunlock/models/mobilefacenet.onnx`.
