# ONNX Model Manifest & License Audit

CharoFaceUnlock does **not** track or redistribute binary `.onnx` model weights in this Git repository (`models/*.onnx` is gitignored). All source code in this repository is licensed under **GPL-3.0-or-later** ([LICENSE](LICENSE)); third-party pre-trained ONNX models are downloaded directly from their upstream sources at setup time by [`download_model.sh`](download_model.sh) and verified against the pinned SHA-256 checksums below.

## Summary & Runtime Residency

| File | Purpose | Input / Output | Size | Loaded By | Upstream License |
| --- | --- | --- | --- | --- | --- |
| `yunet.onnx` | Face detection + 5-point landmarks (`face_detection_yunet_2023mar`) | `[1, 3, 640, 640]` BGR -> boxes + 5 pts | 227 KiB (`232,589 B`) | `charoface`, `faceunlock-ctl`, `charoface-gui` | **MIT** |
| `minifasnet_v2.onnx` | Passive anti-spoofing (`2.7x` face crop) | `[1, 3, 80, 80]` BGR -> `[Print, Real, Replay]` | 1.66 MiB (`1,744,116 B`) | `charoface`, `faceunlock-ctl`, `charoface-gui` | **Apache-2.0** |
| `minifasnet_v1se.onnx` | Passive anti-spoofing (`4.0x` context crop) | `[1, 3, 80, 80]` BGR -> `[Print, Real, Replay]` | 1.66 MiB (`1,742,335 B`) | `charoface`, `faceunlock-ctl`, `charoface-gui` | **Apache-2.0** |
| `mobilefacenet.onnx` | 512-d ArcFace identity embeddings (`w600k_mbf`) | `[1, 3, 112, 112]` RGB -> 512-d vector | 12.99 MiB (`13,616,099 B`) | `charoface`, `faceunlock-ctl`, `charoface-gui` | **Non-Commercial Research Only**\* |
| `eye_state.onnx` | Batched MRL Eye open/closed CNN (glare-resistant blink) | `[2, 1, 32, 32]` Gray -> `[P_closed_L, P_closed_R]` | 659 KiB (`674,926 B`) | `charoface`, `faceunlock-ctl`, `charoface-gui` | **MIT** |
| `facemesh.onnx` | MediaPipe 468-pt 3D landmarks (5-angle enrollment pose) | `[1, 3, 192, 192]` RGB -> 468 `(x, y, z)` | 2.35 MiB (`2,466,068 B`) | Enrollment only (`faceunlock-ctl`, `charoface-gui`) | **Apache-2.0** |
| `face_attrib_net.onnx` | Qualcomm FaceAttribNet (eyeglasses auto-detect + mask/sunglasses guardrails) | `[1, 3, 128, 128]` RGB -> 5 binary heads | 41.29 MiB (`43,296,036 B`) | Enrollment only (`faceunlock-ctl`, `charoface-gui`) | **BSD-3-Clause** |

- **Total disk size (7 models):** `63,772,169` bytes (~60.8 MiB)
- **Background `charoface` daemon residency (5 models):** `18,010,065` bytes (~17.2 MiB on disk; ~52 MiB USS in RAM) — `facemesh.onnx` and `face_attrib_net.onnx` are never loaded by the persistent daemon.

## Pinned SHA-256 Checksums & Provenance

| File | SHA-256 | Upstream Origin & Download Mirror |
| --- | --- | --- |
| `yunet.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | Origin: [ShiqiYu/libfacedetection](https://github.com/ShiqiYu/libfacedetection) via [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) ([LICENSE](https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE)) |
| `minifasnet_v2.onnx` | `d7b3cd9ba8a7ceb13baa8c4720902e27ca3112eff52f926c08804af6b6eecc7b` | Origin: [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) (`2.7_80x80_MiniFASNetV2`), ONNX mirror: [garciafido/minifasnet-v2-anti-spoofing-onnx](https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx) |
| `minifasnet_v1se.onnx` | `ebab7f90c7833fbccd46d3a555410e78d969db5438e169b6524be444862b3676` | Origin: [minivision-ai/Silent-Face-Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) (`4_0_0_80x80_MiniFASNetV1SE`), ONNX mirror: [yakhyo/face-anti-spoofing](https://github.com/yakhyo/face-anti-spoofing) |
| `mobilefacenet.onnx` | `9cc6e4a75f0e2bf0b1aed94578f144d15175f357bdc05e815e5c4a02b319eb4f` | Origin: [deepinsight/insightface](https://github.com/deepinsight/insightface) (`buffalo_s` / `w600k_mbf.onnx`), ONNX mirror: [deepghs/insightface](https://huggingface.co/deepghs/insightface) |
| `eye_state.onnx` | `1442d1419fe718e055cb080951d404b00bc934c7f5cf9a69c505783726a0d35e` | Origin: [ankitkpandey/eyeguard](https://huggingface.co/ankitkpandey/eyeguard) (trained on MRL Eye Dataset) |
| `facemesh.onnx` | `3ca77cf59c18e4da0eccb46695bf604683fa564253e3385892981a5c274fb10f` | Origin: [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) Face Mesh, ONNX mirror: [yakhyo/mediapipe-face-mesh-onnx](https://github.com/yakhyo/mediapipe-face-mesh-onnx) |
| `face_attrib_net.onnx` | `1bf7c6453bec2fb28e0830f3a76dceb9ffd020124f87b28da5355940a7bc6e48` | Origin: [qualcomm/ai-hub-models](https://github.com/qualcomm/ai-hub-models/tree/main/src/qai_hub_models/models/face_attrib_net) (`FaceAttribNet`), single-file opset-17 export: [yakhyo/face-attribute](https://github.com/yakhyo/face-attribute) |

## GPLv3 & Licensing Notes

1. **Separation of code and weights:** Binary `.onnx` weights are excluded from Git and fetched directly by end users via `./download_model.sh`. Every Rust crate in CharoFaceUnlock interacts with models purely through standard ONNX Runtime tensor I/O (`FaceDetector`, `LivenessDetector`, `FaceEmbedder`, `LandmarkDetector`, `EyeStateClassifier`, `GlassesDetector` traits), so any compatible ONNX weights can be substituted without modifying source code.
2. **Permissive weights (6 of 7):** `yunet.onnx` (MIT), `minifasnet_v2.onnx` (Apache-2.0), `minifasnet_v1se.onnx` (Apache-2.0), `eye_state.onnx` (MIT), `facemesh.onnx` (Apache-2.0), and `face_attrib_net.onnx` (BSD-3-Clause) are all permissively licensed and compatible with GPL-3.0-or-later software.
3. **\*InsightFace `mobilefacenet.onnx` (`w600k_mbf.onnx`) notice:** While the InsightFace codebase is MIT-licensed, InsightFace's pre-trained `buffalo_s` / WebFace600K weights are restricted by upstream to **non-commercial research and personal use**. Commercial redistributors must either obtain a commercial license from InsightFace (`recognition-oss-pack@insightface.ai`) or drop in their own commercially licensed 512-d `112x112` ArcFace-compatible `mobilefacenet.onnx`.

## Verification

Re-verify every installed model against the pinned SHA-256 manifest at any time:

```bash
./download_model.sh --verify
```

To verify models installed system-wide in `/usr/share/faceunlock/models`:

```bash
./download_model.sh --verify --dir /usr/share/faceunlock/models
```
