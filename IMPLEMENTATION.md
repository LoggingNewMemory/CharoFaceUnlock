# IMPLEMENTATION.md — 2D Face Unlock System for Linux (KDE Plasma)

## 1. System Overview & Goals

A lightweight, native, low-latency 2D facial authentication system built in **Rust** using **ONNX Runtime** and **Linux PAM (Pluggable Authentication Modules)**. Designed specifically for desktop environments like **KDE Plasma** (`kscreenlocker`, `sddm`, `sudo`) using standard RGB webcams without specialized IR/3D depth sensors.

### Key Design Principles

* **Process Isolation:** Heavy ONNX inference and V4L2 camera capture live in a dedicated background daemon (`faceunlockd`), never directly inside the PAM shared object (`pam_faceunlock.so`), preventing memory leaks or crashes in critical authentication processes (`sddm`, `sudo`, `kscreenlocker`).

* **Anti-Spoofing First:** Enforces multi-scale texture/context liveness detection (MiniFASNet ensemble) before performing identity embedding comparison to reject photo and screen replay attacks.

* **Multi-Angle Enrollment:** Captures facial embeddings across 5 spatial orientations (Center, Up, Down, Left, Right) gated by an active blink challenge during registration.

## 2. Tech Stack

### Core Language & Runtime

* **Language:** Rust (Edition 2021 / 2024)

* **Inference Engine:** `ort` (ONNX Runtime Rust bindings — CPU Execution Provider with optional OpenVINO / CUDA / TensorRT acceleration)

* **Async / IPC Runtime:** `tokio` (Unix Domain Sockets + length-prefixed binary protocol via `bincode` or `serde_json`)

* **Camera Capture:** `v4l` (Video4Linux2 native bindings) or `nokhwa`

* **Image Processing & Linear Algebra:** `image`, `nalgebra` / `ndarray` (for 2D Affine transformation matrices and vector math)

* **PAM Interface:** `pamsm` or raw C-ABI `extern "C"` bindings against `libpam`

### ONNX Model Pipeline (\~15–20 MB Total)

| Stage | Model Architecture | Input Shape | Output | Purpose | 
| ----- | ----- | ----- | ----- | ----- | 
| **1. Detection** | **YuNet** (`face_detection_yunet_2023mar.onnx`) | `1x3x320x320` (or dynamic BGR) | Bounding boxes + 5 facial landmarks | Fast face localization & keypoint extraction | 
| **2. Liveness (Scale 2.7x)** | **MiniFASNetV2** | `1x3x80x80` (BGR) | Softmax `[Print, Real, Replay]` | High-frequency skin/screen artifact check | 
| **3. Liveness (Scale 4.0x)** | **MiniFASNetV1SE** | `1x3x80x80` (BGR) | Softmax `[Print, Real, Replay]` | Broader context check (bezel/hand/edge) | 
| **4. Recognition** | **MobileFaceNet / ArcFace (`w600k_mbf`)** | `1x3x112x112` (RGB, normalized) | `512-d` float32 embedding vector | Identity feature extraction | 
| **5. Enrollment Landmarks** | **PFLD / MediaPipe FaceMesh ONNX** | `1x3x112x112` / `1x3x192x192` | 68 / 98 / 468 2D/3D landmarks | Eye Aspect Ratio (blink) & Head Pose (Yaw/Pitch) | 

## 3. Repository & Cargo Workspace Structure

```
faceunlock/
├── Cargo.toml                  # Workspace definition
├── IMPLEMENTATION.md           # This document
├── models/                     # Pre-trained ONNX weights (installed to /usr/share/faceunlock/models/)
│   ├── yunet.onnx
│   ├── minifasnet_v2.onnx
│   ├── minifasnet_v1se.onnx
│   ├── mobilefacenet.onnx
│   └── pfld_landmarks.onnx
├── crates/
│   ├── faceunlock-core/        # Shared IPC protocol, config parser, math utilities (Cosine Sim, Affine)
│   ├── faceunlock-vision/      # V4L2 camera capture + ONNX Runtime inference pipeline
│   ├── faceunlockd/            # Systemd background daemon (manages camera, models, and encrypted DB)
│   ├── pam-faceunlock/         # Compiled as cdylib -> /usr/lib/security/pam_faceunlock.so
│   └── faceunlock-ctl/         # CLI utility for enrollment (blink + 4-dir), testing, and management
└── packaging/
    ├── faceunlockd.service     # Systemd unit file
    └── pam.d/                  # Sample PAM snippets for kde, sddm, sudo

```

## 4. How It Works: Authentication Pipeline

When KDE Plasma (`kscreenlocker` or `sddm`) requests authentication:

```
[KDE Lock Screen / SDDM]
       │ (1. Calls PAM stack)
       ▼
[pam_faceunlock.so] ──(2. Connects via /run/faceunlockd.sock)──► [faceunlockd (root)]
       │                                                               │
       │                                              (3. Opens /dev/video0 via V4L2)
       │                                              (4. Runs YuNet -> Bounding Box + 5 pts)
       │                                              (5. Runs MiniFASNet Ensemble (2.7x & 4.0x))
       │                                              (6. Affine Align 112x112 -> MobileFaceNet)
       │                                              (7. Cosine Similarity vs Stored Vectors)
       │◄────────────(8. Returns AuthResult::Match / Timeout)──────────┘
       ▼
[PAM_SUCCESS -> Desktop Unlocked] (or PAM_IGNORE -> Fallback to Password)

```

### Step-by-Step Inference Flow

1. **Trigger & IPC Handshake:** `pam_faceunlock.so` sends an `AuthRequest { username, timeout_ms: 3000 }` over Unix Domain Socket `/run/faceunlockd.sock`.

2. **Frame Acquisition & Auto-Exposure Warmup:** `faceunlockd` opens `/dev/video0`, discards the first 2–3 frames (allowing webcam auto-exposure/gain to stabilize), and streams frames until timeout.

   * *Low-Light Fallback:* If average frame luminance $Y < 40$, optionally emit a D-Bus brightness boost hint to KDE PowerDevil or abort early (`PAM_IGNORE`) so the user can immediately type their password.

3. **Face Detection (YuNet):** Locates the largest face in frame and extracts 5 landmarks: left eye, right eye, nose tip, left mouth corner, right mouth corner.

4. **Anti-Spoofing Ensemble (MiniFASNet):**

   * Crops two square regions centered on the YuNet bounding box expanded by factors of **2.7x** and **4.0x**, resized to `80x80`.

   * Executes both models in parallel/sequence and averages their softmax outputs:
     

     $$
     P_{\text{final}} = \frac{P_{\text{V2}}(2.7\times) + P_{\text{V1SE}}(4.0\times)}{2}
     $$

   * If $P_{\text{final}}[\text{Real}] < 0.85$, the frame is flagged as a spoof attempt and rejected immediately.

5. **Face Alignment (2D Similarity Transform):**

   * Computes a $2 \times 3$ affine transformation matrix using Umeyama's algorithm mapping the 5 detected landmarks to standard ArcFace `112x112` reference coordinates.

6. **Feature Extraction & Matching:**

   * Passes the aligned `112x112` RGB tensor into **MobileFaceNet**, producing an L2-normalized 512-dimensional vector $\mathbf{v}_{\text{live}}$.

   * Computes **Cosine Similarity** against all enrolled directional embeddings $\{\mathbf{v}_1, \mathbf{v}_2, \dots, \mathbf{v}_n\}$ for that user:
     

     $$
     \text{sim}(\mathbf{v}_{\text{live}}, \mathbf{v}_i) = \frac{\mathbf{v}_{\text{live}} \cdot \mathbf{v}_i}{\Vert{}\mathbf{v}_{\text{live}}\Vert{} \Vert{}\mathbf{v}_i\Vert{}}
     $$

   * If $\max_i(\text{sim}) \ge 0.60$ (configurable threshold), daemon closes the camera and replies `AuthSuccess`.

## 5. Performance & Execution Provider Strategy

Because facial authentication operates on **Batch Size = 1** with compact mobile architectures ($\sim 15\text{ MB}$ combined), hardware bottlenecks behave differently than high-throughput training or LLM workloads.

### End-to-End Latency Breakdown

Total unlock latency consists of **Hardware Warmup** (camera initialization + auto-exposure stabilization, $\sim 200\text{–}550\text{ ms}$) plus **Per-Frame AI Inference**:

| Pipeline Stage / Metric | CPU (`AVX2` / `AVX-512`) | iGPU (`Intel OpenVINO`) | dGPU (`NVIDIA CUDA / TensorRT`) |
| :--- | :--- | :--- | :--- |
| **YuNet** (`320x320`) | $\sim 2\text{–}5\text{ ms}$ | $\sim 2\text{–}4\text{ ms}$ | $\sim 1\text{–}2\text{ ms}$ |
| **MiniFASNet Ensemble** (`2x 80x80`) | $\sim 4\text{–}10\text{ ms}$ | $\sim 3\text{–}6\text{ ms}$ | $\sim 1.5\text{–}3\text{ ms}$ |
| **MobileFaceNet** (`112x112` $\rightarrow$ `512-d`) | $\sim 4\text{–}8\text{ ms}$ | $\sim 3\text{–}5\text{ ms}$ | $\sim 1\text{–}2\text{ ms}$ |
| **Host $\leftrightarrow$ Device Memory Copy** | **$0\text{ ms}$** *(Zero-copy RAM)* | $\sim 1\text{–}2\text{ ms}$ *(Unified Memory)* | $\sim 5\text{–}15\text{ ms}$ *(PCIe Transfer)* |
| **Cold Wake-up Penalty (RTD3 Sleep)** | **$0\text{ ms}$** | **$0\text{ ms}$** | **$500\text{–}1500\text{ ms}$** *(D3cold power-on)* |
| **Idle VRAM / Power Overhead** | $\sim 40\text{ MB}$ RAM / $0\text{ W}$ idle | $\sim 50\text{ MB}$ shared / negligible | $\sim 300\text{–}500\text{ MB}$ VRAM / $+3\text{–}8\text{ W}$ |
| **Total AI Compute Time** | **$\sim 10\text{–}25\text{ ms}$** | **$\sim 9\text{–}17\text{ ms}$** | **$\sim 9\text{–}22\text{ ms}$** *(+ wake-up lag)* |

### Architectural Decision: Why CPU (or iGPU) Beats dGPU Here

1. **Camera Warmup Dominates Total Time:** Over $90\%$ of the perceived $\sim 0.3\text{–}0.5\text{ s}$ unlock duration is spent waiting for `/dev/video0` auto-exposure frames rather than neural network math.
2. **Avoids Hybrid Graphics Wake-Up Lag:** On Optimus/PRIME laptops, discrete GPUs enter `D3cold` sleep when idle or locked. Waking a dGPU via CUDA initialization incurs a $500\text{–}1500\text{ ms}$ penalty and prevents power-saving sleep states while `faceunlockd` holds an active CUDA context.
3. **Recommended Configuration:**
   * **Primary Default:** `CPUExecutionProvider` with `intra_op_num_threads = 2..4` and `GraphOptimizationLevel::Level3` (leverages AVX2/AVX-512 SIMD instructions with zero GPU power draw).
   * **Optional Low-Power Acceleration:** `OpenVINOExecutionProvider` targeting integrated Intel Xe/Arc graphics for unified-memory inference without PCIe transfer overhead.

## 6. Registration (Enrollment) Workflow

Executed via `faceunlock-ctl enroll <username>`. Enrollment enforces liveness and multi-angle coverage before writing any embeddings to disk.

### State Machine

1. **State 0: Face Framing & Liveness Check**

   * Ensures a single face is centered and passes the MiniFASNet ensemble ($P_{\text{Real}} \ge 0.90$).

2. **State 1: Mandatory Blink Verification (EAR)**

   * Extracts eye contour landmarks via PFLD/FaceMesh and calculates the **Eye Aspect Ratio (EAR)** for both eyes:
     

     $$
     \text{EAR} = \frac{\Vert{}p_2 - p_6\Vert{} + \Vert{}p_3 - p_5\Vert{}}{2 \Vert{}p_1 - p_4\Vert{}}
     $$

   * Waits for a valid state transition: `Open (EAR > 0.25)` $\rightarrow$ `Closed (EAR < 0.19)` $\rightarrow$ `Open (EAR > 0.25)` within a 5-second window.

3. **State 2: 5-Angle Embedding Capture (Center + 4 Directions)**

   * Estimates head **Yaw** and **Pitch** angles from facial landmarks (PnP or geometric nose-to-eye/jaw ratios).

   * Prompts the user sequentially and captures 2–3 frames per pose:

     1. **Center:** $\vert{}\text{Yaw}\vert{} < 8^\circ, \vert{}\text{Pitch}\vert{} < 8^\circ$

     2. **Look Up:** $\text{Pitch} > +15^\circ$

     3. **Look Down:** $\text{Pitch} < -15^\circ$

     4. **Look Left:** $\text{Yaw} < -18^\circ$

     5. **Look Right:** $\text{Yaw} > +18^\circ$

4. **State 3: Normalization & Storage**

   * L2-normalizes each captured `512-d` vector and serializes the user profile to `/var/lib/faceunlockd/users/<username>.bin` with strict `0600` root-only permissions.

## 7. Linux & KDE Plasma Integration

### Systemd Service (`/etc/systemd/system/faceunlockd.service`)

```
[Unit]
Description=2D Face Unlock Authentication Daemon
After=systemd-user-sessions.service

[Service]
Type=simple
ExecStart=/usr/bin/faceunlockd
Restart=on-failure
User=root
Group=root
RuntimeDirectory=faceunlockd
StateDirectory=faceunlockd
ProtectSystem=strict
ReadWritePaths=/var/lib/faceunlockd /run/faceunlockd

[Install]
WantedBy=multi-user.target

```

### PAM Configuration (`/etc/pam.d/`)

Add `pam_faceunlock.so` as `sufficient` at the top of the `auth` stack so password authentication remains a seamless fallback if face unlock times out or fails:

* **KDE Screen Locker (`/etc/pam.d/kde`):**

  ```
  #%PAM-1.0
  auth       sufficient   pam_faceunlock.so timeout=3000
  auth       include      system-login
  account    include      system-login
  password   include      system-login
  session    include      system-login
  
  ```

* **SDDM Display Manager (`/etc/pam.d/sddm`):**

  ```
  auth       sufficient   pam_faceunlock.so timeout=3000
  
  ```

*(Note: Always keep an active root TTY session open when editing `/etc/pam.d/*` files during initial testing to prevent accidental lockout.)*

## 8. Security & Threat Model Considerations

* **2D Webcam Limitations:** Even with MiniFASNet anti-spoofing, 2D RGB authentication is inherently less secure than 3D structured-light or capacitive fingerprint sensors against high-resolution replay attacks. Recommended as a convenience layer (`sufficient`) paired with a strong fallback password—never as the sole encryption key for LUKS or KWallet.

* **IPC Socket Permissions:** `/run/faceunlockd.sock` validates peer credentials via `SO_PEERCRED` (`getsockopt`) so only root-owned PAM processes (`sddm`, `kscreenlocker`, `sudo`) can request authentication, while enrollment requires explicit `sudo` privilege.

* **Zero Raw Image Persistence:** Raw webcam frames reside strictly in volatile RAM and are dropped immediately after tensor extraction; only non-reversible `512-d` float32 embeddings are persisted to disk.

## 9. Development Milestones

* \[x\] **Phase 1 (Vision Core):** Implement V4L2 frame capture + YuNet detection + Umeyama 5-point affine alignment in `faceunlock-vision`.

* \[x\] **Phase 2 (Anti-Spoof & Recognition):** Integrate MiniFASNetV2/V1SE ensemble and MobileFaceNet ONNX inference via `ort`.

* \[x\] **Phase 3 (Enrollment CLI):** Build `faceunlock-ctl` with EAR blink detection and 4-direction head pose state machine.

* \[x\] **Phase 4 (Daemon & IPC):** Build `faceunlockd` with Unix Domain Socket server, `SO_PEERCRED` verification, and `/var/lib/faceunlockd` storage.

* \[ \] **Phase 5 (PAM Integration):** Compile `pam_faceunlock.so` and validate against `pamtester`, `kscreenlocker`, and `sddm` on KDE Plasma.