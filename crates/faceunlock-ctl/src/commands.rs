// CharoFaceUnlock - Rust based Face Unlock for Linux
// Copyright (C) 2026 Kana Wesley Yamada
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <https://www.gnu.org/licenses/>.

use std::io::{self, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::time::{Duration, Instant};

use faceunlock_core::{
    Appearance, AuthPolicy, AuthRequest, BinaryFileProfileStore, EnrolledEmbedding, IpcRequest,
    IpcResponse, PoseTarget, ProfileStore, UserProfile, read_message, validate_username,
    write_message,
};
use faceunlock_vision::{
    AuthPipeline, AuthPipelineConfig, BlinkAuthPipeline, BlinkConfig, CameraConfig,
    EnrollmentConfig, EnrollmentSession, EnrollmentStep, FaceMeshConfig, FaceMeshDetector,
    FrameAuthOutcome, FrameSource, InferenceConfig, LivenessPolicy, MiniFasNetEnsemble,
    MobileFaceNetConfig, MobileFaceNetEmbedder, V4lCamera, YuNetConfig, YuNetDetector,
};

pub struct RuntimePaths<'a> {
    pub data_dir: &'a Path,
    pub models_dir: &'a Path,
    pub device: &'a Path,
}

pub struct EnrollOptions {
    pub glasses: bool,
    pub no_prompt: bool,
    pub frames_per_pose: usize,
    pub timeout_secs: u64,
    pub no_passive_liveness: bool,
}

pub fn run_enroll(
    paths: &RuntimePaths<'_>,
    username: &str,
    opts: &EnrollOptions,
) -> Result<(), Box<dyn std::error::Error>> {
    validate_username(username)?;
    let store = BinaryFileProfileStore::new(paths.data_dir);

    println!("Loading ONNX models from {}...", paths.models_dir.display());
    let mut camera = V4lCamera::open(&CameraConfig::default().with_device(paths.device))?;
    let (w, h) = camera.resolution();
    println!(
        "Camera ready: {} ({w}x{h} {})",
        paths.device.display(),
        camera.pixel_format()
    );

    let first_appearance = if opts.glasses {
        Appearance::WithGlasses
    } else {
        Appearance::Standard
    };

    let entries = capture_appearance(paths, &mut camera, username, first_appearance, opts)?;
    let mut profile =
        save_or_merge_appearance(&store, paths.data_dir, username, first_appearance, entries)?;

    // Motorola / Face ID style follow-up: offer to add an alternate glasses appearance right away.
    if !opts.glasses
        && !opts.no_prompt
        && prompt_yes_no("Do you wear glasses? Enroll a 'with glasses' appearance now? [y/N]: ")
    {
        println!("Put on your glasses and press Enter when ready...");
        let mut buf = String::new();
        let _ = io::stdin().read_line(&mut buf);

        let glasses_entries =
            capture_appearance(paths, &mut camera, username, Appearance::WithGlasses, opts)?;
        profile = save_or_merge_appearance(
            &store,
            paths.data_dir,
            username,
            Appearance::WithGlasses,
            glasses_entries,
        )?;
    }

    println!(
        "Profile summary for '{}': {} total embeddings (standard: {}, glasses: {}).",
        profile.username(),
        profile.entries().len(),
        profile.count_for_appearance(Appearance::Standard),
        profile.count_for_appearance(Appearance::WithGlasses)
    );
    Ok(())
}

fn capture_appearance(
    paths: &RuntimePaths<'_>,
    camera: &mut V4lCamera,
    username: &str,
    appearance: Appearance,
    opts: &EnrollOptions,
) -> Result<Vec<EnrolledEmbedding>, Box<dyn std::error::Error>> {
    let detector =
        YuNetDetector::from_file(paths.models_dir.join("yunet.onnx"), YuNetConfig::default())?;
    let liveness = if opts.no_passive_liveness {
        None
    } else {
        Some(MiniFasNetEnsemble::from_files(
            paths.models_dir.join("minifasnet_v2.onnx"),
            paths.models_dir.join("minifasnet_v1se.onnx"),
            InferenceConfig::default(),
        )?)
    };
    let landmarks = FaceMeshDetector::from_file(
        paths.models_dir.join("facemesh.onnx"),
        FaceMeshConfig::default(),
    )?;
    let embedder = MobileFaceNetEmbedder::from_file(
        paths.models_dir.join("mobilefacenet.onnx"),
        MobileFaceNetConfig::default(),
    )?;

    let label = match appearance {
        Appearance::Standard => "WITHOUT glasses (standard)",
        Appearance::WithGlasses => "WITH glasses",
    };
    println!("\nStarting enrollment for '{username}' [{label}]:");
    println!("  [1/3] Center your face in front of the camera...");

    let blink = match appearance {
        Appearance::Standard => BlinkConfig::default(),
        Appearance::WithGlasses => BlinkConfig::for_glasses(),
    };
    let config = EnrollmentConfig {
        require_passive_liveness: !opts.no_passive_liveness,
        frames_per_pose: opts.frames_per_pose.max(1),
        appearance,
        blink,
        ..EnrollmentConfig::default()
    };
    let mut session = EnrollmentSession::new(detector, liveness, landmarks, embedder, config);

    let deadline = Instant::now() + Duration::from_secs(opts.timeout_secs.max(5));
    let mut framing_announced = false;
    let mut active_pose: Option<PoseTarget> = None;

    loop {
        if Instant::now() > deadline {
            println!();
            return Err(format!("Enrollment timed out after {}s", opts.timeout_secs).into());
        }

        match session.process_next_frame(camera)? {
            EnrollmentStep::LowLight { luminance } => {
                print_status(&format!(
                    "Low light (Y={luminance:.1} < 40) — improve lighting"
                ));
            }
            EnrollmentStep::NoFace => {
                print_status("No face detected — look at the camera");
            }
            EnrollmentStep::MultipleFaces { count } => {
                print_status(&format!(
                    "Detected {count} faces — ensure only one face is visible"
                ));
            }
            EnrollmentStep::FaceTooSmall { height_ratio } => {
                print_status(&format!(
                    "Move closer to the camera (face height {:.0}%)",
                    height_ratio * 100.0
                ));
            }
            EnrollmentStep::FaceNotCentered { .. } => {
                print_status("Center your face in the middle of the frame");
            }
            EnrollmentStep::SpoofRejected { liveness } => {
                print_status(&format!(
                    "Liveness check failed (real={:.2} < 0.90) — hold face steady in good light",
                    liveness.real_probability()
                ));
            }
            EnrollmentStep::FramingProgress {
                stable_frames,
                required,
                ..
            } => {
                print_status(&format!(
                    "Hold still... framing & liveness ({stable_frames}/{required})"
                ));
                if stable_frames >= required && !framing_announced {
                    framing_announced = true;
                    clear_status_line();
                    println!("  [OK] Framing & liveness passed.");
                    println!("  [2/3] Please BLINK naturally once to confirm liveness...");
                }
            }
            EnrollmentStep::BlinkProgress { blink } => {
                print_status(&format!(
                    "Blink naturally (EAR L={:.2}/{:.2} R={:.2}/{:.2} {:?})",
                    blink.ear_left,
                    blink.baseline_left,
                    blink.ear_right,
                    blink.baseline_right,
                    blink.state
                ));
            }
            EnrollmentStep::BlinkVerified => {
                clear_status_line();
                println!("  [OK] Blink verified!");
                println!("  [3/3] 5-angle capture starting...");
            }
            EnrollmentStep::PoseGuide {
                target,
                current,
                captured,
                required,
                pose_index,
                total_poses,
            } => {
                if active_pose != Some(target) {
                    active_pose = Some(target);
                    clear_status_line();
                    println!(
                        "  -> Pose {}/{}: {}",
                        pose_index + 1,
                        total_poses,
                        target.prompt()
                    );
                }
                print_status(&format!(
                    "{:?} ({captured}/{required}) | yaw={:+5.1}° pitch={:+5.1}°",
                    target, current.yaw_deg, current.pitch_deg
                ));
            }
            EnrollmentStep::PoseSampleCaptured {
                target,
                current,
                captured,
                required,
                ..
            } => {
                print_status(&format!(
                    "Captured {:?} ({captured}/{required}) | yaw={:+5.1}° pitch={:+5.1}°",
                    target, current.yaw_deg, current.pitch_deg
                ));
                if captured >= required {
                    clear_status_line();
                    println!("  [OK] {:?} captured ({captured}/{required}).", target);
                }
            }
            EnrollmentStep::Completed { entries } => {
                clear_status_line();
                println!(
                    "  [DONE] Captured {} embeddings for '{appearance}'.",
                    entries.len()
                );
                return Ok(entries);
            }
        }
    }
}

pub fn run_import_appearance(
    data_dir: &Path,
    username: &str,
    from: &Path,
    glasses: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(from)?;
    let entries = faceunlock_core::decode_enrolled_batch(&bytes)?;
    let appearance = if glasses {
        Appearance::WithGlasses
    } else {
        Appearance::Standard
    };
    let store = BinaryFileProfileStore::new(data_dir);
    let _ = save_or_merge_appearance(&store, data_dir, username, appearance, entries)?;
    let _ = std::fs::remove_file(from);
    Ok(())
}

fn save_or_merge_appearance(
    store: &BinaryFileProfileStore,
    data_dir: &Path,
    username: &str,
    appearance: Appearance,
    entries: Vec<EnrolledEmbedding>,
) -> Result<UserProfile, Box<dyn std::error::Error>> {
    let mut profile = match store.load(username) {
        Ok(existing) => existing,
        Err(_) => UserProfile::new(username, entries.clone())?,
    };
    profile.upsert_appearance(appearance, entries)?;

    let saved_path = match store.save(&profile) {
        Ok(path) => path,
        Err(err) => {
            return Err(format!(
                "{err}\nHint: run with `sudo` for {} or pass `--data-dir ./local_users` for local testing.",
                data_dir.display()
            )
            .into());
        }
    };
    println!(
        "Saved '{}' ({} embeddings total) to {} (mode 0600).",
        appearance,
        profile.entries().len(),
        saved_path.display()
    );
    Ok(profile)
}

pub fn run_verify(
    paths: &RuntimePaths<'_>,
    username: &str,
    policy: LivenessPolicy,
    threshold: f32,
    timeout_ms: u64,
) -> Result<bool, Box<dyn std::error::Error>> {
    let store = BinaryFileProfileStore::new(paths.data_dir);
    let profile = store.load(username)?;
    let enrolled = profile.embeddings();

    let detector =
        YuNetDetector::from_file(paths.models_dir.join("yunet.onnx"), YuNetConfig::default())?;
    let embedder = MobileFaceNetEmbedder::from_file(
        paths.models_dir.join("mobilefacenet.onnx"),
        MobileFaceNetConfig::default(),
    )?;

    let mut camera = V4lCamera::open(&CameraConfig::default().with_device(paths.device))?;
    let blink_cfg = if profile.has_glasses() {
        BlinkConfig::for_glasses()
    } else {
        BlinkConfig::default()
    };
    let cfg = AuthPipelineConfig {
        match_threshold: threshold,
        liveness_policy: policy,
        blink: blink_cfg,
        ..AuthPipelineConfig::default()
    };

    let start = Instant::now();
    let deadline = start + Duration::from_millis(timeout_ms.max(500));

    println!(
        "Verifying user '{username}' (standard: {}, glasses: {}, policy={policy:?}, timeout={timeout_ms}ms)...",
        profile.count_for_appearance(Appearance::Standard),
        profile.count_for_appearance(Appearance::WithGlasses),
    );

    if policy == LivenessPolicy::Passive {
        let liveness = MiniFasNetEnsemble::from_files(
            paths.models_dir.join("minifasnet_v2.onnx"),
            paths.models_dir.join("minifasnet_v1se.onnx"),
            InferenceConfig::default(),
        )?;
        let mut pipeline = AuthPipeline::new(detector, liveness, embedder, cfg);

        while Instant::now() < deadline {
            let outcome = pipeline.evaluate_next_frame(&mut camera, &enrolled)?;
            if handle_verify_outcome(&outcome, start.elapsed()) {
                return Ok(true);
            }
        }
    } else {
        let landmarks = FaceMeshDetector::from_file(
            paths.models_dir.join("facemesh.onnx"),
            FaceMeshConfig::default(),
        )?;
        let passive = if policy == LivenessPolicy::PassiveAndBlink {
            Some(MiniFasNetEnsemble::from_files(
                paths.models_dir.join("minifasnet_v2.onnx"),
                paths.models_dir.join("minifasnet_v1se.onnx"),
                InferenceConfig::default(),
            )?)
        } else {
            None
        };
        let mut pipeline = BlinkAuthPipeline::new(detector, landmarks, embedder, passive, cfg);

        while Instant::now() < deadline {
            let outcome = pipeline.evaluate_next_frame(&mut camera, &enrolled)?;
            if handle_verify_outcome(&outcome, start.elapsed()) {
                return Ok(true);
            }
        }
    }

    clear_status_line();
    println!("Verification FAILED (timed out after {timeout_ms}ms).");
    Ok(false)
}

fn handle_verify_outcome(outcome: &FrameAuthOutcome, elapsed: Duration) -> bool {
    match outcome {
        FrameAuthOutcome::LowLight { luminance } => {
            print_status(&format!("Low light (Y={luminance:.1})"));
            false
        }
        FrameAuthOutcome::NoFace => {
            print_status("Looking for face...");
            false
        }
        FrameAuthOutcome::SpoofRejected { liveness, .. } => {
            print_status(&format!(
                "Spoof rejected (real={:.3})",
                liveness.real_probability()
            ));
            false
        }
        FrameAuthOutcome::RigidStaticRejected {
            internal_span,
            global_shift,
            ..
        } => {
            print_status(&format!(
                "Static/rigid photo suspected (3D span={internal_span:.4}, shift={global_shift:.3})"
            ));
            false
        }
        FrameAuthOutcome::AwaitingConsensus {
            streak,
            required,
            similarity,
            ..
        } => {
            print_status(&format!(
                "Confirming match ({streak}/{required}, sim={similarity:.3})..."
            ));
            false
        }
        FrameAuthOutcome::AwaitingBlink { blink, .. } => {
            print_status(&format!(
                "Blink to unlock (EAR L={:.2}/{:.2} R={:.2}/{:.2} {:?})",
                blink.ear_left,
                blink.baseline_left,
                blink.ear_right,
                blink.baseline_right,
                blink.state
            ));
            false
        }
        FrameAuthOutcome::IdentityRejected {
            best_similarity, ..
        } => {
            print_status(&format!(
                "Face did not match (best_sim={:.3})",
                best_similarity.unwrap_or(0.0)
            ));
            false
        }
        FrameAuthOutcome::Authenticated {
            best_similarity,
            liveness,
            ..
        } => {
            clear_status_line();
            let passive_str = liveness
                .map(|l| format!(", real={:.3}", l.real_probability()))
                .unwrap_or_default();
            println!(
                "AUTHENTICATED in {:.0} ms (sim={best_similarity:.3}{passive_str})",
                elapsed.as_secs_f64() * 1000.0
            );
            true
        }
    }
}

pub fn run_list(data_dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let store = BinaryFileProfileStore::new(data_dir);
    let users = store.list_users()?;
    if users.is_empty() {
        println!("No enrolled users found in {}.", data_dir.display());
        return Ok(());
    }

    println!("Enrolled users in {}:", data_dir.display());
    for username in users {
        match store.load(&username) {
            Ok(profile) => {
                println!(
                    "  - {:<20} {:>2} embeddings (standard: {}, glasses: {}, v{})",
                    profile.username(),
                    profile.entries().len(),
                    profile.count_for_appearance(Appearance::Standard),
                    profile.count_for_appearance(Appearance::WithGlasses),
                    profile.version(),
                );
            }
            Err(err) => {
                println!("  - {:<20} <unreadable: {err}>", username);
            }
        }
    }
    Ok(())
}

pub fn run_remove(
    data_dir: &Path,
    username: &str,
    glasses_only: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let store = BinaryFileProfileStore::new(data_dir);
    if !glasses_only {
        store.delete(username)?;
        println!("Removed face profile for '{username}'.");
        return Ok(());
    }

    let mut profile = store.load(username)?;
    if !profile.has_glasses() {
        println!("User '{username}' does not have a 'with glasses' appearance enrolled.");
        return Ok(());
    }

    if profile.remove_appearance(Appearance::WithGlasses) {
        store.save(&profile)?;
        println!(
            "Removed 'with glasses' appearance for '{username}' ({} standard embeddings kept).",
            profile.entries().len()
        );
    } else {
        store.delete(username)?;
        println!("Removed 'with glasses' appearance (no remaining embeddings; profile deleted).");
    }
    Ok(())
}

fn prompt_yes_no(prompt: &str) -> bool {
    print!("{prompt}");
    let _ = io::stdout().flush();
    let mut answer = String::new();
    if io::stdin().read_line(&mut answer).is_err() {
        return false;
    }
    matches!(answer.trim().to_ascii_lowercase().as_str(), "y" | "yes")
}

fn print_status(msg: &str) {
    print!("\r\x1b[2K  {msg}");
    let _ = io::stdout().flush();
}

fn clear_status_line() {
    print!("\r\x1b[2K");
    let _ = io::stdout().flush();
}

pub fn run_ping(socket_path: &Path) -> Result<(), Box<dyn std::error::Error>> {
    let mut stream = UnixStream::connect(socket_path)?;
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;

    write_message(&mut stream, &IpcRequest::Ping)?;
    let resp: IpcResponse = read_message(&mut stream)?;
    match resp {
        IpcResponse::Pong { version } => {
            println!(
                "charoface is alive (version {version}) at {}",
                socket_path.display()
            );
            Ok(())
        }
        IpcResponse::AuthFailed { reason } => {
            Err(format!("Daemon rejected ping: {reason:?}").into())
        }
        other => Err(format!("Unexpected daemon response: {other:?}").into()),
    }
}

pub fn run_daemon_auth(
    socket_path: &Path,
    username: &str,
    policy: Option<AuthPolicy>,
    timeout_ms: u64,
) -> Result<bool, Box<dyn std::error::Error>> {
    let auth_req = AuthRequest::with_policy(username, timeout_ms, policy)?;
    let mut stream = UnixStream::connect(socket_path)?;
    // Give the socket read timeout a buffer above the requested auth timeout.
    stream.set_read_timeout(Some(Duration::from_millis(auth_req.timeout_ms() + 3000)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;

    write_message(&mut stream, &IpcRequest::Authenticate(auth_req))?;
    let resp: IpcResponse = read_message(&mut stream)?;
    match resp {
        IpcResponse::AuthSuccess {
            username,
            similarity,
            elapsed_ms,
        } => {
            println!("DAEMON AUTHENTICATED '{username}' in {elapsed_ms} ms (sim={similarity:.3})");
            Ok(true)
        }
        IpcResponse::AuthFailed { reason } => {
            println!("DAEMON AUTH FAILED: {reason:?}");
            Ok(false)
        }
        other => Err(format!("Unexpected daemon response: {other:?}").into()),
    }
}
