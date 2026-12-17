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
    AuthPipeline, AuthPipelineConfig, BlinkAuthPipeline, CameraConfig, EnrollmentConfig,
    EnrollmentMode, EnrollmentSession, EnrollmentStep, EyeBlinkConfig, EyeStateConfig,
    FaceAttribConfig, FaceAttribNetGlassesDetector, FaceMeshConfig, FaceMeshDetector,
    FrameAuthOutcome, FrameSource, InferenceConfig, LivenessPolicy, MiniFasNetEnsemble,
    MobileFaceNetConfig, MobileFaceNetEmbedder, MrlEyeStateClassifier, V4lCamera, YuNetConfig,
    YuNetDetector,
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

    let mode = if opts.glasses {
        EnrollmentMode::Single(Appearance::WithGlasses)
    } else if opts.no_prompt {
        EnrollmentMode::Single(Appearance::Standard)
    } else {
        EnrollmentMode::AutoDetect
    };

    let entries = capture_enrollment(paths, &mut camera, username, mode, opts)?;
    let replace_all = mode == EnrollmentMode::AutoDetect;
    let profile = save_or_merge_entries(&store, paths.data_dir, username, entries, replace_all)?;

    println!(
        "Profile summary for '{}': {} total embeddings (standard: {}, glasses: {}).",
        profile.username(),
        profile.entries().len(),
        profile.count_for_appearance(Appearance::Standard),
        profile.count_for_appearance(Appearance::WithGlasses)
    );
    Ok(())
}

fn capture_enrollment(
    paths: &RuntimePaths<'_>,
    camera: &mut V4lCamera,
    username: &str,
    mode: EnrollmentMode,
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
    let eye_state = MrlEyeStateClassifier::from_file(
        paths.models_dir.join("eye_state.onnx"),
        EyeStateConfig::default(),
    )?;
    let embedder = MobileFaceNetEmbedder::from_file(
        paths.models_dir.join("mobilefacenet.onnx"),
        MobileFaceNetConfig::default(),
    )?;
    let glasses_path = paths.models_dir.join("face_attrib_net.onnx");
    let glasses = if glasses_path.exists() {
        Some(FaceAttribNetGlassesDetector::from_file(
            glasses_path,
            FaceAttribConfig::default(),
        )?)
    } else {
        None
    };

    let mode_label = match mode {
        EnrollmentMode::AutoDetect => "auto-detect glasses (FaceAttribNet)",
        EnrollmentMode::Single(Appearance::Standard) => "WITHOUT glasses (standard)",
        EnrollmentMode::Single(Appearance::WithGlasses) => "WITH glasses",
    };
    println!("\nStarting enrollment for '{username}' [{mode_label}]:");
    println!("  [1/3] Center your face in front of the camera...");

    let config = EnrollmentConfig {
        require_passive_liveness: !opts.no_passive_liveness,
        frames_per_pose: opts.frames_per_pose.max(1),
        mode,
        blink: EyeBlinkConfig::default(),
        ..EnrollmentConfig::default()
    };
    let mut session = EnrollmentSession::new(
        detector, liveness, landmarks, eye_state, embedder, glasses, config,
    );

    let deadline = Instant::now() + Duration::from_secs(opts.timeout_secs.max(5));
    let mut framing_announced = false;
    let mut removal_announced = false;
    let mut active_pose: Option<(Appearance, PoseTarget)> = None;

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
                    "Multiple faces detected ({count}) — keep only your face in view"
                ));
            }
            EnrollmentStep::AnchorMismatch { similarity } => {
                print_status(&format!(
                    "Different face detected (sim={similarity:.2}) — keep only your face in view"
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
            EnrollmentStep::MaskDetected { probability } => {
                print_status(&format!(
                    "Face mask detected ({:.0}%) — please remove your mask to enroll",
                    probability * 100.0
                ));
            }
            EnrollmentStep::SunglassesDetected { probability } => {
                print_status(&format!(
                    "Sunglasses detected ({:.0}%) — please remove sunglasses (clear glasses are OK)",
                    probability * 100.0
                ));
            }
            EnrollmentStep::FramingProgress {
                stable_frames,
                required,
                glasses_detected,
                glasses_probability,
                ..
            } => {
                let glasses_note = if mode == EnrollmentMode::AutoDetect {
                    format!(
                        " | glasses={:.0}% ({})",
                        glasses_probability * 100.0,
                        if glasses_detected { "detected" } else { "none" }
                    )
                } else {
                    String::new()
                };
                print_status(&format!(
                    "Hold still... framing & liveness ({stable_frames}/{required}){glasses_note}"
                ));
                if stable_frames >= required && !framing_announced {
                    framing_announced = true;
                    clear_status_line();
                    if mode == EnrollmentMode::AutoDetect {
                        if glasses_detected {
                            println!(
                                "  [OK] Framing & liveness passed — glasses detected (2-step flow: glasses -> remove -> standard)."
                            );
                        } else {
                            println!(
                                "  [OK] Framing & liveness passed — no glasses detected (1-step standard scan)."
                            );
                        }
                    } else {
                        println!("  [OK] Framing & liveness passed.");
                    }
                    println!("  [2/3] Please BLINK naturally once to confirm liveness...");
                }
            }
            EnrollmentStep::BlinkProgress { blink, .. } => {
                print_status(&format!(
                    "Blink naturally (Eye Open L={:.0}% R={:.0}% {:?})",
                    blink.prob_open_left * 100.0,
                    blink.prob_open_right * 100.0,
                    blink.state
                ));
            }
            EnrollmentStep::BlinkVerified {
                appearance,
                two_step,
            } => {
                clear_status_line();
                println!("  [OK] Blink verified!");
                let step_note = if two_step { " (Step 1 of 2)" } else { "" };
                println!("  [3/3] 5-angle capture starting for '{appearance}'{step_note}...");
            }
            EnrollmentStep::PoseGuide {
                appearance,
                target,
                current,
                captured,
                required,
                pose_index,
                total_poses,
                ..
            } => {
                if active_pose != Some((appearance, target)) {
                    active_pose = Some((appearance, target));
                    clear_status_line();
                    println!(
                        "  -> [{appearance}] Pose {}/{}: {}",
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
            EnrollmentStep::AwaitGlassesRemoval {
                glasses_probability,
                clear_frames,
                required,
            } => {
                if !removal_announced {
                    removal_announced = true;
                    clear_status_line();
                    println!("\n  [OK] With-glasses pass complete!");
                    println!(
                        "  -> Please TAKE OFF your glasses and look at the camera — standard enrollment will continue automatically..."
                    );
                }
                print_status(&format!(
                    "Waiting for glasses removal ({clear_frames}/{required}, glasses={:.0}%)",
                    glasses_probability * 100.0
                ));
            }
            EnrollmentStep::DifferentPersonDuringTransition { similarity } => {
                print_status(&format!(
                    "Face mismatch during transition (sim={similarity:.2}) — please stay in front of the camera"
                ));
            }
            EnrollmentStep::GlassesRemovalVerified => {
                clear_status_line();
                println!(
                    "  [OK] Glasses removed! Continuing automatically with Step 2 of 2 (standard)..."
                );
                active_pose = None;
            }
            EnrollmentStep::Completed { entries } => {
                clear_status_line();
                println!("  [DONE] Captured {} embeddings total.", entries.len());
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
    replace: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    let bytes = std::fs::read(from)?;
    let entries = faceunlock_core::decode_enrolled_batch(&bytes)?;
    let store = BinaryFileProfileStore::new(data_dir);
    if glasses && !replace {
        let _ =
            save_or_merge_appearance(&store, data_dir, username, Appearance::WithGlasses, entries)?;
    } else {
        let _ = save_or_merge_entries(&store, data_dir, username, entries, replace)?;
    }
    let _ = std::fs::remove_file(from);
    Ok(())
}

fn save_or_merge_entries(
    store: &BinaryFileProfileStore,
    data_dir: &Path,
    username: &str,
    entries: Vec<EnrolledEmbedding>,
    replace_all: bool,
) -> Result<UserProfile, Box<dyn std::error::Error>> {
    let profile = if replace_all {
        UserProfile::new(username, entries)?
    } else {
        let mut standard = Vec::new();
        let mut glasses = Vec::new();
        for entry in entries {
            match entry.appearance() {
                Appearance::Standard => standard.push(entry),
                Appearance::WithGlasses => glasses.push(entry),
            }
        }

        let mut profile = match store.load(username) {
            Ok(existing) => existing,
            Err(_) => {
                let seed = if !standard.is_empty() {
                    standard.clone()
                } else {
                    glasses.clone()
                };
                UserProfile::new(username, seed)?
            }
        };

        if !standard.is_empty() {
            profile.upsert_appearance(Appearance::Standard, standard)?;
        }
        if !glasses.is_empty() {
            profile.upsert_appearance(Appearance::WithGlasses, glasses)?;
        }
        profile
    };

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
        "Saved profile for '{}' ({} embeddings total: standard={}, glasses={}) to {} (mode 0600).",
        username,
        profile.entries().len(),
        profile.count_for_appearance(Appearance::Standard),
        profile.count_for_appearance(Appearance::WithGlasses),
        saved_path.display()
    );
    Ok(profile)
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
    let cfg = AuthPipelineConfig {
        match_threshold: threshold,
        liveness_policy: policy,
        blink: EyeBlinkConfig::default(),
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
        let eye_state = MrlEyeStateClassifier::from_file(
            paths.models_dir.join("eye_state.onnx"),
            EyeStateConfig::default(),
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
        let mut pipeline = BlinkAuthPipeline::new(detector, eye_state, embedder, passive, cfg);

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
                "Blink to unlock (Eye Open L={:.0}% R={:.0}% {:?})",
                blink.prob_open_left * 100.0,
                blink.prob_open_right * 100.0,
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

pub fn run_authorize_enroll(
    socket_path: &Path,
    username: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut stream = UnixStream::connect(socket_path)?;
    stream.set_read_timeout(Some(Duration::from_secs(3)))?;
    stream.set_write_timeout(Some(Duration::from_secs(2)))?;

    write_message(
        &mut stream,
        &IpcRequest::IssueEnrollToken {
            username: username.to_owned(),
        },
    )?;
    let resp: IpcResponse = read_message(&mut stream)?;
    match resp {
        IpcResponse::EnrollToken { token } => {
            let mut hex = String::with_capacity(64);
            for b in token {
                use std::fmt::Write as _;
                let _ = write!(&mut hex, "{b:02x}");
            }
            println!("{hex}");
            Ok(())
        }
        IpcResponse::AuthFailed { reason } => {
            Err(format!("Daemon rejected enrollment authorization: {reason:?}").into())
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

#[cfg(test)]
mod tests {
    use super::*;
    use faceunlock_core::{Embedding, encode_enrolled_batch};

    #[test]
    fn re_enroll_replace_updates_all_appearances_while_merge_preserves_other() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "charo_ctl_replace_test_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let store = BinaryFileProfileStore::new(&dir);

        let emb_a = Embedding::from_raw(&[1.0, 0.0, 0.0]).unwrap();
        let emb_b = Embedding::from_raw(&[0.0, 1.0, 0.0]).unwrap();
        let emb_c = Embedding::from_raw(&[0.0, 0.0, 1.0]).unwrap();

        // 1. Initial full enroll with both glasses + standard
        let b1 = dir.join("b1.bin");
        std::fs::write(
            &b1,
            encode_enrolled_batch(&[
                EnrolledEmbedding::with_appearance(
                    PoseTarget::Center,
                    Appearance::WithGlasses,
                    emb_a.clone(),
                ),
                EnrolledEmbedding::with_appearance(
                    PoseTarget::Center,
                    Appearance::Standard,
                    emb_b.clone(),
                ),
            ])
            .unwrap(),
        )
        .unwrap();
        run_import_appearance(&dir, "yamada", &b1, false, true).unwrap();
        let p1 = store.load("yamada").unwrap();
        assert_eq!(p1.count_for_appearance(Appearance::Standard), 1);
        assert_eq!(p1.count_for_appearance(Appearance::WithGlasses), 1);

        // 2. Full Re-enroll without glasses (replace=true) clears stale glasses vectors
        let b2 = dir.join("b2.bin");
        std::fs::write(
            &b2,
            encode_enrolled_batch(&[EnrolledEmbedding::with_appearance(
                PoseTarget::Center,
                Appearance::Standard,
                emb_c.clone(),
            )])
            .unwrap(),
        )
        .unwrap();
        run_import_appearance(&dir, "yamada", &b2, false, true).unwrap();
        let p2 = store.load("yamada").unwrap();
        assert_eq!(p2.count_for_appearance(Appearance::Standard), 1);
        assert_eq!(p2.count_for_appearance(Appearance::WithGlasses), 0);

        // 3. Single-pass Add Glasses (replace=false) merges without wiping standard
        let b3 = dir.join("b3.bin");
        std::fs::write(
            &b3,
            encode_enrolled_batch(&[EnrolledEmbedding::with_appearance(
                PoseTarget::Center,
                Appearance::WithGlasses,
                emb_a,
            )])
            .unwrap(),
        )
        .unwrap();
        run_import_appearance(&dir, "yamada", &b3, false, false).unwrap();
        let p3 = store.load("yamada").unwrap();
        assert_eq!(p3.count_for_appearance(Appearance::Standard), 1);
        assert_eq!(p3.count_for_appearance(Appearance::WithGlasses), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
