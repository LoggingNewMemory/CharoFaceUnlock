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
use std::path::Path;
use std::time::{Duration, Instant};

use faceunlock_core::{
    BinaryFileProfileStore, PoseTarget, ProfileStore, UserProfile, validate_username,
};
use faceunlock_vision::{
    AuthPipeline, AuthPipelineConfig, BlinkAuthPipeline, CameraConfig, EnrollmentConfig,
    EnrollmentSession, EnrollmentStep, FaceMeshConfig, FaceMeshDetector, FrameAuthOutcome,
    FrameSource, InferenceConfig, LivenessPolicy, MiniFasNetEnsemble, MobileFaceNetConfig,
    MobileFaceNetEmbedder, V4lCamera, YuNetConfig, YuNetDetector,
};

pub struct RuntimePaths<'a> {
    pub data_dir: &'a Path,
    pub models_dir: &'a Path,
    pub device: &'a Path,
}

pub fn run_enroll(
    paths: &RuntimePaths<'_>,
    username: &str,
    frames_per_pose: usize,
    timeout_secs: u64,
    no_passive_liveness: bool,
) -> Result<(), Box<dyn std::error::Error>> {
    validate_username(username)?;
    let store = BinaryFileProfileStore::new(paths.data_dir);

    println!("Loading ONNX models from {}...", paths.models_dir.display());
    let detector = YuNetDetector::from_file(
        paths.models_dir.join("yunet.onnx"),
        YuNetConfig::default(),
    )?;
    let liveness = if no_passive_liveness {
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

    let mut camera = V4lCamera::open(&CameraConfig::default().with_device(paths.device))?;
    let (w, h) = camera.resolution();
    println!(
        "Camera ready: {} ({w}x{h} {})",
        paths.device.display(),
        camera.pixel_format()
    );
    println!("Starting enrollment for user '{username}':");
    println!("  [1/3] Center your face in front of the camera...");

    let config = EnrollmentConfig {
        require_passive_liveness: !no_passive_liveness,
        frames_per_pose: frames_per_pose.max(1),
        ..EnrollmentConfig::default()
    };
    let mut session = EnrollmentSession::new(detector, liveness, landmarks, embedder, config);

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.max(5));
    let mut framing_announced = false;
    let mut active_pose: Option<PoseTarget> = None;

    loop {
        if Instant::now() > deadline {
            println!();
            return Err(format!("Enrollment timed out after {timeout_secs}s").into());
        }

        match session.process_next_frame(&mut camera)? {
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
                let count = entries.len();
                let profile = UserProfile::new(username, entries)?;
                let saved_path = match store.save(&profile) {
                    Ok(path) => path,
                    Err(err) => {
                        return Err(format!(
                            "{err}\nHint: run with `sudo` for {} or pass `--data-dir ./local_users` for local testing.",
                            paths.data_dir.display()
                        )
                        .into());
                    }
                };
                println!(
                    "Enrollment complete! Saved {count} L2-normalized embeddings to {} (mode 0600).",
                    saved_path.display()
                );
                return Ok(());
            }
        }
    }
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

    let detector = YuNetDetector::from_file(
        paths.models_dir.join("yunet.onnx"),
        YuNetConfig::default(),
    )?;
    let embedder = MobileFaceNetEmbedder::from_file(
        paths.models_dir.join("mobilefacenet.onnx"),
        MobileFaceNetConfig::default(),
    )?;

    let mut camera = V4lCamera::open(&CameraConfig::default().with_device(paths.device))?;
    let cfg = AuthPipelineConfig {
        match_threshold: threshold,
        liveness_policy: policy,
        ..AuthPipelineConfig::default()
    };

    let start = Instant::now();
    let deadline = start + Duration::from_millis(timeout_ms.max(500));

    println!(
        "Verifying user '{username}' ({} enrolled vectors, policy={policy:?}, timeout={timeout_ms}ms)...",
        enrolled.len()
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
                    "  - {:<20} {:>2} embeddings (v{}, created_unix={})",
                    profile.username(),
                    profile.entries().len(),
                    profile.version(),
                    profile.created_unix_secs()
                );
            }
            Err(err) => {
                println!("  - {:<20} <unreadable: {err}>", username);
            }
        }
    }
    Ok(())
}

pub fn run_remove(data_dir: &Path, username: &str) -> Result<(), Box<dyn std::error::Error>> {
    let store = BinaryFileProfileStore::new(data_dir);
    store.delete(username)?;
    println!("Removed face profile for '{username}'.");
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
