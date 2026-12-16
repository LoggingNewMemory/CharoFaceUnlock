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

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use faceunlock_vision::{
    AuthPipeline, AuthPipelineConfig, BlinkAuthPipeline, CameraConfig, FaceDetector, FaceEmbedder,
    FaceMeshConfig, FaceMeshDetector, FrameAuthOutcome, FrameSource, InferenceConfig,
    LivenessPolicy, LivenessScore, MiniFasNetEnsemble, MobileFaceNetConfig, MobileFaceNetEmbedder,
    V4lCamera, YuNetConfig, YuNetDetector,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut device = PathBuf::from("/dev/video0");
    let mut models_dir = PathBuf::from("models");
    let mut frames: usize = 90;
    let mut liveness_only = false;
    let mut policy = LivenessPolicy::Passive;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => {
                if let Some(v) = args.next() {
                    device = PathBuf::from(v);
                }
            }
            "--models" => {
                if let Some(v) = args.next() {
                    models_dir = PathBuf::from(v);
                }
            }
            "--frames" => {
                if let Some(v) = args.next() {
                    frames = v.parse()?;
                }
            }
            "--liveness-only" => {
                liveness_only = true;
            }
            "--blink" => {
                policy = LivenessPolicy::Blink;
            }
            "--passive-and-blink" => {
                policy = LivenessPolicy::PassiveAndBlink;
            }
            other => {
                eprintln!("Unknown argument: {other}");
                eprintln!(
                    "Usage: phase2_demo [--device /dev/video0] [--models models] [--frames 90] [--liveness-only | --blink | --passive-and-blink]"
                );
                std::process::exit(2);
            }
        }
    }

    let load_start = Instant::now();
    let mut detector =
        YuNetDetector::from_file(models_dir.join("yunet.onnx"), YuNetConfig::default())?;
    let mut liveness = MiniFasNetEnsemble::from_files(
        models_dir.join("minifasnet_v2.onnx"),
        models_dir.join("minifasnet_v1se.onnx"),
        InferenceConfig::default(),
    )?;
    let mut embedder = MobileFaceNetEmbedder::from_file(
        models_dir.join("mobilefacenet.onnx"),
        MobileFaceNetConfig::default(),
    )?;
    println!(
        "Loaded YuNet + MiniFASNetV2/V1SE + MobileFaceNet in {:.1} ms",
        load_start.elapsed().as_secs_f64() * 1000.0
    );

    let mut camera = V4lCamera::open(&CameraConfig::default().with_device(&device))?;
    let (w, h) = camera.resolution();
    println!(
        "Opened {} ({w}x{h} {})",
        device.display(),
        camera.pixel_format()
    );

    if liveness_only {
        println!(
            "Running per-model liveness diagnostics (hold face or phone ~25-35cm from camera)..."
        );
        for i in 1..=frames {
            let start = Instant::now();
            let frame = camera.capture_frame()?;
            let Some(face) = detector.detect_largest(&frame)? else {
                println!("[{i:02}] NO FACE");
                continue;
            };
            let per_model = liveness.assess_each(&frame, &face.bbox)?;
            let scores: Vec<LivenessScore> = per_model.iter().map(|(_, s)| *s).collect();
            let avg = LivenessScore::average(&scores)?;
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            let verdict = if avg.is_live(0.85) { "REAL" } else { "SPOOF" };

            print!(
                "[{i:02}] {ms:5.1}ms | {verdict:5} | bbox={:.0}x{:.0} | ENS[P={:.3} R={:.3} Rep={:.3}]",
                face.bbox.width,
                face.bbox.height,
                avg.print_probability(),
                avg.real_probability(),
                avg.replay_probability()
            );
            for (scale, s) in &per_model {
                print!(
                    " | {scale:.1}x[P={:.3} R={:.3} Rep={:.3}]",
                    s.print_probability(),
                    s.real_probability(),
                    s.replay_probability()
                );
            }
            println!();
        }
        return Ok(());
    }

    // Capture an in-memory reference embedding from your face first.
    let mut reference = Vec::new();
    println!("Look at the camera to capture an in-memory reference embedding...");
    for _ in 0..30 {
        let frame = camera.capture_frame()?;
        if let Some(face) = detector.detect_largest(&frame)? {
            let aligned = frame.align_face_112(&face)?;
            let emb = embedder.extract(&aligned)?;
            println!("Captured reference {}-d embedding!", emb.dim());
            reference.push(emb);
            break;
        }
    }

    if reference.is_empty() {
        eprintln!("Could not detect a face within 30 frames.");
        return Ok(());
    }

    if matches!(
        policy,
        LivenessPolicy::Blink | LivenessPolicy::PassiveAndBlink
    ) {
        let mesh_start = Instant::now();
        let landmarks = FaceMeshDetector::from_file(
            models_dir.join("facemesh.onnx"),
            FaceMeshConfig::default(),
        )?;
        println!(
            "Loaded MediaPipe FaceMesh 468-point landmarks in {:.1} ms",
            mesh_start.elapsed().as_secs_f64() * 1000.0
        );
        println!("Blink once to authenticate...");

        let cfg = AuthPipelineConfig {
            liveness_policy: policy,
            ..AuthPipelineConfig::default()
        };
        let passive_opt = if policy == LivenessPolicy::PassiveAndBlink {
            Some(liveness)
        } else {
            None
        };
        let mut pipeline = BlinkAuthPipeline::new(detector, landmarks, embedder, passive_opt, cfg);

        for i in 1..=frames {
            let start = Instant::now();
            let outcome = pipeline.evaluate_next_frame(&mut camera, &reference)?;
            let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
            print_outcome(i, elapsed_ms, &outcome);
            if outcome.is_authenticated() {
                println!("Unlocked! Resetting blink state so you can test again...");
                pipeline.reset();
            }
        }
        return Ok(());
    }

    let mut pipeline =
        AuthPipeline::new(detector, liveness, embedder, AuthPipelineConfig::default());

    for i in 1..=frames {
        let start = Instant::now();
        let outcome = pipeline.evaluate_next_frame(&mut camera, &reference)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
        print_outcome(i, elapsed_ms, &outcome);
    }

    Ok(())
}

fn print_outcome(i: usize, elapsed_ms: f64, outcome: &FrameAuthOutcome) {
    match outcome {
        FrameAuthOutcome::LowLight { luminance } => {
            println!("[{i:02}] {elapsed_ms:6.1}ms | LOW LIGHT (Y={luminance:.1})");
        }
        FrameAuthOutcome::NoFace => {
            println!("[{i:02}] {elapsed_ms:6.1}ms | NO FACE");
        }
        FrameAuthOutcome::SpoofRejected {
            detection,
            liveness,
        } => {
            println!(
                "[{i:02}] {elapsed_ms:6.1}ms | SPOOF REJECTED    (bbox={:.0}x{:.0} P={:.3} R={:.3} Rep={:.3})",
                detection.bbox.width,
                detection.bbox.height,
                liveness.print_probability(),
                liveness.real_probability(),
                liveness.replay_probability()
            );
        }
        FrameAuthOutcome::RigidStaticRejected {
            internal_span,
            global_shift,
            ..
        } => {
            println!(
                "[{i:02}] {elapsed_ms:6.1}ms | RIGID/STATIC      (3D span={internal_span:.4} shift={global_shift:.3})",
            );
        }
        FrameAuthOutcome::AwaitingConsensus {
            streak,
            required,
            similarity,
            ..
        } => {
            println!(
                "[{i:02}] {elapsed_ms:6.1}ms | CONSENSUS {streak}/{required}     (sim={similarity:.3})",
            );
        }
        FrameAuthOutcome::AwaitingBlink {
            detection, blink, ..
        } => {
            println!(
                "[{i:02}] {elapsed_ms:6.1}ms | AWAITING BLINK    (bbox={:.0}x{:.0} EAR L={:.3} (base={:.3}) | R={:.3} (base={:.3}) | state={:?})",
                detection.bbox.width,
                detection.bbox.height,
                blink.ear_left,
                blink.baseline_left,
                blink.ear_right,
                blink.baseline_right,
                blink.state
            );
        }
        FrameAuthOutcome::IdentityRejected {
            detection,
            liveness,
            best_similarity,
        } => {
            let r = liveness.map(|l| l.real_probability()).unwrap_or(-1.0);
            println!(
                "[{i:02}] {elapsed_ms:6.1}ms | IDENTITY REJECTED (bbox={:.0}x{:.0} R={r:.3} sim={:.3})",
                detection.bbox.width,
                detection.bbox.height,
                best_similarity.unwrap_or(0.0)
            );
        }
        FrameAuthOutcome::Authenticated {
            detection,
            liveness,
            best_similarity,
        } => {
            let r = liveness.map(|l| l.real_probability()).unwrap_or(-1.0);
            println!(
                "[{i:02}] {elapsed_ms:6.1}ms | AUTHENTICATED     (bbox={:.0}x{:.0} R={r:.3} sim={:.3})",
                detection.bbox.width, detection.bbox.height, best_similarity
            );
        }
    }
}
