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
    AuthPipeline, AuthPipelineConfig, CameraConfig, FaceDetector, FaceEmbedder, FrameAuthOutcome,
    FrameSource, InferenceConfig, LivenessDetector, MiniFasNetEnsemble, MobileFaceNetConfig,
    MobileFaceNetEmbedder, V4lCamera, YuNetConfig, YuNetDetector,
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
    let mut frames: usize = 15;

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
            other => {
                eprintln!("Unknown argument: {other}");
                eprintln!(
                    "Usage: phase2_demo [--device /dev/video0] [--models models] [--frames 15]"
                );
                std::process::exit(2);
            }
        }
    }

    let load_start = Instant::now();
    let mut detector = YuNetDetector::from_file(models_dir.join("yunet.onnx"), YuNetConfig::default())?;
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
    println!("Opened {} ({w}x{h} {})", device.display(), camera.pixel_format());

    // Capture a live reference embedding from the first valid live frame for self-match verification.
    let mut reference = Vec::new();
    println!("Waiting for a live face to capture an in-memory reference embedding...");
    for _ in 0..30 {
        let frame = camera.capture_frame()?;
        if let Some(face) = detector.detect_largest(&frame)? {
            let score = liveness.assess(&frame, &face.bbox)?;
            if score.is_live(0.85) {
                let aligned = frame.align_face_112(&face)?;
                let emb = embedder.extract(&aligned)?;
                println!(
                    "Captured reference {}-d embedding (real={:.3})",
                    emb.dim(),
                    score.real_probability()
                );
                reference.push(emb);
                break;
            }
        }
    }

    if reference.is_empty() {
        eprintln!("Could not capture a live reference face within 30 frames.");
        return Ok(());
    }

    let mut pipeline = AuthPipeline::new(
        detector,
        liveness,
        embedder,
        AuthPipelineConfig::default(),
    );

    for i in 1..=frames {
        let start = Instant::now();
        let outcome = pipeline.evaluate_next_frame(&mut camera, &reference)?;
        let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;

        match outcome {
            FrameAuthOutcome::LowLight { luminance } => {
                println!("[{i:02}] {elapsed_ms:6.1}ms | LOW LIGHT (Y={luminance:.1})");
            }
            FrameAuthOutcome::NoFace => {
                println!("[{i:02}] {elapsed_ms:6.1}ms | NO FACE");
            }
            FrameAuthOutcome::SpoofRejected { liveness, .. } => {
                println!(
                    "[{i:02}] {elapsed_ms:6.1}ms | SPOOF REJECTED (real={:.3}, print={:.3}, replay={:.3})",
                    liveness.real_probability(),
                    liveness.print_probability(),
                    liveness.replay_probability()
                );
            }
            FrameAuthOutcome::IdentityRejected {
                liveness,
                best_similarity,
                ..
            } => {
                println!(
                    "[{i:02}] {elapsed_ms:6.1}ms | IDENTITY REJECTED (real={:.3}, sim={:.3})",
                    liveness.real_probability(),
                    best_similarity.unwrap_or(0.0)
                );
            }
            FrameAuthOutcome::Authenticated {
                liveness,
                best_similarity,
                ..
            } => {
                println!(
                    "[{i:02}] {elapsed_ms:6.1}ms | AUTHENTICATED (real={:.3}, sim={:.3})",
                    liveness.real_probability(),
                    best_similarity
                );
            }
        }
    }

    Ok(())
}
