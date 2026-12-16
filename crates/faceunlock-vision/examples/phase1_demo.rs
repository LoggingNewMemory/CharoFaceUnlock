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
    CameraConfig, FaceDetector, FrameSource, V4lCamera, YuNetConfig, YuNetDetector,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut device = PathBuf::from("/dev/video0");
    let mut model = PathBuf::from("models/yunet.onnx");
    let mut max_frames: usize = 30;
    let mut save_aligned: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--device" => {
                if let Some(v) = args.next() {
                    device = PathBuf::from(v);
                }
            }
            "--model" => {
                if let Some(v) = args.next() {
                    model = PathBuf::from(v);
                }
            }
            "--frames" => {
                if let Some(v) = args.next() {
                    max_frames = v.parse()?;
                }
            }
            "--save-aligned" => {
                if let Some(v) = args.next() {
                    save_aligned = Some(PathBuf::from(v));
                }
            }
            other => {
                eprintln!("Unknown argument: {other}");
                eprintln!(
                    "Usage: phase1_demo [--device /dev/video0] [--model models/yunet.onnx] [--frames 30] [--save-aligned out.png]"
                );
                std::process::exit(2);
            }
        }
    }

    let load_start = Instant::now();
    let mut detector = YuNetDetector::from_file(&model, YuNetConfig::default())?;
    println!(
        "Loaded YuNet model from {} in {:.1} ms",
        model.display(),
        load_start.elapsed().as_secs_f64() * 1000.0
    );

    let cam_start = Instant::now();
    let cam_config = CameraConfig::default().with_device(&device);
    let mut camera = V4lCamera::open(&cam_config)?;
    let (width, height) = camera.resolution();
    println!(
        "Opened {} ({}x{} {}) + warmup in {:.1} ms",
        device.display(),
        width,
        height,
        camera.pixel_format(),
        cam_start.elapsed().as_secs_f64() * 1000.0
    );

    for i in 1..=max_frames {
        let frame_start = Instant::now();
        let frame = camera.capture_frame()?;
        let capture_ms = frame_start.elapsed().as_secs_f64() * 1000.0;
        let lum = frame.mean_luminance();

        let detect_start = Instant::now();
        let largest = detector.detect_largest(&frame)?;
        let detect_ms = detect_start.elapsed().as_secs_f64() * 1000.0;

        if let Some(face) = largest {
            let align_start = Instant::now();
            let aligned = frame.align_face_112(&face)?;
            let align_ms = align_start.elapsed().as_secs_f64() * 1000.0;

            println!(
                "[frame {i:02}] Y={lum:5.1} | capture={capture_ms:5.1}ms detect={detect_ms:5.2}ms align={align_ms:4.2}ms | score={:.3} bbox=({:.0},{:.0},{:.0}x{:.0}) aligned={}x{}",
                face.score,
                face.bbox.x,
                face.bbox.y,
                face.bbox.width,
                face.bbox.height,
                aligned.width(),
                aligned.height()
            );

            if let Some(ref out_path) = save_aligned {
                aligned.to_rgb_image().save(out_path)?;
                println!("Saved aligned 112x112 face crop to {}", out_path.display());
                break;
            }
        } else {
            println!(
                "[frame {i:02}] Y={lum:5.1} | capture={capture_ms:5.1}ms detect={detect_ms:5.2}ms | no face detected"
            );
        }
    }

    Ok(())
}
