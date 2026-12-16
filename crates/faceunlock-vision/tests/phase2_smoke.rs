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

use std::path::PathBuf;

use faceunlock_core::{BoundingBox, EMBEDDING_DIM};
use faceunlock_vision::{
    FaceEmbedder, Frame, InferenceConfig, LivenessDetector, MiniFasNetEnsemble,
    MobileFaceNetConfig, MobileFaceNetEmbedder,
};

fn models_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("models")
}

#[test]
fn minifasnet_ensemble_loads_and_scores_frame() {
    let v2 = models_dir().join("minifasnet_v2.onnx");
    let v1se = models_dir().join("minifasnet_v1se.onnx");
    if !v2.exists() || !v1se.exists() {
        eprintln!(
            "Skipping MiniFASNet ensemble test: models missing at {} / {}",
            v2.display(),
            v1se.display()
        );
        return;
    }

    let mut ensemble = MiniFasNetEnsemble::from_files(&v2, &v1se, InferenceConfig::default())
        .expect("MiniFASNet ensemble should load cleanly");
    assert_eq!(ensemble.len(), 2);

    let frame = Frame::from_rgb(640, 480, vec![128u8; 640 * 480 * 3]).unwrap();
    let bbox = BoundingBox::new(220.0, 140.0, 200.0, 200.0);
    let score = ensemble
        .assess(&frame, &bbox)
        .expect("MiniFASNet inference should succeed");

    let sum = score.print_probability() + score.real_probability() + score.replay_probability();
    assert!(
        (sum - 1.0).abs() < 1e-4,
        "liveness probabilities should sum to 1.0, got {sum} ({score:?})"
    );
}

#[test]
fn mobilefacenet_loads_and_extracts_normalized_512d_embedding() {
    let model = models_dir().join("mobilefacenet.onnx");
    if !model.exists() {
        eprintln!(
            "Skipping MobileFaceNet test: model missing at {}",
            model.display()
        );
        return;
    }

    let mut embedder = MobileFaceNetEmbedder::from_file(&model, MobileFaceNetConfig::default())
        .expect("MobileFaceNet model should load cleanly");

    // Create two distinct synthetic 112x112 patterns and verify L2 norm == 1 and repeatability.
    let mut pattern_a = Vec::with_capacity(112 * 112 * 3);
    for y in 0..112u8 {
        for x in 0..112u8 {
            pattern_a.extend_from_slice(&[x.wrapping_mul(2), y.wrapping_mul(2), x ^ y]);
        }
    }
    let aligned = Frame::from_rgb(112, 112, pattern_a).unwrap();

    let emb1 = embedder
        .extract(&aligned)
        .expect("first MobileFaceNet extraction should succeed");
    let emb2 = embedder
        .extract(&aligned)
        .expect("second MobileFaceNet extraction should succeed");

    assert_eq!(emb1.dim(), EMBEDDING_DIM);
    let norm: f32 = emb1.as_slice().iter().map(|v| v * v).sum::<f32>().sqrt();
    assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");
    assert!(
        (emb1.similarity(&emb2).unwrap() - 1.0).abs() < 1e-5,
        "identical inputs should yield identical embeddings"
    );
}
