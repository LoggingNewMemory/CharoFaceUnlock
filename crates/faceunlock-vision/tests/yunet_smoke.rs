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

use faceunlock_core::{ARCFACE_REF_112, BoundingBox, FaceDetection, FaceLandmarks5};
use faceunlock_vision::{
    FaceDetector, Frame, FrameSource, VisionError, YuNetConfig, YuNetDetector,
};

fn yunet_model_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("models/yunet.onnx")
}

#[test]
fn yunet_loads_and_runs_on_blank_frame() {
    let model_path = yunet_model_path();
    if !model_path.exists() {
        eprintln!(
            "Skipping YuNet ONNX test: model not found at {}",
            model_path.display()
        );
        return;
    }

    let mut detector = YuNetDetector::from_file(&model_path, YuNetConfig::default())
        .expect("YuNet model should load cleanly");

    let blank = Frame::from_rgb(640, 480, vec![128u8; 640 * 480 * 3]).unwrap();
    let detections = detector
        .detect(&blank)
        .expect("YuNet inference should succeed on a blank frame");

    assert!(
        detections.is_empty(),
        "blank gray image should not produce false-positive faces, got {detections:?}"
    );
}

struct MockSource {
    frame: Frame,
}

impl FrameSource for MockSource {
    fn capture_frame(&mut self) -> Result<Frame, VisionError> {
        Ok(self.frame.clone())
    }

    fn resolution(&self) -> (u32, u32) {
        (self.frame.width(), self.frame.height())
    }
}

struct MockDetector {
    detections: Vec<FaceDetection>,
}

impl FaceDetector for MockDetector {
    fn detect(&mut self, _frame: &Frame) -> Result<Vec<FaceDetection>, VisionError> {
        Ok(self.detections.clone())
    }
}

fn capture_and_align_largest<S: FrameSource, D: FaceDetector>(
    source: &mut S,
    detector: &mut D,
    min_luminance: f32,
) -> Result<Option<Frame>, VisionError> {
    let frame = source.capture_frame()?;
    if frame.is_low_light(min_luminance) {
        return Ok(None);
    }
    let Some(face) = detector.detect_largest(&frame)? else {
        return Ok(None);
    };
    Ok(Some(frame.align_face_112(&face)?))
}

#[test]
fn contracts_compose_for_capture_detect_and_align() {
    let bright_frame = Frame::from_rgb(320, 240, vec![180u8; 320 * 240 * 3]).unwrap();
    let mut source = MockSource {
        frame: bright_frame,
    };

    let small_face = FaceDetection {
        bbox: BoundingBox::new(10.0, 10.0, 40.0, 40.0),
        landmarks: FaceLandmarks5::from_array(ARCFACE_REF_112),
        score: 0.99,
    };
    let large_face = FaceDetection {
        bbox: BoundingBox::new(80.0, 40.0, 140.0, 140.0),
        landmarks: FaceLandmarks5::from_array(ARCFACE_REF_112),
        score: 0.85,
    };
    let mut detector = MockDetector {
        detections: vec![small_face, large_face],
    };

    let largest = detector.detect_largest(&source.frame).unwrap().unwrap();
    assert_eq!(largest.bbox, large_face.bbox);

    let aligned = capture_and_align_largest(&mut source, &mut detector, 40.0)
        .unwrap()
        .expect("bright frame with face should return aligned crop");
    assert_eq!((aligned.width(), aligned.height()), (112, 112));

    // Low-light frame should short-circuit before alignment.
    let mut dark_source = MockSource {
        frame: Frame::from_rgb(320, 240, vec![10u8; 320 * 240 * 3]).unwrap(),
    };
    assert!(
        capture_and_align_largest(&mut dark_source, &mut detector, 40.0)
            .unwrap()
            .is_none()
    );
}
