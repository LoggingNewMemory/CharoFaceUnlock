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

//! Primary foreground subject selection and inter-frame centroid/IoU face tracking.
//!
//! Ensures background bystanders (e.g. a friend sitting or walking behind the user at a laptop)
//! neither hijack enrollment nor trigger false spoof rejections during authentication:
//! - Ranks candidates by **65% bounding-box area + 35% center proximity** instead of raw YuNet
//!   detection confidence.
//! - Enforces a minimum width ratio so a tiny background face is never promoted if the primary
//!   user briefly steps out of frame.
//! - Applies an **ambiguity gate** during enrollment when a second face is comparably large
//!   (`area_primary / area_second < ambiguity_area_ratio`).
//! - Preserves **inter-frame track continuity** via centroid distance + IoU + scale consistency
//!   so 4-frame 3D parallax never mixes landmarks from two different people.

use faceunlock_core::{BoundingBox, FaceDetection};

/// Configuration for foreground subject selection and inter-frame tracking.
#[derive(Debug, Clone, Copy)]
pub struct PrimarySubjectConfig {
    /// Minimum face width relative to frame width (`bbox.width / frame_w`).
    /// Faces smaller than this are treated as distant background bystanders.
    pub min_width_ratio: f32,
    /// Weight assigned to relative bounding-box area (default `0.65`).
    pub area_weight: f32,
    /// Weight assigned to proximity to the frame center (default `0.35`).
    pub center_weight: f32,
    /// Minimum `primary_area / second_area` ratio required to consider enrollment unambiguous
    /// when multiple foreground faces are present (default `1.75`).
    pub ambiguity_area_ratio: f32,
    /// Maximum inter-frame centroid jump relative to the previous face diagonal (default `0.55`).
    pub max_track_centroid_shift: f32,
    /// Minimum IoU with the previous bounding box to treat a detection as the same track (default `0.15`).
    pub min_track_iou: f32,
}

impl PrimarySubjectConfig {
    /// Strict foreground settings for enrollment (`min_width_ratio = 0.16`, `ambiguity = 1.75x`).
    pub const fn for_enrollment() -> Self {
        Self {
            min_width_ratio: 0.16,
            area_weight: 0.65,
            center_weight: 0.35,
            ambiguity_area_ratio: 1.75,
            max_track_centroid_shift: 0.55,
            min_track_iou: 0.15,
        }
    }

    /// Balanced foreground settings for live unlock (`min_width_ratio = 0.10` so leaning back
    /// naturally at a laptop still unlocks while distant bystanders are ignored).
    pub const fn for_auth() -> Self {
        Self {
            min_width_ratio: 0.10,
            area_weight: 0.65,
            center_weight: 0.35,
            ambiguity_area_ratio: 1.75,
            max_track_centroid_shift: 0.55,
            min_track_iou: 0.15,
        }
    }
}

impl Default for PrimarySubjectConfig {
    fn default() -> Self {
        Self::for_enrollment()
    }
}

/// Result of selecting the primary subject during interactive enrollment.
#[derive(Debug, Clone, Copy)]
pub enum EnrollmentSubjectSelection {
    /// No faces detected at all.
    None,
    /// All detected faces are below `min_width_ratio` (e.g. distant bystander only).
    TooSmall { largest_height_ratio: f32 },
    /// Two or more comparably large foreground faces (`primary_area / second_area < ratio`).
    Ambiguous { count: usize },
    /// Unambiguous foreground subject selected (ignoring smaller background faces).
    Selected {
        detection: FaceDetection,
        switched_track: bool,
        bystanders_present: bool,
    },
}

/// Result of selecting/tracking the primary subject during live authentication.
#[derive(Debug, Clone, Copy)]
pub struct AuthSubjectSelection {
    pub detection: FaceDetection,
    /// `true` if tracking jumped to a different face than the previous frame (callers should
    /// reset temporal parallax/blink buffers so two people's landmarks are never mixed).
    pub switched_track: bool,
    /// `true` when at least one other face is visible anywhere in the frame (e.g. a bystander
    /// behind the user whose shoulder/face may bleed into wide 4.0x anti-spoof crops).
    pub bystanders_present: bool,
}

/// Computes the combined foreground priority score (`65% area + 35% center proximity`) for a face,
/// deliberately ignoring raw YuNet confidence so a well-lit bystander never outranks the user.
#[inline]
pub fn score_primary_candidate(
    det: &FaceDetection,
    frame_w: u32,
    frame_h: u32,
    max_area: f32,
    cfg: &PrimarySubjectConfig,
) -> f32 {
    let fw = frame_w.max(1) as f32;
    let fh = frame_h.max(1) as f32;
    let area_score = (det.bbox.area() / max_area.max(1.0)).clamp(0.0, 1.0);

    let center = det.bbox.center();
    let dx = (center.x - fw * 0.5) / (fw * 0.5);
    let dy = (center.y - fh * 0.5) / (fh * 0.5);
    let norm_dist = (dx.hypot(dy) / std::f32::consts::SQRT_2).clamp(0.0, 1.0);
    let center_score = 1.0 - norm_dist;

    cfg.area_weight * area_score + cfg.center_weight * center_score
}

/// Returns `true` when `curr` is spatially and scale-consistent with `prev` between consecutive
/// frames, preventing background faces from hijacking a live track.
pub fn is_same_tracked_face(
    prev: &BoundingBox,
    curr: &BoundingBox,
    cfg: &PrimarySubjectConfig,
) -> bool {
    let prev_area = prev.area();
    let curr_area = curr.area();
    if prev_area <= 1.0 || curr_area <= 1.0 {
        return false;
    }
    let area_ratio = curr_area / prev_area;
    if !(0.40..=2.50).contains(&area_ratio) {
        return false;
    }

    if prev.iou(curr) >= cfg.min_track_iou {
        return true;
    }

    let diag = prev.width.hypot(prev.height).max(1.0);
    let pc = prev.center();
    let cc = curr.center();
    let shift = (cc.x - pc.x).hypot(cc.y - pc.y) / diag;
    shift <= cfg.max_track_centroid_shift
}

/// Selects the primary enrollment subject using area × center ranking, minimum foreground size
/// filtering, inter-frame track preference, and an ambiguity gate for equally close faces.
pub fn select_enrollment_subject(
    detections: &[FaceDetection],
    frame_w: u32,
    frame_h: u32,
    prev_bbox: Option<BoundingBox>,
    cfg: &PrimarySubjectConfig,
) -> EnrollmentSubjectSelection {
    if detections.is_empty() {
        return EnrollmentSubjectSelection::None;
    }

    let fw = frame_w.max(1) as f32;
    let fh = frame_h.max(1) as f32;
    let bystanders_present = detections.len() > 1;

    let mut foreground: Vec<FaceDetection> = detections
        .iter()
        .copied()
        .filter(|d| d.bbox.width / fw >= cfg.min_width_ratio)
        .collect();

    if foreground.is_empty() {
        let largest_h = detections
            .iter()
            .map(|d| d.bbox.height / fh)
            .fold(0.0f32, f32::max);
        return EnrollmentSubjectSelection::TooSmall {
            largest_height_ratio: largest_h,
        };
    }

    let max_area = foreground
        .iter()
        .map(|d| d.bbox.area())
        .fold(1.0f32, f32::max);

    foreground.sort_by(|a, b| {
        let sa = score_primary_candidate(a, frame_w, frame_h, max_area, cfg);
        let sb = score_primary_candidate(b, frame_w, frame_h, max_area, cfg);
        sb.total_cmp(&sa)
    });

    // Ambiguity gate: if a second foreground face is comparably large (e.g. a friend leaning in
    // beside the user), pause enrollment rather than risking mixing two faces.
    if foreground.len() >= 2 {
        let primary_area = foreground[0].bbox.area().max(1.0);
        let second_largest_area = foreground[1..]
            .iter()
            .map(|d| d.bbox.area())
            .fold(0.0f32, f32::max);
        if second_largest_area > 0.0
            && (primary_area / second_largest_area) < cfg.ambiguity_area_ratio
        {
            return EnrollmentSubjectSelection::Ambiguous {
                count: foreground.len(),
            };
        }
    }

    // Prefer continuing the active track if a foreground candidate matches `prev_bbox`.
    let (chosen, switched_track) = match prev_bbox {
        Some(prev) => {
            if let Some(&tracked) = foreground
                .iter()
                .find(|d| is_same_tracked_face(&prev, &d.bbox, cfg))
            {
                (tracked, false)
            } else {
                (foreground[0], true)
            }
        }
        None => (foreground[0], false),
    };

    EnrollmentSubjectSelection::Selected {
        detection: chosen,
        switched_track,
        bystanders_present,
    }
}

/// Selects and tracks the primary subject for live authentication, keeping the active track
/// locked across frames so a background person cannot scramble 4-frame 3D parallax.
pub fn select_auth_subject(
    detections: &[FaceDetection],
    frame_w: u32,
    frame_h: u32,
    prev_bbox: Option<BoundingBox>,
    cfg: &PrimarySubjectConfig,
) -> Option<AuthSubjectSelection> {
    if detections.is_empty() {
        return None;
    }

    let fw = frame_w.max(1) as f32;
    let bystanders_present = detections.len() > 1;

    let mut foreground: Vec<FaceDetection> = detections
        .iter()
        .copied()
        .filter(|d| d.bbox.width / fw >= cfg.min_width_ratio)
        .collect();

    if foreground.is_empty() {
        return None;
    }

    let max_area = foreground
        .iter()
        .map(|d| d.bbox.area())
        .fold(1.0f32, f32::max);

    foreground.sort_by(|a, b| {
        let sa = score_primary_candidate(a, frame_w, frame_h, max_area, cfg);
        let sb = score_primary_candidate(b, frame_w, frame_h, max_area, cfg);
        sb.total_cmp(&sa)
    });

    let (detection, switched_track) = match prev_bbox {
        Some(prev) => {
            if let Some(&tracked) = foreground
                .iter()
                .find(|d| is_same_tracked_face(&prev, &d.bbox, cfg))
            {
                (tracked, false)
            } else {
                (foreground[0], true)
            }
        }
        None => (foreground[0], false),
    };

    Some(AuthSubjectSelection {
        detection,
        switched_track,
        bystanders_present,
    })
}

#[cfg(test)]
mod tests {
    use faceunlock_core::{FaceLandmarks5, Point2D};

    use super::*;

    fn make_face(x: f32, y: f32, w: f32, h: f32, score: f32) -> FaceDetection {
        let cx = x + w * 0.5;
        let cy = y + h * 0.5;
        FaceDetection {
            bbox: BoundingBox::new(x, y, w, h),
            score,
            landmarks: FaceLandmarks5 {
                left_eye: Point2D::new(cx - w * 0.2, cy - h * 0.1),
                right_eye: Point2D::new(cx + w * 0.2, cy - h * 0.1),
                nose: Point2D::new(cx, cy + h * 0.05),
                left_mouth: Point2D::new(cx - w * 0.15, cy + h * 0.25),
                right_mouth: Point2D::new(cx + w * 0.15, cy + h * 0.25),
            },
        }
    }

    #[test]
    fn ignores_smaller_background_friend_even_with_higher_confidence() {
        let cfg = PrimarySubjectConfig::for_enrollment();
        // Background friend has higher YuNet confidence (0.99) but smaller bbox in upper-right.
        let friend = make_face(460.0, 60.0, 95.0, 110.0, 0.99);
        // Foreground user sitting at laptop (larger, centered, lower confidence 0.85).
        let user = make_face(230.0, 120.0, 180.0, 220.0, 0.85);

        match select_enrollment_subject(&[friend, user], 640, 480, None, &cfg) {
            EnrollmentSubjectSelection::Selected {
                detection,
                bystanders_present,
                ..
            } => {
                assert_eq!(detection.bbox, user.bbox);
                assert!(bystanders_present);
            }
            other => panic!("expected foreground user selected, got {other:?}"),
        }
    }

    #[test]
    fn ambiguity_gate_pauses_when_second_face_is_comparably_large() {
        let cfg = PrimarySubjectConfig::for_enrollment();
        let user = make_face(140.0, 120.0, 170.0, 210.0, 0.95);
        let leaning_friend = make_face(330.0, 130.0, 155.0, 195.0, 0.94);

        match select_enrollment_subject(&[user, leaning_friend], 640, 480, None, &cfg) {
            EnrollmentSubjectSelection::Ambiguous { count } => assert_eq!(count, 2),
            other => panic!("expected Ambiguous gate, got {other:?}"),
        }
    }

    #[test]
    fn distant_bystander_is_not_promoted_when_primary_user_leaves_frame() {
        let cfg = PrimarySubjectConfig::for_enrollment();
        // Only a small distant friend (70px wide on 640px frame = 10.9% < 16%) remains.
        let distant_friend = make_face(290.0, 180.0, 70.0, 85.0, 0.98);

        assert!(matches!(
            select_enrollment_subject(&[distant_friend], 640, 480, None, &cfg),
            EnrollmentSubjectSelection::TooSmall { .. }
        ));
    }

    #[test]
    fn auth_tracker_locks_onto_same_subject_and_flags_jumps() {
        let cfg = PrimarySubjectConfig::for_auth();
        let user_t1 = make_face(230.0, 120.0, 175.0, 210.0, 0.92);
        let friend_bg = make_face(450.0, 90.0, 110.0, 130.0, 0.99);

        let sel1 = select_auth_subject(&[friend_bg, user_t1], 640, 480, None, &cfg).unwrap();
        assert_eq!(sel1.detection.bbox, user_t1.bbox);
        assert!(!sel1.switched_track);
        assert!(sel1.bystanders_present);

        // Next frame: user moves slightly; tracker stays locked on user without switching.
        let user_t2 = make_face(242.0, 126.0, 174.0, 208.0, 0.89);
        let sel2 = select_auth_subject(
            &[friend_bg, user_t2],
            640,
            480,
            Some(sel1.detection.bbox),
            &cfg,
        )
        .unwrap();
        assert_eq!(sel2.detection.bbox, user_t2.bbox);
        assert!(!sel2.switched_track);

        // Next frame: user ducks out and only friend remains -> flags switched_track = true
        // so parallax resets cleanly instead of triggering a false spoof.
        let sel3 =
            select_auth_subject(&[friend_bg], 640, 480, Some(sel2.detection.bbox), &cfg).unwrap();
        assert_eq!(sel3.detection.bbox, friend_bg.bbox);
        assert!(sel3.switched_track);
    }
}
