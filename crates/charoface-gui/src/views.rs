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

//! Dashboard views (`Overview`, `Face Profiles`, `Liveness & Camera`, `PAM Services`,
//! and `Daemon & Models`) styled after the Charo Face Unlock Stitch Design System,
//! featuring the circular 60-tick Enrollment Studio aperture.

use eframe::egui::{
    self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Sense, Stroke, Ui, Vec2,
};
use faceunlock_core::{AuthPolicy, LowLightAssistMode};
use faceunlock_vision::EnrollmentMode;

use crate::app::{AppCommand, CharoGuiApp, NavPage};
use crate::camera_preview::{CameraMode, EnrollmentHud};
use crate::theme::{
    Palette, PillTone, RadialRingState, card_frame, draw_animated_checkmark,
    draw_radial_enrollment_ring, draw_saving_ring, font_regular, font_semibold, primary_button,
    radio_mode_card, secondary_button, small_primary_button, soft_divider, split_row,
    split_row_centered, status_pill, subtile_frame, toggle_switch,
};

/// Renders the currently selected sidebar page.
pub fn render_active_page(app: &mut CharoGuiApp, ui: &mut Ui) {
    match app.active_page {
        NavPage::Overview => render_overview(app, ui),
        NavPage::FaceProfiles => render_face_profiles(app, ui),
        NavPage::LivenessCamera => render_liveness_camera(app, ui),
        NavPage::PamServices => render_pam_services(app, ui),
        NavPage::DaemonModels => render_daemon_models(app, ui),
    }
}

fn render_overview(app: &mut CharoGuiApp, ui: &mut Ui) {
    ui.label(
        RichText::new("Overview")
            .font(font_semibold(22.0))
            .color(Palette::TEXT_PRIMARY),
    );
    ui.add_space(10.0);

    if render_banner_if_any(app, ui) {
        ui.add_space(12.0);
    }

    let daemon_online = app.snapshot.daemon_online;
    let profile_exists = app.snapshot.profile.profile_exists;
    let any_service_enabled = app
        .snapshot
        .pam_services
        .iter()
        .any(|s| s.available && s.enabled);
    let busy = app.busy_action;

    let (dot_color, hero_title, cta_label) = if !daemon_online {
        (
            Palette::ERROR_TEXT,
            "Background Service Offline",
            if busy {
                "Restarting..."
            } else {
                "Restart Service"
            },
        )
    } else if !profile_exists {
        (
            Palette::GOLD_HIGHLIGHT,
            "Face Unlock Not Set Up",
            "Set Up Face",
        )
    } else if !any_service_enabled {
        (
            Palette::GOLD_HIGHLIGHT,
            "Face Unlock Paused",
            "Enable Services",
        )
    } else {
        (
            Palette::EMERALD_DOT,
            "Face Unlock is Ready",
            if busy {
                "Scanning..."
            } else {
                "Test Face Unlock"
            },
        )
    };

    let mut hero_clicked = false;
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row_centered(
            ui,
            38.0,
            |ui| {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let (dot_rect, _) = ui.allocate_exact_size(Vec2::splat(10.0), Sense::hover());
                    ui.painter()
                        .circle_filled(dot_rect.center(), 4.5, dot_color);
                    ui.label(
                        RichText::new(hero_title)
                            .font(font_semibold(16.0))
                            .color(Palette::TEXT_PRIMARY),
                    );
                });
            },
            |ui| {
                if ui
                    .add_enabled_ui(!busy, |ui| primary_button(ui, cta_label))
                    .inner
                    .clicked()
                {
                    hero_clicked = true;
                }
            },
        );
    });

    if hero_clicked {
        if !daemon_online {
            app.queue_command(AppCommand::RestartDaemon);
        } else if !profile_exists {
            app.queue_command(AppCommand::StartEnrollment(EnrollmentMode::AutoDetect));
        } else if !any_service_enabled {
            app.navigate_to(NavPage::PamServices);
        } else {
            app.queue_command(AppCommand::TestLiveAuth);
        }
    }

    ui.add_space(14.0);

    let mut navigate_to: Option<NavPage> = None;
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let rows = [
            ("Face Profile", "Manage", NavPage::FaceProfiles),
            ("Security Mode", "Change", NavPage::LivenessCamera),
            ("Unlock Services", "Configure", NavPage::PamServices),
            ("Background Service", "Details", NavPage::DaemonModels),
        ];

        for (idx, (title, action, target_page)) in rows.into_iter().enumerate() {
            split_row_centered(
                ui,
                36.0,
                |ui| {
                    ui.label(
                        RichText::new(title)
                            .font(font_semibold(13.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                },
                |ui| {
                    if secondary_button(ui, action).clicked() {
                        navigate_to = Some(target_page);
                    }
                },
            );
            if idx + 1 < 4 {
                ui.add_space(4.0);
                soft_divider(ui);
                ui.add_space(4.0);
            }
        }
    });

    if let Some(page) = navigate_to {
        app.navigate_to(page);
    }
}

fn render_banner_if_any(app: &mut CharoGuiApp, ui: &mut Ui) -> bool {
    let Some(banner) = app.status_banner.clone() else {
        return false;
    };
    if banner.page != app.active_page {
        return false;
    }

    // Smooth fade-in (180ms) and fade-out (last 350ms before auto-dismiss)
    let age = banner.created_at.elapsed().as_secs_f32();
    let in_t = (age / 0.18).clamp(0.0, 1.0);
    let fade_in = 1.0 - (1.0 - in_t).powi(3);
    let (fade_out, timer_frac) = if let Some(deadline) = banner.dismiss_at {
        let now = std::time::Instant::now();
        let total = deadline
            .saturating_duration_since(banner.created_at)
            .as_secs_f32()
            .max(0.01);
        let rem = deadline.saturating_duration_since(now).as_secs_f32();
        let out = (rem / 0.35).clamp(0.0, 1.0);
        (out, Some((rem / total).clamp(0.0, 1.0)))
    } else {
        (1.0, None)
    };
    let opacity = (fade_in * fade_out).clamp(0.0, 1.0);
    if age < 0.20 {
        ui.ctx().request_repaint();
    }

    let (bg, fg) = match banner.tone {
        PillTone::Emerald => (Palette::EMERALD_TINT, Palette::EMERALD_TEXT),
        PillTone::Gold => (Palette::GOLD_TINT, Palette::GOLD_TEXT),
        PillTone::Error => (Palette::ERROR_TINT, Palette::ERROR_TEXT),
        PillTone::Neutral => (Palette::SURFACE_CONTAINER, Palette::TEXT_PRIMARY),
    };

    ui.scope(|ui| {
        ui.multiply_opacity(opacity);
        let resp = Frame::new()
            .fill(bg)
            .corner_radius(CornerRadius::same(10))
            .inner_margin(Margin::symmetric(14, 8))
            .show(ui, |ui| {
                split_row_centered(
                    ui,
                    24.0,
                    |ui| {
                        ui.label(
                            RichText::new(&banner.message)
                                .font(font_semibold(12.5))
                                .color(fg),
                        );
                    },
                    |ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Dismiss").font(font_regular(11.5)).color(fg),
                                )
                                .frame(false),
                            )
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                        {
                            app.status_banner = None;
                        }
                    },
                );
            })
            .response;

        // Whisper-thin auto-dismiss countdown progress strip along the bottom edge
        if let Some(frac) = timer_frac
            && frac > 0.005
        {
            let r = resp.rect;
            let pad = 10.0;
            let full_w = (r.width() - pad * 2.0).max(0.0);
            let bar = Rect::from_min_size(
                Pos2::new(r.left() + pad, r.bottom() - 2.2),
                Vec2::new(full_w * frac, 2.2),
            );
            let bar_col =
                Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), (opacity * 95.0) as u8);
            ui.painter()
                .rect_filled(bar, CornerRadius::same(2), bar_col);
        }
    });
    true
}

fn render_camera_card(app: &mut CharoGuiApp, ui: &mut Ui, viewport_height: f32) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let preview_running = app.camera.mode() == CameraMode::Preview;
        let mut toggle_preview = false;

        split_row_centered(
            ui,
            36.0,
            |ui| {
                ui.label(
                    RichText::new("Camera Preview")
                        .font(font_semibold(15.5))
                        .color(Palette::TEXT_PRIMARY),
                );
            },
            |ui| {
                let preview_label = if preview_running {
                    "Hide Preview"
                } else {
                    "Show Preview"
                };
                if ui
                    .add_enabled_ui(!app.busy_action, |ui| secondary_button(ui, preview_label))
                    .inner
                    .clicked()
                {
                    toggle_preview = true;
                }
            },
        );
        if toggle_preview {
            app.queue_command(AppCommand::ToggleCameraPreview);
        }

        // Smoothly expand/collapse the live camera preview box instead of snapping
        let open_t = ui.ctx().animate_bool_with_time(
            ui.make_persistent_id("charo_camera_preview_open"),
            preview_running,
            0.22,
        );
        if open_t > 0.01 {
            ui.add_space(12.0 * open_t);
            ui.scope(|ui| {
                ui.multiply_opacity(open_t);
                render_viewfinder(app, ui, (viewport_height * open_t).max(1.0));
            });
        }

        if let Some(err) = app.camera.last_error() {
            ui.add_space(6.0);
            ui.label(
                RichText::new(err)
                    .font(font_regular(12.0))
                    .color(Palette::ERROR_TEXT),
            );
        }
    });
}

fn render_viewfinder(app: &CharoGuiApp, ui: &mut Ui, viewport_height: f32) {
    let avail_w = ui.available_width();
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, viewport_height), Sense::hover());
    let painter = ui.painter_at(rect);

    if let Some(ref tex) = app.preview_texture
        && app.camera.is_running()
    {
        let tex_size = tex.resolution_vec2();
        let scale = (rect.width() / tex_size.x).min(rect.height() / tex_size.y);
        let draw_size = tex_size * scale;
        let img_rect = Rect::from_center_size(rect.center(), draw_size);

        egui::Image::from_texture(tex)
            .corner_radius(CornerRadius::same(14))
            .paint_at(ui, img_rect);

        if let Some(ref sample) = app.latest_preview {
            let sx = img_rect.width() / sample.width as f32;
            let sy = img_rect.height() / sample.height as f32;
            if let Some(bbox) = sample.bbox {
                let face_rect = Rect::from_min_size(
                    Pos2::new(img_rect.left() + bbox.x * sx, img_rect.top() + bbox.y * sy),
                    Vec2::new(bbox.width * sx, bbox.height * sy),
                );
                draw_corner_brackets(&painter, face_rect, 16.0, Palette::GOLD_HIGHLIGHT);
            }
            for eye in [sample.left_eye_center, sample.right_eye_center]
                .into_iter()
                .flatten()
            {
                let pos = Pos2::new(img_rect.left() + eye.x * sx, img_rect.top() + eye.y * sy);
                painter.circle_stroke(pos, 7.5, Stroke::new(1.4, Palette::GOLD_HIGHLIGHT));
                painter.circle_filled(pos, 2.0, Palette::EMERALD_TINT);
            }
        }
    } else {
        painter.rect_filled(rect, CornerRadius::same(14), Palette::SURFACE_CONTAINER);
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Starting camera...",
            font_regular(12.5),
            Palette::TEXT_SECONDARY,
        );
    }
}

/// Morphing rounded-square-to-circle camera aperture with facial tracking dots and smooth
/// clockwise circular progress ring for face enrollment.
fn render_circular_enrollment_card(app: &mut CharoGuiApp, ui: &mut Ui, hud: &EnrollmentHud) {
    let mut cancel_now = false;

    let req = hud.frames_per_pose.max(1);
    let captured_total: usize = hud.pose_counts.iter().map(|&c| c.min(req)).sum();
    let total_needed = (hud.pose_counts.len() * req).max(1);
    let target_progress = if hud.blink_stage || hud.awaiting_glasses_removal {
        0.0
    } else {
        captured_total as f32 / total_needed as f32
    };
    app.enroll_anim.step(hud.face_locked, target_progress);

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row_centered(
            ui,
            34.0,
            |ui| {
                ui.label(
                    RichText::new(&hud.stage_label)
                        .font(font_semibold(16.0))
                        .color(Palette::PRIMARY_DARK),
                );
            },
            |ui| {
                if secondary_button(ui, "Cancel").clicked() {
                    cancel_now = true;
                }
            },
        );

        ui.add_space(6.0);

        let avail_w = ui.available_width();
        let studio_h = 264.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, studio_h), Sense::hover());
        let center = rect.center();
        let aperture_radius: f32 = 104.0;
        let aperture_h = aperture_radius * 2.0;
        let rect_w = (aperture_h * 4.0 / 3.0).min((avail_w - 24.0).max(aperture_h));

        // Smoothly morph from a 4:3 rounded rectangle (corner_r = 18) into a circle (corner_r = 104)
        let morph = app.enroll_anim.morph_t;
        let aperture_w = aperture_h + (rect_w - aperture_h) * (1.0 - morph);
        let aperture_rect = Rect::from_center_size(center, Vec2::new(aperture_w, aperture_h));
        let corner_r = (18.0 + (aperture_radius - 18.0) * morph).round() as u8;

        {
            let painter = ui.painter_at(rect);
            painter.rect_filled(
                aperture_rect,
                CornerRadius::same(corner_r),
                Palette::SURFACE_CONTAINER,
            );
        }

        if let Some(ref tex) = app.preview_texture
            && app.camera.is_running()
        {
            let tex_size = tex.resolution_vec2();
            let tex_aspect = (tex_size.x / tex_size.y.max(1.0)).max(0.01);
            let rect_aspect = aperture_w / aperture_h;
            let uv_w = (rect_aspect / tex_aspect).clamp(0.1, 1.0);
            let u_pad = (1.0 - uv_w) * 0.5;
            let uv = Rect::from_min_max(Pos2::new(u_pad, 0.0), Pos2::new(1.0 - u_pad, 1.0));

            egui::Image::from_texture(tex)
                .uv(uv)
                .corner_radius(CornerRadius::same(corner_r))
                .paint_at(ui, aperture_rect);
        } else {
            let painter = ui.painter_at(rect);
            painter.text(
                center,
                egui::Align2::CENTER_CENTER,
                "Starting camera...",
                font_regular(12.0),
                Palette::TEXT_SECONDARY,
            );
        }

        let time_secs = ui.input(|i| i.time);
        {
            let painter = ui.painter_at(rect);
            draw_radial_enrollment_ring(
                &painter,
                aperture_rect,
                aperture_radius,
                corner_r,
                &RadialRingState {
                    morph_t: morph,
                    display_progress: app.enroll_anim.display_progress,
                    active_pose: hud.active_pose,
                    blink_stage: hud.blink_stage,
                    awaiting_glasses_removal: hud.awaiting_glasses_removal,
                    glasses_clear_frames: hud.glasses_clear_frames,
                    glasses_clear_required: hud.glasses_clear_required,
                    time_secs,
                },
            );
        }

        ui.add_space(6.0);
        ui.vertical_centered(|ui| {
            ui.label(
                RichText::new(&hud.guidance)
                    .font(font_semibold(13.5))
                    .color(Palette::TEXT_PRIMARY),
            );
        });
        ui.add_space(4.0);

        ui.ctx().request_repaint();
    });

    if cancel_now {
        app.queue_command(AppCommand::CancelEnrollment);
    }
}

/// Seamless in-wizard saving state shown while awaiting administrator approval, keeping the
/// circular progress ring inside the card until it morphs into the "Face added" checkmark.
fn render_enrollment_saving_card(ui: &mut Ui, started_at: std::time::Instant) {
    let elapsed = started_at.elapsed().as_secs_f32();

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.add_space(26.0);

        ui.vertical_centered(|ui| {
            let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(76.0), Sense::hover());
            let painter = ui.painter_at(icon_rect.expand(80.0));
            draw_saving_ring(&painter, icon_rect.center(), 96.0, 33.0, elapsed);

            ui.add_space(16.0);
            ui.label(
                RichText::new("Saving your face data...")
                    .font(font_semibold(17.5))
                    .color(Palette::TEXT_PRIMARY),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new("Finishing up...")
                    .font(font_regular(13.0))
                    .color(Palette::TEXT_SECONDARY),
            );
        });

        ui.add_space(98.0);
    });

    ui.ctx().request_repaint();
}

/// Animated post-enrollment confirmation card ("Face added" + circular checkmark + Done button).
fn render_enrollment_done_card(app: &mut CharoGuiApp, ui: &mut Ui, started_at: std::time::Instant) {
    let elapsed = started_at.elapsed().as_secs_f32();
    let mut done_clicked = false;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.add_space(26.0);

        ui.vertical_centered(|ui| {
            let (icon_rect, _) = ui.allocate_exact_size(Vec2::splat(76.0), Sense::hover());
            draw_animated_checkmark(&ui.painter_at(icon_rect), icon_rect.center(), 33.0, elapsed);

            ui.add_space(16.0);
            ui.label(
                RichText::new("Face added")
                    .font(font_semibold(18.5))
                    .color(Palette::TEXT_PRIMARY),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new("Face unlock is now available.")
                    .font(font_regular(13.0))
                    .color(Palette::TEXT_SECONDARY),
            );

            ui.add_space(28.0);
            ui.label(
                RichText::new("Face data is stored locally on this device.")
                    .font(font_regular(11.5))
                    .color(Palette::TEXT_MUTED),
            );
            ui.add_space(12.0);

            let done_btn = egui::Button::new(
                RichText::new("Done")
                    .font(font_semibold(13.5))
                    .color(Palette::ON_PRIMARY),
            )
            .fill(Palette::PRIMARY_DARK)
            .stroke(Stroke::NONE)
            .corner_radius(CornerRadius::same(19))
            .min_size(Vec2::new(200.0, 38.0));
            if ui.add(done_btn).clicked() {
                done_clicked = true;
            }
        });

        ui.add_space(22.0);
    });

    if elapsed < 0.70 {
        ui.ctx().request_repaint();
    }
    if done_clicked {
        app.queue_command(AppCommand::DismissEnrollmentDone);
    }
}

fn render_appearances_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    let mut start_enroll = false;
    let mut trigger_delete_profile = false;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let profile_exists = app.snapshot.profile.profile_exists;
        let enrolling = matches!(app.camera.mode(), CameraMode::Enroll(_));

        split_row_centered(
            ui,
            38.0,
            |ui| {
                if profile_exists {
                    ui.label(
                        RichText::new("Face Data")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                } else {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 2.0;
                        ui.label(
                            RichText::new("Face Data")
                                .font(font_semibold(15.5))
                                .color(Palette::TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new("Not set up yet")
                                .font(font_regular(12.0))
                                .color(Palette::TEXT_SECONDARY),
                        );
                    });
                }
            },
            |ui| {
                let btn_label = if profile_exists {
                    "Re-enroll Face"
                } else {
                    "Set Up Face"
                };
                if ui
                    .add_enabled_ui(!app.busy_action && !enrolling, |ui| {
                        primary_button(ui, btn_label)
                    })
                    .inner
                    .clicked()
                {
                    start_enroll = true;
                }
            },
        );

        if profile_exists {
            ui.add_space(10.0);
            soft_divider(ui);
            ui.add_space(8.0);
            split_row_centered(
                ui,
                34.0,
                |ui| {
                    ui.label(
                        RichText::new("Delete saved face data")
                            .font(font_regular(12.0))
                            .color(Palette::TEXT_MUTED),
                    );
                },
                |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.add_enabled_ui(!app.busy_action && !enrolling, |ui| {
                        if app.confirm_delete_profile {
                            let del_btn = egui::Button::new(
                                RichText::new("Confirm Delete")
                                    .font(font_semibold(12.0))
                                    .color(Palette::ERROR_TEXT),
                            )
                            .fill(Palette::ERROR_TINT)
                            .stroke(Stroke::new(1.0, Palette::ERROR_TEXT))
                            .corner_radius(CornerRadius::same(9))
                            .min_size(Vec2::new(0.0, 30.0));
                            if ui.add(del_btn).clicked() {
                                trigger_delete_profile = true;
                            }
                            if secondary_button(ui, "Cancel").clicked() {
                                app.confirm_delete_profile = false;
                            }
                        } else if secondary_button(ui, "Delete").clicked() {
                            app.confirm_delete_profile = true;
                        }
                    });
                },
            );
        }
    });

    if start_enroll {
        app.queue_command(AppCommand::StartEnrollment(EnrollmentMode::AutoDetect));
    }
    if trigger_delete_profile {
        app.queue_command(AppCommand::RemoveProfile {
            glasses_only: false,
        });
    }
}

fn render_liveness_mode_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    let mut apply_now = false;
    let mut discard_now = false;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row_centered(
            ui,
            38.0,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("Unlock Security")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(
                            "Choose how strictly face unlock verifies that you are really there.",
                        )
                        .font(font_regular(11.5))
                        .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                if app.pam_dirty {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    ui.add_enabled_ui(!app.busy_action, |ui| {
                        if secondary_button(ui, "Discard").clicked() {
                            discard_now = true;
                        }
                        if small_primary_button(ui, "Save Changes").clicked() {
                            apply_now = true;
                        }
                    });
                }
            },
        );
        ui.add_space(10.0);

        if radio_mode_card(
            ui,
            app.selected_policy == AuthPolicy::PassiveAndBlink,
            "Anti-Spoof + Blink (Recommended)",
            "Requires a natural blink and checks for photos or screens. Strongest protection.",
        )
        .clicked()
            && app.selected_policy != AuthPolicy::PassiveAndBlink
        {
            app.selected_policy = AuthPolicy::PassiveAndBlink;
            app.pam_dirty = true;
        }
        ui.add_space(8.0);

        if radio_mode_card(
            ui,
            app.selected_policy == AuthPolicy::Blink,
            "Blink to Unlock",
            "Requires a natural blink to unlock. Blocks photos and handles strong glasses glare well.",
        )
        .clicked()
            && app.selected_policy != AuthPolicy::Blink
        {
            app.selected_policy = AuthPolicy::Blink;
            app.pam_dirty = true;
        }
        ui.add_space(8.0);

        if radio_mode_card(
            ui,
            app.selected_policy == AuthPolicy::Passive,
            "Fast Hands-Free (No Blink)",
            "Unlocks automatically as soon as you look at your screen. Fastest experience, lower spoof protection.",
        )
        .clicked()
            && app.selected_policy != AuthPolicy::Passive
        {
            app.selected_policy = AuthPolicy::Passive;
            app.pam_dirty = true;
        }
    });

    if apply_now {
        app.queue_command(AppCommand::ApplyPamConfig);
    }
    if discard_now {
        app.queue_command(AppCommand::DiscardPamEdits);
    }
}

fn render_pam_services_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    let mut apply_now = false;
    let mut remove_all = false;
    let any_enabled = app
        .snapshot
        .pam_services
        .iter()
        .any(|s| s.available && s.enabled);

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row_centered(
            ui,
            38.0,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("Where to Use Face Unlock")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new("Turn face unlock on or off for each sign-in prompt")
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                if app.pam_dirty
                    && ui
                        .add_enabled_ui(!app.busy_action, |ui| {
                            small_primary_button(ui, "Save Changes")
                        })
                        .inner
                        .clicked()
                {
                    apply_now = true;
                }
            },
        );
        ui.add_space(10.0);

        let count = app.snapshot.pam_services.len();
        for idx in 0..count {
            let display = app.snapshot.pam_services[idx].display_name.clone();
            let subtitle = app.snapshot.pam_services[idx].subtitle.clone();
            let available = app.snapshot.pam_services[idx].available;

            split_row_centered(
                ui,
                38.0,
                |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(RichText::new(display).font(font_semibold(13.0)).color(
                            if available {
                                Palette::TEXT_PRIMARY
                            } else {
                                Palette::TEXT_MUTED
                            },
                        ));
                        ui.label(
                            RichText::new(if available {
                                subtitle
                            } else {
                                "Not installed on this system".to_string()
                            })
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                        );
                    });
                },
                |ui| {
                    ui.add_enabled_ui(available && !app.busy_action, |ui| {
                        if let Some(flag) = app.pam_toggles.get_mut(idx)
                            && toggle_switch(ui, flag).changed()
                        {
                            app.pam_dirty = true;
                        }
                    });
                },
            );

            if idx + 1 < count {
                ui.add_space(6.0);
                soft_divider(ui);
                ui.add_space(6.0);
            }
        }

        if any_enabled {
            ui.add_space(10.0);
            soft_divider(ui);
            ui.add_space(8.0);
            split_row_centered(
                ui,
                34.0,
                |ui| {
                    ui.label(
                        RichText::new("Turn off face unlock for all sign-in prompts")
                            .font(font_regular(12.0))
                            .color(Palette::TEXT_MUTED),
                    );
                },
                |ui| {
                    if ui
                        .add_enabled_ui(!app.busy_action, |ui| {
                            secondary_button(ui, "Disable Everywhere")
                        })
                        .inner
                        .clicked()
                    {
                        remove_all = true;
                    }
                },
            );
        }
    });

    if apply_now {
        app.queue_command(AppCommand::ApplyPamConfig);
    }
    if remove_all {
        app.queue_command(AppCommand::RemoveAllPam);
    }
}

fn render_daemon_models_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    let mut trigger_restart = false;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row_centered(
            ui,
            36.0,
            |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("Background Service")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    if !app.snapshot.daemon_online {
                        status_pill(ui, "Offline", PillTone::Error, true);
                    }
                });
            },
            |ui| {
                if ui
                    .add_enabled_ui(!app.busy_action, |ui| {
                        small_primary_button(ui, "Restart Service")
                    })
                    .inner
                    .clicked()
                {
                    trigger_restart = true;
                }
            },
        );
        ui.add_space(10.0);

        subtile_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            let status_text = match &app.snapshot.daemon_version {
                Some(v) if app.snapshot.daemon_online => format!("Running (v{v})"),
                _ => "Stopped".to_string(),
            };
            kv_row(ui, "Service Status", &status_text);
            let pam_text = if app.snapshot.pam_so_size_kb.is_some() {
                "Installed"
            } else {
                "Not installed"
            };
            kv_row(ui, "System Sign-in Module", pam_text);
            kv_row(
                ui,
                "Models Folder",
                &app.snapshot.models_dir.display().to_string(),
            );
        });
    });

    if trigger_restart {
        app.queue_command(AppCommand::RestartDaemon);
    }
}

// ---------------------------------------------------------------------------
// Dedicated Sidebar Pages
// ---------------------------------------------------------------------------

fn render_face_profiles(app: &mut CharoGuiApp, ui: &mut Ui) {
    render_page_title(
        ui,
        "Face Profile",
        "Set up your face to unlock your computer quickly and securely.",
    );
    ui.add_space(10.0);
    if render_banner_if_any(app, ui) {
        ui.add_space(12.0);
    }

    if let Some(hud) = app.latest_enroll_hud.clone()
        && matches!(app.camera.mode(), CameraMode::Enroll(_))
    {
        render_circular_enrollment_card(app, ui, &hud);
    } else if let Some(saving_at) = app.enrollment_saving_at {
        render_enrollment_saving_card(ui, saving_at);
    } else if let Some(done_at) = app.enrollment_done_at {
        render_enrollment_done_card(app, ui, done_at);
    } else {
        render_appearances_card(app, ui);
    }
}

fn render_liveness_camera(app: &mut CharoGuiApp, ui: &mut Ui) {
    let daemon_online = app.snapshot.daemon_online;
    let busy = app.busy_action;
    let mut trigger_auth = false;

    split_row_centered(
        ui,
        50.0,
        |ui| {
            ui.vertical(|ui| {
                render_page_title(
                    ui,
                    "Camera",
                    "Choose your webcam, check your framing, and test face unlock.",
                );
            });
        },
        |ui| {
            let label = if busy {
                "Scanning..."
            } else {
                "Test Face Unlock"
            };
            if ui
                .add_enabled_ui(!busy && daemon_online, |ui| primary_button(ui, label))
                .inner
                .clicked()
            {
                trigger_auth = true;
            }
        },
    );
    if trigger_auth {
        app.queue_command(AppCommand::TestLiveAuth);
    }

    ui.add_space(10.0);
    if render_banner_if_any(app, ui) {
        ui.add_space(12.0);
    }

    // Vertically centered camera device selector card
    let mut new_device = None;
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row_centered(
            ui,
            28.0,
            |ui| {
                ui.label(
                    RichText::new("Camera Device")
                        .font(font_semibold(14.5))
                        .color(Palette::TEXT_PRIMARY),
                );
            },
            |ui| {
                let current_label = app.camera.device_display();
                egui::ComboBox::from_id_salt("v4l_device_selector")
                    .selected_text(RichText::new(current_label).font(font_regular(12.5)))
                    .show_ui(ui, |ui| {
                        for dev in &app.available_cameras {
                            let label = dev.display().to_string();
                            let selected = app.camera.device() == dev;
                            if ui.selectable_label(selected, label).clicked() && !selected {
                                new_device = Some(dev.clone());
                            }
                        }
                    });
            },
        );
    });
    if let Some(dev) = new_device {
        app.queue_command(AppCommand::SelectCameraDevice(dev));
    }

    ui.add_space(14.0);
    render_low_light_assist_card(app, ui);

    ui.add_space(16.0);
    render_camera_card(app, ui, 340.0);
    ui.add_space(16.0);
    render_liveness_mode_card(app, ui);
}

fn render_low_light_assist_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    let mut selected_mode: Option<LowLightAssistMode> = None;
    let current = app.low_light_mode;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row_centered(
            ui,
            34.0,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 1.5;
                    ui.label(
                        RichText::new("Low-Light Screen Fill")
                            .font(font_semibold(14.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    let desc = match current {
                        LowLightAssistMode::Off => {
                            "Disabled — never brightens the screen in dark rooms"
                        }
                        LowLightAssistMode::Auto => {
                            "Gently brightens the screen with warm cream light in dim rooms"
                        }
                        LowLightAssistMode::BrightnessOnly => {
                            "Smoothly raises display brightness only when lighting is dim"
                        }
                    };
                    ui.label(
                        RichText::new(desc)
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                // Right-to-left layout renders rightmost item first
                let options = [
                    (LowLightAssistMode::BrightnessOnly, "Brightness Only"),
                    (LowLightAssistMode::Auto, "Auto"),
                    (LowLightAssistMode::Off, "Off"),
                ];
                for (mode, label) in options {
                    let is_active = current == mode;
                    let clicked = if is_active {
                        small_primary_button(ui, label).clicked()
                    } else {
                        let btn = egui::Button::new(
                            RichText::new(label)
                                .font(font_semibold(12.0))
                                .color(Palette::TEXT_PRIMARY),
                        )
                        .fill(Palette::SURFACE_LOW)
                        .stroke(Stroke::new(1.0, Palette::OUTLINE_VARIANT))
                        .corner_radius(CornerRadius::same(9))
                        .min_size(Vec2::new(0.0, 30.0));
                        ui.add(btn)
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .clicked()
                    };
                    if clicked && !is_active {
                        selected_mode = Some(mode);
                    }
                }
            },
        );
    });

    if let Some(mode) = selected_mode {
        app.queue_command(AppCommand::SetLowLightMode(mode));
    }
}

fn render_pam_services(app: &mut CharoGuiApp, ui: &mut Ui) {
    render_page_title(
        ui,
        "Unlock Services",
        "Choose where face unlock is enabled on your system.",
    );
    ui.add_space(10.0);
    if render_banner_if_any(app, ui) {
        ui.add_space(12.0);
    }

    render_pam_services_card(app, ui);
}

fn render_daemon_models(app: &mut CharoGuiApp, ui: &mut Ui) {
    render_page_title(
        ui,
        "System Service",
        "Check the status of the background face unlock service.",
    );
    ui.add_space(10.0);
    if render_banner_if_any(app, ui) {
        ui.add_space(12.0);
    }

    render_daemon_models_card(app, ui);
}

// ---------------------------------------------------------------------------
// Drawing & Layout Helpers
// ---------------------------------------------------------------------------

fn render_page_title(ui: &mut Ui, title: &str, subtitle: &str) {
    ui.label(
        RichText::new(title)
            .font(font_semibold(24.0))
            .color(Palette::PRIMARY_DARK),
    );
    ui.label(
        RichText::new(subtitle)
            .font(font_regular(13.0))
            .color(Palette::TEXT_SECONDARY),
    );
}

fn kv_row(ui: &mut Ui, key: &str, value: &str) {
    split_row(
        ui,
        |ui| {
            ui.label(
                RichText::new(key)
                    .font(font_regular(12.0))
                    .color(Palette::TEXT_SECONDARY),
            );
        },
        |ui| {
            ui.label(
                RichText::new(value)
                    .font(font_regular(12.0))
                    .color(Palette::TEXT_PRIMARY),
            );
        },
    );
}

fn draw_corner_brackets(painter: &egui::Painter, rect: Rect, len: f32, color: Color32) {
    let s = Stroke::new(1.8, color);
    painter.line_segment(
        [rect.left_top(), Pos2::new(rect.left() + len, rect.top())],
        s,
    );
    painter.line_segment(
        [rect.left_top(), Pos2::new(rect.left(), rect.top() + len)],
        s,
    );
    painter.line_segment(
        [rect.right_top(), Pos2::new(rect.right() - len, rect.top())],
        s,
    );
    painter.line_segment(
        [rect.right_top(), Pos2::new(rect.right(), rect.top() + len)],
        s,
    );
    painter.line_segment(
        [
            rect.left_bottom(),
            Pos2::new(rect.left() + len, rect.bottom()),
        ],
        s,
    );
    painter.line_segment(
        [
            rect.left_bottom(),
            Pos2::new(rect.left(), rect.bottom() - len),
        ],
        s,
    );
    painter.line_segment(
        [
            rect.right_bottom(),
            Pos2::new(rect.right() - len, rect.bottom()),
        ],
        s,
    );
    painter.line_segment(
        [
            rect.right_bottom(),
            Pos2::new(rect.right(), rect.bottom() - len),
        ],
        s,
    );
}
