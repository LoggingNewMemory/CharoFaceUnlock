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
use faceunlock_core::{Appearance, AuthPolicy, PoseTarget};
use faceunlock_vision::EnrollmentMode;

use crate::app::{AppCommand, CharoGuiApp, NavPage};
use crate::camera_preview::{CameraMode, EnrollmentHud};
use crate::theme::{
    Palette, PillTone, RadialRingState, card_frame, draw_radial_enrollment_ring, font_regular,
    font_semibold, mono_chip, primary_button, radio_mode_card, secondary_button,
    small_primary_button, soft_divider, split_row, status_pill, subtile_frame, toggle_switch,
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
    render_banner_if_any(app, ui);
    if app.status_banner.is_some() {
        ui.add_space(10.0);
    }

    render_liveness_mode_card(app, ui);
}

fn render_banner_if_any(app: &mut CharoGuiApp, ui: &mut Ui) {
    let Some((tone, message)) = app.status_banner.clone() else {
        return;
    };
    let (bg, fg) = match tone {
        PillTone::Emerald => (Palette::EMERALD_TINT, Palette::EMERALD_TEXT),
        PillTone::Gold => (Palette::GOLD_TINT, Palette::GOLD_TEXT),
        PillTone::Error => (Palette::ERROR_TINT, Palette::ERROR_TEXT),
        PillTone::Neutral => (Palette::SURFACE_CONTAINER, Palette::TEXT_PRIMARY),
    };
    Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 8))
        .show(ui, |ui| {
            split_row(
                ui,
                |ui| {
                    ui.label(RichText::new(&message).font(font_semibold(12.5)).color(fg));
                },
                |ui| {
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("Dismiss").font(font_regular(11.5)).color(fg),
                            )
                            .frame(false),
                        )
                        .clicked()
                    {
                        app.status_banner = None;
                    }
                },
            );
        });
}

fn render_camera_card(app: &mut CharoGuiApp, ui: &mut Ui, viewport_height: f32) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let preview_running = app.camera.mode() == CameraMode::Preview;
        let mut toggle_preview = false;
        let row_w = ui.available_width();

        ui.allocate_ui_with_layout(
            Vec2::new(row_w, 30.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(
                    RichText::new("V4L2 Camera & Verification Preview")
                        .font(font_semibold(15.5))
                        .color(Palette::TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 8.0;
                    let preview_label = if preview_running {
                        "Stop Preview"
                    } else {
                        "Live Preview"
                    };
                    if ui
                        .add_enabled_ui(!app.busy_action, |ui| secondary_button(ui, preview_label))
                        .inner
                        .clicked()
                    {
                        toggle_preview = true;
                    }
                });
            },
        );
        if toggle_preview {
            app.queue_command(AppCommand::ToggleCameraPreview);
        }

        if preview_running {
            ui.add_space(12.0);
            render_viewfinder(app, ui, viewport_height);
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

        painter.image(
            tex.id(),
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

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

/// Circular mirrored camera aperture with 60-tick radial progress ring for face enrollment.
fn render_circular_enrollment_card(app: &mut CharoGuiApp, ui: &mut Ui, hud: &EnrollmentHud) {
    let mut cancel_now = false;
    let mut skip_removal = false;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row(
            ui,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 4.0;
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(&hud.stage_label)
                                .font(font_semibold(16.0))
                                .color(Palette::PRIMARY_DARK),
                        );
                        if hud.two_step {
                            let (badge, tone) = if hud.awaiting_glasses_removal {
                                ("Take Off Glasses", PillTone::Gold)
                            } else if hud.appearance == Appearance::WithGlasses {
                                ("Glasses · Step 1 of 2", PillTone::Gold)
                            } else {
                                ("Without Glasses · Step 2 of 2", PillTone::Emerald)
                            };
                            status_pill(ui, badge, tone, true);
                        } else if hud.mode == EnrollmentMode::AutoDetect {
                            let (badge, tone) = if hud.glasses_detected {
                                ("Glasses Detected", PillTone::Gold)
                            } else {
                                ("Auto-Detect", PillTone::Neutral)
                            };
                            status_pill(ui, badge, tone, false);
                        }
                    });
                    ui.label(
                        RichText::new(&hud.guidance)
                            .font(font_semibold(13.0))
                            .color(Palette::GOLD_TEXT),
                    );
                });
            },
            |ui| {
                ui.horizontal(|ui| {
                    if hud.awaiting_glasses_removal
                        && secondary_button(ui, "Skip & Save Glasses Only").clicked()
                    {
                        skip_removal = true;
                    }
                    if secondary_button(ui, "Cancel Enrollment").clicked() {
                        cancel_now = true;
                    }
                });
            },
        );

        ui.add_space(10.0);

        let avail_w = ui.available_width();
        let studio_h = 300.0;
        let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, studio_h), Sense::hover());
        let painter = ui.painter_at(rect);
        let center = rect.center();
        let aperture_radius = 100.0;
        let aperture_rect = Rect::from_center_size(center, Vec2::splat(aperture_radius * 2.0));

        painter.circle_filled(center, aperture_radius, Palette::SURFACE_CONTAINER);

        if let Some(ref tex) = app.preview_texture
            && app.camera.is_running()
        {
            painter.image(
                tex.id(),
                aperture_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                Color32::WHITE,
            );
        } else {
            painter.text(
                center,
                egui::Align2::CENTER_CENTER,
                "Starting camera...",
                font_regular(12.0),
                Palette::TEXT_SECONDARY,
            );
        }

        let time_secs = ui.input(|i| i.time);
        draw_radial_enrollment_ring(
            &painter,
            center,
            aperture_radius,
            &RadialRingState {
                pose_counts: &hud.pose_counts,
                frames_per_pose: hud.frames_per_pose,
                active_pose: hud.active_pose,
                blink_stage: hud.blink_stage,
                time_secs,
            },
        );
        ui.ctx().request_repaint();

        ui.add_space(10.0);

        // Progress chips: removal status while waiting for glasses off, otherwise 5-pose chips
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
            if hud.awaiting_glasses_removal {
                status_pill(ui, "With Glasses · Saved", PillTone::Emerald, true);
                let label = if hud.glasses_clear_frames > 0 {
                    format!(
                        "Confirming glasses removed {}/{}",
                        hud.glasses_clear_frames, hud.glasses_clear_required
                    )
                } else {
                    "Waiting for glasses to be taken off...".to_string()
                };
                status_pill(ui, &label, PillTone::Gold, false);
            } else {
                for (i, pose) in PoseTarget::ALL.iter().enumerate() {
                    let count = hud.pose_counts[i];
                    let req = hud.frames_per_pose;
                    let tone = if count >= req {
                        PillTone::Emerald
                    } else if hud.active_pose == Some(*pose) {
                        PillTone::Gold
                    } else {
                        PillTone::Neutral
                    };
                    status_pill(ui, &format!("{pose:?} {count}/{req}"), tone, count >= req);
                }
                if let (Some(yaw), Some(pitch)) = (hud.yaw_deg, hud.pitch_deg) {
                    mono_chip(ui, &format!("Yaw {yaw:+.1}° · Pitch {pitch:+.1}°"), None);
                }
            }
        });
    });

    if skip_removal {
        app.queue_command(AppCommand::SkipGlassesRemoval);
    }
    if cancel_now {
        app.queue_command(AppCommand::CancelEnrollment);
    }
}

fn render_appearances_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    let mut start_enroll: Option<EnrollmentMode> = None;
    let mut remove_glasses = false;
    let mut trigger_delete_profile = false;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let profile = &app.snapshot.profile;
        let username = profile.username.clone();
        let profile_exists = profile.profile_exists;
        let std_count = profile.standard_vectors;
        let glasses_count = profile.glasses_vectors;
        let total_count = profile.total_vectors;
        let enrolling = matches!(app.camera.mode(), CameraMode::Enroll(_));

        split_row(
            ui,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("Face Profile")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    let created_note = profile
                        .created_unix_secs
                        .map(|ts| format!(" · enrolled unix {ts}"))
                        .unwrap_or_default();
                    ui.label(
                        RichText::new(format!(
                            "{username}.bin · {total_count} vectors · chmod 0600{created_note}"
                        ))
                        .font(font_regular(11.5))
                        .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                let btn_label = if profile_exists {
                    "Re-enroll Face"
                } else {
                    "Enroll Face"
                };
                if ui
                    .add_enabled_ui(!app.busy_action && !enrolling, |ui| {
                        primary_button(ui, btn_label)
                    })
                    .inner
                    .clicked()
                {
                    start_enroll = Some(EnrollmentMode::AutoDetect);
                }
            },
        );

        ui.add_space(6.0);
        ui.label(
            RichText::new(
                "Glasses are detected automatically — if worn, enrolls with glasses first then asks you to remove them.",
            )
            .font(font_regular(11.5))
            .color(Palette::TEXT_SECONDARY),
        );

        ui.add_space(10.0);

        // Standard appearance row
        subtile_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            split_row(
                ui,
                |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("Standard (No Glasses)")
                                .font(font_semibold(13.0))
                                .color(Palette::TEXT_PRIMARY),
                        );
                        let sub = if std_count > 0 {
                            format!("5 poses · {std_count} vectors enrolled")
                        } else {
                            "Not enrolled yet — click Enroll Face above".to_string()
                        };
                        ui.label(
                            RichText::new(sub)
                                .font(font_regular(11.5))
                                .color(Palette::TEXT_SECONDARY),
                        );
                    });
                },
                |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled_ui(!app.busy_action && !enrolling, |ui| {
                                secondary_button(ui, "Scan Only")
                            })
                            .inner
                            .clicked()
                        {
                            start_enroll = Some(EnrollmentMode::Single(Appearance::Standard));
                        }
                        if std_count > 0 {
                            status_pill(ui, "Enrolled", PillTone::Emerald, true);
                        }
                    });
                },
            );
        });

        ui.add_space(8.0);

        // With Glasses appearance row (optional)
        subtile_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            split_row(
                ui,
                |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("With Glasses (Optional)")
                                .font(font_semibold(13.0))
                                .color(Palette::TEXT_PRIMARY),
                        );
                        let sub = if glasses_count > 0 {
                            format!("5 poses · {glasses_count} vectors · Glare-resistant blink CNN")
                        } else {
                            "Auto-enrolled if wearing glasses during Enroll Face".to_string()
                        };
                        ui.label(
                            RichText::new(sub)
                                .font(font_regular(11.5))
                                .color(Palette::TEXT_SECONDARY),
                        );
                    });
                },
                |ui| {
                    ui.horizontal(|ui| {
                        if ui
                            .add_enabled_ui(!app.busy_action && !enrolling, |ui| {
                                secondary_button(
                                    ui,
                                    if glasses_count > 0 {
                                        "Scan Only"
                                    } else {
                                        "Add Glasses"
                                    },
                                )
                            })
                            .inner
                            .clicked()
                        {
                            start_enroll = Some(EnrollmentMode::Single(Appearance::WithGlasses));
                        }
                        if glasses_count > 0 {
                            if ui
                                .add_enabled_ui(!app.busy_action && !enrolling, |ui| {
                                    secondary_button(ui, "Remove")
                                })
                                .inner
                                .clicked()
                            {
                                remove_glasses = true;
                            }
                            status_pill(ui, "Enrolled", PillTone::Emerald, true);
                        }
                    });
                },
            );
        });

        if profile_exists {
            ui.add_space(10.0);
            soft_divider(ui);
            ui.add_space(8.0);
            split_row(
                ui,
                |ui| {
                    ui.label(
                        RichText::new("Delete all stored embeddings for this user")
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_MUTED),
                    );
                },
                |ui| {
                    ui.add_enabled_ui(!app.busy_action && !enrolling, |ui| {
                        if app.confirm_delete_profile {
                            ui.horizontal(|ui| {
                                if secondary_button(ui, "Cancel").clicked() {
                                    app.confirm_delete_profile = false;
                                }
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
                            });
                        } else if secondary_button(ui, "Remove Profile").clicked() {
                            app.confirm_delete_profile = true;
                        }
                    });
                },
            );
        }
    });

    if let Some(enroll_mode) = start_enroll {
        app.queue_command(AppCommand::StartEnrollment(enroll_mode));
    }
    if remove_glasses {
        app.queue_command(AppCommand::RemoveProfile { glasses_only: true });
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
        split_row(
            ui,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("Liveness Mode")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new("Synced with /etc/pam.d/* and charoface")
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                if app.pam_dirty {
                    ui.add_enabled_ui(!app.busy_action, |ui| {
                        ui.horizontal(|ui| {
                            if small_primary_button(ui, "Apply Changes").clicked() {
                                apply_now = true;
                            }
                            if secondary_button(ui, "Discard").clicked() {
                                discard_now = true;
                            }
                        });
                    });
                }
            },
        );
        ui.add_space(10.0);

        if radio_mode_card(
            ui,
            app.selected_policy == AuthPolicy::PassiveAndBlink,
            "Passive + Blink (Recommended)",
            "MiniFASNet (>= 0.90) + 4-frame 3D parallax + eye-state blink (<= 0.25) + 3-of-5 consensus.",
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
            "Blink Only",
            "Batched MRL eye-state CNN blink (<= 0.25) + 4-frame 3D parallax + 3-of-5 match consensus.",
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
            "No Blink (Hands-free)",
            "MiniFASNet (>= 0.90) + awake-eye (>= 0.45) + 4-frame 3D parallax + 3-of-5 consensus.",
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

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row(
            ui,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("Linux-PAM Services")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new("Enable face unlock per authentication stack")
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                if app.pam_dirty {
                    if ui
                        .add_enabled_ui(!app.busy_action, |ui| {
                            small_primary_button(ui, "Apply PAM")
                        })
                        .inner
                        .clicked()
                    {
                        apply_now = true;
                    }
                } else {
                    status_pill(ui, "Synced", PillTone::Emerald, false);
                }
            },
        );
        ui.add_space(10.0);

        let count = app.snapshot.pam_services.len();
        for idx in 0..count {
            let display = app.snapshot.pam_services[idx].display_name.clone();
            let subtitle = app.snapshot.pam_services[idx].subtitle.clone();
            let available = app.snapshot.pam_services[idx].available;

            split_row(
                ui,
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
    });

    if apply_now {
        app.queue_command(AppCommand::ApplyPamConfig);
    }
}

fn render_daemon_models_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    let mut trigger_restart = false;
    let mut trigger_refresh = false;

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row(
            ui,
            |ui| {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new("charoface Daemon")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    if app.snapshot.daemon_online {
                        status_pill(ui, "Active", PillTone::Emerald, true);
                    } else {
                        status_pill(ui, "Offline", PillTone::Error, true);
                    }
                });
            },
            |ui| {
                ui.add_enabled_ui(!app.busy_action, |ui| {
                    if small_primary_button(ui, "Restart Daemon").clicked() {
                        trigger_restart = true;
                    }
                    if secondary_button(ui, "Ping").clicked() {
                        trigger_refresh = true;
                    }
                });
            },
        );
        ui.add_space(10.0);

        subtile_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            kv_row(ui, "Socket", &app.snapshot.socket_path);
            let ping_text = match (&app.snapshot.daemon_version, app.snapshot.daemon_ping_ms) {
                (Some(v), Some(ms)) => format!("v{v} · Pong ({ms} ms) · SO_PEERCRED (RootOrSelf)"),
                _ => "Offline · SO_PEERCRED (RootOrSelf)".to_string(),
            };
            kv_row(ui, "Daemon IPC", &ping_text);
            let pam_text = app
                .snapshot
                .pam_so_size_kb
                .map(|kb| format!("pam_faceunlock.so ({kb} KB)"))
                .unwrap_or_else(|| "pam_faceunlock.so (not installed)".to_string());
            kv_row(ui, "PAM Module", &pam_text);
            kv_row(
                ui,
                "Models Dir",
                &app.snapshot.models_dir.display().to_string(),
            );
        });
    });

    if trigger_restart {
        app.queue_command(AppCommand::RestartDaemon);
    }
    if trigger_refresh {
        app.queue_command(AppCommand::RefreshSnapshot);
    }
}

// ---------------------------------------------------------------------------
// Dedicated Sidebar Pages
// ---------------------------------------------------------------------------

fn render_face_profiles(app: &mut CharoGuiApp, ui: &mut Ui) {
    split_row(
        ui,
        |ui| {
            ui.vertical(|ui| {
                render_page_title(
                    ui,
                    "Face Profiles",
                    "Enroll and manage 5-angle biometric embeddings for standard and glasses appearances.",
                );
            });
        },
        |ui| {
            if secondary_button(ui, "Refresh Profile").clicked() {
                app.queue_command(AppCommand::RefreshSnapshot);
            }
        },
    );
    render_banner_if_any(app, ui);
    ui.add_space(14.0);

    // Circular 60-tick Enrollment Studio (when enrolling)
    if let Some(hud) = app.latest_enroll_hud.clone()
        && matches!(app.camera.mode(), CameraMode::Enroll(_))
    {
        render_circular_enrollment_card(app, ui, &hud);
        ui.add_space(16.0);
    }

    render_appearances_card(app, ui);
}

fn render_liveness_camera(app: &mut CharoGuiApp, ui: &mut Ui) {
    let daemon_online = app.snapshot.daemon_online;
    let busy = app.busy_action;
    let mut trigger_auth = false;

    split_row(
        ui,
        |ui| {
            ui.vertical(|ui| {
                render_page_title(
                    ui,
                    "Liveness & Camera",
                    "Preview V4L2 camera framing and test live authentication.",
                );
            });
        },
        |ui| {
            let label = if busy {
                "Scanning..."
            } else {
                "Test Live Auth"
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

    render_banner_if_any(app, ui);
    ui.add_space(14.0);

    // Vertically centered V4L2 device selector card
    let mut new_device = None;
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let row_w = ui.available_width();
        ui.allocate_ui_with_layout(
            Vec2::new(row_w, 28.0),
            egui::Layout::left_to_right(egui::Align::Center),
            |ui| {
                ui.label(
                    RichText::new("V4L2 Camera Device")
                        .font(font_semibold(14.5))
                        .color(Palette::TEXT_PRIMARY),
                );
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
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
                });
            },
        );
    });
    if let Some(dev) = new_device {
        app.queue_command(AppCommand::SelectCameraDevice(dev));
    }

    ui.add_space(16.0);
    render_camera_card(app, ui, 340.0);
    ui.add_space(16.0);
    render_liveness_mode_card(app, ui);
}

fn render_pam_services(app: &mut CharoGuiApp, ui: &mut Ui) {
    render_page_title(
        ui,
        "PAM Services",
        "Control which Linux-PAM authentication stacks invoke pam_faceunlock.so.",
    );
    render_banner_if_any(app, ui);
    ui.add_space(14.0);

    render_pam_services_card(app, ui);
    ui.add_space(16.0);

    let mut apply_now = false;
    let mut remove_all = false;
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("Active PAM Configuration Lines")
                .font(font_semibold(15.0))
                .color(Palette::TEXT_PRIMARY),
        );
        ui.add_space(8.0);
        for svc in &app.snapshot.pam_services {
            let line = svc
                .raw_line
                .as_deref()
                .unwrap_or("(disabled — password only)");
            kv_row(ui, &svc.id, line);
        }
        ui.add_space(12.0);
        ui.add_enabled_ui(!app.busy_action, |ui| {
            ui.horizontal(|ui| {
                if primary_button(ui, "Sync Selected Services").clicked() {
                    apply_now = true;
                }
                if secondary_button(ui, "Remove From All PAM Files").clicked() {
                    remove_all = true;
                }
            });
        });
    });
    if apply_now {
        app.queue_command(AppCommand::ApplyPamConfig);
    }
    if remove_all {
        app.queue_command(AppCommand::RemoveAllPam);
    }
}

fn render_daemon_models(app: &mut CharoGuiApp, ui: &mut Ui) {
    render_page_title(
        ui,
        "Daemon & Models",
        "Inspect charoface daemon status, IPC socket, and active paths.",
    );
    render_banner_if_any(app, ui);
    ui.add_space(14.0);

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
