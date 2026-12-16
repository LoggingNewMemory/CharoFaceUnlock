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
//! and `Daemon & Models`) styled after the Charo Face Unlock Stitch Design System.

use eframe::egui::{
    self, Align2, Color32, CornerRadius, Frame, Margin, Pos2, Rect, RichText, Sense, Stroke, Ui,
    Vec2,
};
use faceunlock_core::AuthPolicy;

use crate::app::{AppCommand, CharoGuiApp, NavPage};
use crate::system::{AuthEventOutcome, policy_label};
use crate::theme::{
    Palette, PillTone, card_frame, font_regular, font_semibold, mono_chip, primary_button,
    radio_mode_card, secondary_button, small_primary_button, soft_divider, split_row, status_pill,
    subtile_frame, toggle_switch,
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
        ui.add_space(12.0);
    }

    let full_w = ui.available_width();
    let gap = 22.0;
    let half_w = ((full_w - gap) * 0.5).max(300.0);

    // Matches the user's Stitch "Dashboard" screen: clean 2-card side-by-side workspace.
    ui.horizontal_top(|ui| {
        ui.spacing_mut().item_spacing.x = gap;
        ui.allocate_ui_with_layout(
            Vec2::new(half_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                render_liveness_mode_card(app, ui);
            },
        );
        ui.allocate_ui_with_layout(
            Vec2::new(half_w, 0.0),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                render_pam_services_card(app, ui);
            },
        );
    });
}

fn render_banner_if_any(app: &mut CharoGuiApp, ui: &mut Ui) {
    let Some((tone, message)) = app.status_banner.clone() else {
        return;
    };
    ui.add_space(8.0);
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
                            egui::Button::new(RichText::new("Dismiss").size(11.0).color(fg))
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
        let device_str = app.camera.device_display();
        let preview_running = app.camera.is_running();
        let mut toggle_preview = false;

        split_row(
            ui,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("V4L2 Camera & Verification Preview")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(format!("{device_str} · 640x480 YUYV · 30 fps"))
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                ui.spacing_mut().item_spacing.x = 8.0;
                let preview_label = if preview_running {
                    "Stop Preview"
                } else {
                    "Live Preview"
                };
                if secondary_button(ui, preview_label).clicked() {
                    toggle_preview = true;
                }
            },
        );
        if toggle_preview {
            app.queue_command(AppCommand::ToggleCameraPreview);
        }

        ui.add_space(12.0);

        // Dark espresso rounded viewfinder
        let desired = Vec2::new(ui.available_width(), viewport_height);
        let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
        let painter = ui.painter_at(rect);

        painter.rect_filled(rect, CornerRadius::same(18), Palette::VIEWPORT_BG);

        if let Some(ref tex) = app.preview_texture
            && app.camera.is_running()
        {
            // Render live webcam texture preserving aspect ratio inside the viewfinder.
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

            // Overlay live YuNet bounding box if a face is currently detected.
            if let Some(ref sample) = app.latest_preview
                && let Some(bbox) = sample.bbox
            {
                let sx = img_rect.width() / sample.width as f32;
                let sy = img_rect.height() / sample.height as f32;
                let face_rect = Rect::from_min_size(
                    Pos2::new(img_rect.left() + bbox.x * sx, img_rect.top() + bbox.y * sy),
                    Vec2::new(bbox.width * sx, bbox.height * sy),
                );
                draw_corner_brackets(&painter, face_rect, 16.0, Palette::GOLD_HIGHLIGHT);
            }
        } else {
            // Standby stylized biometric guide (matching Stitch overview viewfinder)
            let guide_rect = Rect::from_center_size(
                Pos2::new(rect.center().x, rect.center().y - 12.0),
                Vec2::new(rect.width() * 0.72, rect.height() * 0.66),
            );
            draw_corner_brackets(&painter, guide_rect, 18.0, Palette::GOLD_HIGHLIGHT);

            // Stylized dashed oval + eye-point EAR reticles
            let face_center = guide_rect.center();
            draw_dashed_ellipse(&painter, face_center, 44.0, 56.0, Palette::GOLD_HIGHLIGHT);
            let eye_y = face_center.y - 8.0;
            for dx in [-16.0, 16.0] {
                let ec = Pos2::new(face_center.x + dx, eye_y);
                painter.circle_stroke(ec, 8.5, Stroke::new(1.3, Palette::GOLD_HIGHLIGHT));
                painter.circle_filled(ec, 2.0, Palette::GOLD_HIGHLIGHT);
            }
            // Subtle nose / mouth markers
            painter.line_segment(
                [
                    Pos2::new(face_center.x, face_center.y - 2.0),
                    Pos2::new(face_center.x, face_center.y + 10.0),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(253, 182, 72, 110)),
            );
            painter.line_segment(
                [
                    Pos2::new(face_center.x - 10.0, face_center.y + 22.0),
                    Pos2::new(face_center.x + 10.0, face_center.y + 22.0),
                ],
                Stroke::new(1.0, Color32::from_rgba_unmultiplied(253, 182, 72, 110)),
            );
        }

        // Crisp monospace HUD pills along the bottom edge
        let (luma_text, ear_text, state_text, state_emerald) =
            if let Some(ref sample) = app.latest_preview {
                let ear = match (sample.ear_left, sample.ear_right) {
                    (Some(l), Some(r)) => format!("EAR L:{l:.2} R:{r:.2}"),
                    _ => "EAR: --".to_string(),
                };
                let ok_tag = if sample.bbox.is_some() {
                    "Face Tracked"
                } else {
                    "Searching..."
                };
                (
                    format!("Luma: {:.0}", sample.luminance),
                    ear,
                    ok_tag.to_string(),
                    sample.bbox.is_some(),
                )
            } else {
                (
                    "Luma: Standby".to_string(),
                    "EAR: On-demand".to_string(),
                    format!("{} OK", policy_label(app.selected_policy)),
                    app.snapshot.daemon_online,
                )
            };

        let hud_y = rect.bottom() - 26.0;
        let mut cursor_x = rect.left() + 14.0;
        cursor_x = draw_hud_pill(&painter, cursor_x, hud_y, "YuNet 640x640", false);
        cursor_x = draw_hud_pill(&painter, cursor_x + 8.0, hud_y, &luma_text, false);
        cursor_x = draw_hud_pill(&painter, cursor_x + 8.0, hud_y, &ear_text, false);
        let _ = draw_hud_pill(&painter, cursor_x + 8.0, hud_y, &state_text, state_emerald);

        if let Some(err) = app.camera.last_error() {
            ui.add_space(6.0);
            ui.label(
                RichText::new(err)
                    .font(font_regular(11.5))
                    .color(Palette::ERROR_TEXT),
            );
        }

        ui.add_space(10.0);
        ui.label(
            RichText::new(
                "Webcam opens strictly on demand during PAM authentication and releases immediately.",
            )
            .font(font_regular(11.5))
            .color(Palette::TEXT_SECONDARY),
        );
    });
}

fn render_performance_card(app: &CharoGuiApp, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("Recognition Performance")
                .font(font_semibold(15.5))
                .color(Palette::TEXT_PRIMARY),
        );
        ui.add_space(10.0);

        let tile_w = ((ui.available_width() - 12.0) * 0.5).max(110.0);
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing.x = 12.0;

            ui.allocate_ui(Vec2::new(tile_w, 0.0), |ui| {
                subtile_frame().show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(
                        RichText::new("Cosine Similarity")
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                    let sim_str = app
                        .snapshot
                        .avg_similarity
                        .map(|s| format!("{s:.3}"))
                        .unwrap_or_else(|| "--".to_string());
                    ui.label(
                        RichText::new(sim_str)
                            .font(font_semibold(22.0))
                            .color(Palette::PRIMARY_DARK),
                    );
                    ui.label(
                        RichText::new("Threshold >= 0.60\nMobileFaceNet 512-d")
                            .font(font_regular(10.5))
                            .color(Palette::TEXT_MUTED),
                    );
                });
            });

            ui.allocate_ui(Vec2::new(tile_w, 0.0), |ui| {
                subtile_frame().show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.label(
                        RichText::new("Avg. Unlock Time")
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                    let time_str = app
                        .snapshot
                        .avg_unlock_secs
                        .map(|s| format!("{s:.2}s"))
                        .unwrap_or_else(|| "--".to_string());
                    ui.label(
                        RichText::new(time_str)
                            .font(font_semibold(22.0))
                            .color(Palette::PRIMARY_DARK),
                    );
                    ui.label(
                        RichText::new("Preloaded ONNX\nOn-demand V4L2")
                            .font(font_regular(10.5))
                            .color(Palette::TEXT_MUTED),
                    );
                });
            });
        });
    });
}

fn render_appearances_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        let profile = &app.snapshot.profile;

        split_row(
            ui,
            |ui| {
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 2.0;
                    ui.label(
                        RichText::new("Enrolled Appearances")
                            .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                    );
                    ui.label(
                        RichText::new(format!("{}.bin · chmod 0600", profile.username))
                            .font(font_regular(11.0))
                            .color(Palette::TEXT_SECONDARY),
                    );
                });
            },
            |ui| {
                let count_label = if profile.readable_from_user {
                    profile.total_vectors.to_string()
                } else if profile.profile_exists {
                    "Enrolled".to_string()
                } else {
                    "0".to_string()
                };
                mono_chip(ui, &count_label, None);
            },
        );

        ui.add_space(10.0);

        // Standard appearance row
        let std_sub = if profile.readable_from_user {
            format!("5 poses · {} vectors", profile.standard_vectors)
        } else {
            "5 poses · root-protected 0600 profile".to_string()
        };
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
                        ui.label(
                            RichText::new(std_sub)
                                .font(font_regular(11.0))
                                .color(Palette::TEXT_SECONDARY),
                        );
                    });
                },
                |ui| {
                    if profile.profile_exists {
                        status_pill(ui, "Active", PillTone::Emerald, false);
                    } else {
                        status_pill(ui, "Not Enrolled", PillTone::Neutral, false);
                    }
                },
            );
        });

        ui.add_space(8.0);

        // Glasses appearance row
        let glasses_sub = if profile.readable_from_user {
            format!(
                "5 poses · {} vectors · Glasses EAR mode",
                profile.glasses_vectors
            )
        } else {
            "5 poses · Glasses EAR calibration".to_string()
        };
        let glasses_active = if profile.readable_from_user {
            profile.glasses_vectors > 0
        } else {
            profile.profile_exists
        };
        subtile_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            split_row(
                ui,
                |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new("With Glasses")
                                .font(font_semibold(13.0))
                                .color(Palette::TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new(glasses_sub)
                                .font(font_regular(11.0))
                                .color(Palette::TEXT_SECONDARY),
                        );
                    });
                },
                |ui| {
                    if glasses_active {
                        status_pill(ui, "Active", PillTone::Emerald, false);
                    } else {
                        status_pill(ui, "Optional", PillTone::Gold, false);
                    }
                },
            );
        });

        ui.add_space(10.0);
        if small_primary_button(ui, "Recalibrate Glasses").clicked() {
            app.queue_command(AppCommand::LaunchEnroll { glasses_only: true });
        }
    });
}

fn render_liveness_mode_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row(
            ui,
            |ui| {
                ui.label(
                    RichText::new("Anti-Spoofing Liveness Mode")
                        .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
                );
            },
            |ui| {
                if app.pam_dirty && small_primary_button(ui, "Apply Changes").clicked() {
                    app.queue_command(AppCommand::ApplyPamConfig);
                }
            },
        );
        ui.add_space(10.0);

        if radio_mode_card(
            ui,
            app.selected_policy == AuthPolicy::PassiveAndBlink,
            "Passive + Blink (Recommended)",
            "Layered protection: MiniFASNet texture/context check plus live symmetrical blink. Blocks photos and handheld video replays.",
        )
        .clicked()
        {
            app.selected_policy = AuthPolicy::PassiveAndBlink;
            app.pam_dirty = true;
        }
        ui.add_space(8.0);

        if radio_mode_card(
            ui,
            app.selected_policy == AuthPolicy::Blink,
            "Blink Only",
            "Symmetrical eye-point EAR blink check via MediaPipe FaceMesh. Blocks static photos; more tolerant of heavy glasses glare.",
        )
        .clicked()
        {
            app.selected_policy = AuthPolicy::Blink;
            app.pam_dirty = true;
        }
        ui.add_space(8.0);

        if radio_mode_card(
            ui,
            app.selected_policy == AuthPolicy::Passive,
            "No Blink (Hands-free)",
            "Passive MiniFASNet dual-scale (2.7x + 4.0x) texture check only. Instant unlock without blinking.",
        )
        .clicked()
        {
            app.selected_policy = AuthPolicy::Passive;
            app.pam_dirty = true;
        }
    });
}

fn render_pam_services_card(app: &mut CharoGuiApp, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("Linux-PAM Services (/etc/pam.d)")
                .font(font_semibold(15.5))
                .color(Palette::TEXT_PRIMARY),
        );
        ui.label(
            RichText::new("Fails open (PAM_IGNORE) to password on timeout or low light.")
                .font(font_regular(11.5))
                .color(Palette::TEXT_SECONDARY),
        );

        ui.add_space(10.0);

        let count = app.pam_toggles.len();
        for idx in 0..count {
            let entry = &app.snapshot.pam_services[idx];
            let display_name = entry.display_name.clone();
            let subtitle = entry.subtitle.clone();
            let available = entry.available;

            split_row(
                ui,
                |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new(&display_name)
                                .font(font_semibold(13.0))
                                .color(if available {
                                    Palette::TEXT_PRIMARY
                                } else {
                                    Palette::TEXT_MUTED
                                }),
                        );
                        ui.label(
                            RichText::new(if available {
                                subtitle.as_str()
                            } else {
                                "Service not installed on this machine"
                            })
                            .font(font_regular(11.0))
                            .color(Palette::TEXT_SECONDARY),
                        );
                    });
                },
                |ui| {
                    let enabled = &mut app.pam_toggles[idx];
                    ui.add_enabled_ui(available, |ui| {
                        if toggle_switch(ui, enabled).changed() {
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

        if app.pam_dirty {
            ui.add_space(12.0);
            split_row(
                ui,
                |ui| {
                    ui.label(
                        RichText::new("Unsaved PAM changes (applies via pkexec)")
                            .font(font_regular(11.5))
                            .color(Palette::GOLD_TEXT),
                    );
                },
                |ui| {
                    if small_primary_button(ui, "Apply PAM Changes").clicked() {
                        app.queue_command(AppCommand::ApplyPamConfig);
                    }
                },
            );
        }
    });
}

fn render_recent_events_card(app: &CharoGuiApp, ui: &mut Ui, max_rows: usize) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("Recent Authentication Events")
                .font(font_semibold(15.5))
                .color(Palette::TEXT_PRIMARY),
        );
        ui.label(
            RichText::new("Local faceunlockd systemd journal")
                .font(font_regular(11.5))
                .color(Palette::TEXT_SECONDARY),
        );
        ui.add_space(10.0);

        if app.snapshot.events.is_empty() {
            ui.label(
                RichText::new("No authentication events recorded yet in this boot journal.")
                    .font(font_regular(12.5))
                    .color(Palette::TEXT_MUTED),
            );
            return;
        }

        let slice_len = app.snapshot.events.len().min(max_rows);
        for (i, ev) in app.snapshot.events.iter().take(slice_len).enumerate() {
            split_row(
                ui,
                |ui| {
                    ui.vertical(|ui| {
                        ui.spacing_mut().item_spacing.y = 1.0;
                        ui.label(
                            RichText::new(&ev.title)
                                .font(font_semibold(13.0))
                                .color(Palette::TEXT_PRIMARY),
                        );
                        ui.label(
                            RichText::new(&ev.detail)
                                .font(font_regular(11.0))
                                .color(Palette::TEXT_SECONDARY),
                        );
                    });
                },
                |ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    let (badge_text, tone) = match ev.outcome {
                        AuthEventOutcome::Authenticated => ("Authenticated", PillTone::Emerald),
                        AuthEventOutcome::Fallback => ("Fallback", PillTone::Error),
                        AuthEventOutcome::LowLight => ("Low Light", PillTone::Gold),
                        AuthEventOutcome::SpoofBlocked => ("Spoof Blocked", PillTone::Error),
                    };
                    status_pill(ui, badge_text, tone, false);
                    ui.label(
                        RichText::new(&ev.metrics)
                            .font(font_regular(11.5))
                            .color(Palette::TEXT_SECONDARY),
                    );
                },
            );

            if i + 1 < slice_len {
                ui.add_space(6.0);
                soft_divider(ui);
                ui.add_space(6.0);
            }
        }
    });
}

fn render_daemon_models_card(app: &CharoGuiApp, ui: &mut Ui) {
    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("Daemon & ONNX Models")
                .font(font_semibold(15.5))
                .color(Palette::TEXT_PRIMARY),
        );
        ui.add_space(10.0);

        subtile_frame().show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            kv_mono_row(ui, "Socket", &app.snapshot.socket_path);
            let ping_text = app
                .snapshot
                .daemon_ping_ms
                .map(|ms| format!("Pong ({ms} ms) · SO_PEERCRED (RootOrSelf)"))
                .unwrap_or_else(|| "Offline · SO_PEERCRED (RootOrSelf)".to_string());
            kv_mono_row(ui, "Daemon IPC", &ping_text);
            let pam_text = app
                .snapshot
                .pam_so_size_kb
                .map(|kb| format!("pam_faceunlock.so ({kb} KB)"))
                .unwrap_or_else(|| "pam_faceunlock.so (not installed)".to_string());
            kv_mono_row(ui, "PAM Module", &pam_text);
            kv_mono_row(
                ui,
                "Models Dir",
                &app.snapshot.models_dir.display().to_string(),
            );
        });

        ui.add_space(10.0);

        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = Vec2::new(6.0, 6.0);
            for model in &app.snapshot.models {
                let dot = if model.present {
                    Palette::EMERALD_DOT
                } else {
                    Palette::ERROR_TEXT
                };
                let label = if model.present {
                    if model.size_bytes >= 1024 * 1024 {
                        format!(
                            "{} ({:.1}M)",
                            model.filename,
                            model.size_bytes as f64 / (1024.0 * 1024.0)
                        )
                    } else {
                        format!("{} ({}K)", model.filename, model.size_bytes / 1024)
                    }
                } else {
                    format!("{} (missing)", model.filename)
                };
                mono_chip(ui, &label, Some(dot));
            }
        });

        ui.add_space(8.0);
        let verified_count = app.snapshot.models.iter().filter(|m| m.present).count();
        ui.label(
            RichText::new(format!(
                "{:.1} MB total · {}/{} ONNX models present",
                app.snapshot.total_models_mb,
                verified_count,
                app.snapshot.models.len()
            ))
            .font(font_regular(11.0))
            .color(Palette::TEXT_SECONDARY),
        );
    });
}

// ---------------------------------------------------------------------------
// Dedicated Sidebar Pages
// ---------------------------------------------------------------------------

fn render_face_profiles(app: &mut CharoGuiApp, ui: &mut Ui) {
    render_page_title(
        ui,
        "Face Profiles",
        "Manage multi-angle 5-pose biometric embeddings for standard and glasses appearances.",
    );
    render_banner_if_any(app, ui);
    ui.add_space(14.0);

    render_appearances_card(app, ui);
    ui.add_space(16.0);

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.label(
            RichText::new("5-Angle + Glasses Enrollment Workflow")
                .font(font_semibold(15.5))
                            .color(Palette::TEXT_PRIMARY),
        );
        ui.add_space(6.0);
        ui.label(
            RichText::new(format!(
                "Profile storage: {} (UID {}, mode 0600, root-owned).",
                app.snapshot.profile.profile_path.display(),
                app.snapshot.profile.uid
            ))
            .font(font_regular(11.5))
            .color(Palette::TEXT_MUTED),
        );
        ui.add_space(8.0);
        ui.label(
            RichText::new(
                "Enrollment verifies a live blink before capturing 3 normalized 512-d MobileFaceNet vectors for each pose (Center, Up, Down, Left, Right). Adding a second 'With Glasses' appearance automatically enables glasses-aware EAR blink calibration in faceunlockd.",
            )
            .font(font_regular(13.0))
            .color(Palette::TEXT_SECONDARY),
        );
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if primary_button(ui, "Enroll Full Profile (Standard + Glasses)").clicked() {
                app.queue_command(AppCommand::LaunchEnroll {
                    glasses_only: false,
                });
            }
            if secondary_button(ui, "Add / Recalibrate Glasses Only").clicked() {
                app.queue_command(AppCommand::LaunchEnroll { glasses_only: true });
            }
            if secondary_button(ui, "Refresh Status").clicked() {
                app.queue_command(AppCommand::RefreshSnapshot);
            }
        });
    });
}

fn render_liveness_camera(app: &mut CharoGuiApp, ui: &mut Ui) {
    let daemon_online = app.snapshot.daemon_online;
    let auth_in_progress = app.auth_in_progress;
    let mut trigger_auth = false;

    split_row(
        ui,
        |ui| {
            ui.vertical(|ui| {
                render_page_title(
                    ui,
                    "Liveness & Camera",
                    "Preview V4L2 camera framing, live eye-aspect ratio (EAR), and test authentication.",
                );
            });
        },
        |ui| {
            let label = if auth_in_progress {
                "Scanning..."
            } else {
                "Test Live Auth"
            };
            if ui
                .add_enabled_ui(!auth_in_progress && daemon_online, |ui| {
                    primary_button(ui, label)
                })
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

    render_camera_card(app, ui, 340.0);
    ui.add_space(16.0);
    render_performance_card(app, ui);
    ui.add_space(16.0);
    render_liveness_mode_card(app, ui);
    ui.add_space(16.0);

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row(
            ui,
            |ui| {
                ui.label(
                    RichText::new("PAM Authentication Timeout")
                        .font(font_semibold(15.0))
                        .color(Palette::TEXT_PRIMARY),
                );
            },
            |ui| {
                mono_chip(ui, &format!("{} ms", app.pam_timeout_ms), None);
            },
        );
        ui.add_space(6.0);
        if ui
            .add(
                egui::Slider::new(&mut app.pam_timeout_ms, 2000..=15000)
                    .step_by(500.0)
                    .suffix(" ms"),
            )
            .changed()
        {
            app.pam_dirty = true;
        }
        ui.label(
            RichText::new(
                "Recommended: 5000 ms (or 7000 ms for extra headroom with Passive + Blink).",
            )
            .font(font_regular(11.5))
            .color(Palette::TEXT_SECONDARY),
        );
    });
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
            kv_mono_row(ui, &svc.id, line);
        }
        ui.add_space(12.0);
        ui.horizontal(|ui| {
            if primary_button(ui, "Apply Selected Services").clicked() {
                app.queue_command(AppCommand::ApplyPamConfig);
            }
            if secondary_button(ui, "Remove From All PAM Files").clicked() {
                app.queue_command(AppCommand::RemoveAllPam);
            }
        });
    });
}

fn render_daemon_models(app: &mut CharoGuiApp, ui: &mut Ui) {
    render_page_title(
        ui,
        "Daemon & Models",
        "Inspect faceunlockd IPC status, ONNX Runtime model weights, and live systemd logs.",
    );
    render_banner_if_any(app, ui);
    ui.add_space(14.0);

    render_daemon_models_card(app, ui);
    ui.add_space(16.0);
    render_recent_events_card(app, ui, 10);
    ui.add_space(16.0);

    card_frame().show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        split_row(
            ui,
            |ui| {
                ui.label(
                    RichText::new("Raw faceunlockd Journal")
                        .font(font_semibold(15.0))
                        .color(Palette::TEXT_PRIMARY),
                );
            },
            |ui| {
                if secondary_button(ui, "Refresh").clicked() {
                    app.queue_command(AppCommand::RefreshSnapshot);
                }
            },
        );
        ui.add_space(8.0);
        egui::ScrollArea::vertical()
            .max_height(220.0)
            .show(ui, |ui| {
                ui.label(
                    RichText::new(&app.snapshot.raw_logs)
                        .font(font_regular(11.0))
                        .color(Palette::TEXT_SECONDARY),
                );
            });
    });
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

fn kv_mono_row(ui: &mut Ui, key: &str, value: &str) {
    split_row(
        ui,
        |ui| {
            ui.label(
                RichText::new(key)
                    .font(font_regular(11.5))
                    .color(Palette::TEXT_SECONDARY),
            );
        },
        |ui| {
            ui.label(
                RichText::new(value)
                    .font(font_regular(11.0))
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

fn draw_dashed_ellipse(painter: &egui::Painter, center: Pos2, rx: f32, ry: f32, color: Color32) {
    let segments = 36;
    let stroke = Stroke::new(
        1.2,
        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 170),
    );
    for i in (0..segments).step_by(2) {
        let a0 = (i as f32 / segments as f32) * std::f32::consts::TAU;
        let a1 = ((i + 1) as f32 / segments as f32) * std::f32::consts::TAU;
        let p0 = Pos2::new(center.x + rx * a0.cos(), center.y + ry * a0.sin());
        let p1 = Pos2::new(center.x + rx * a1.cos(), center.y + ry * a1.sin());
        painter.line_segment([p0, p1], stroke);
    }
}

fn draw_hud_pill(
    painter: &egui::Painter,
    left_x: f32,
    center_y: f32,
    text: &str,
    emerald: bool,
) -> f32 {
    let font = font_regular(10.5);
    let galley = painter.layout_no_wrap(
        text.to_string(),
        font,
        if emerald {
            Palette::EMERALD_TEXT
        } else {
            Palette::VIEWPORT_HUD_TEXT
        },
    );
    let pad_x = 9.0;
    let height = 22.0;
    let width = galley.size().x + pad_x * 2.0;
    let rect = Rect::from_min_size(
        Pos2::new(left_x, center_y - height * 0.5),
        Vec2::new(width, height),
    );

    let fill = if emerald {
        Palette::EMERALD_TINT
    } else {
        Palette::VIEWPORT_HUD
    };
    painter.rect_filled(rect, CornerRadius::same(11), fill);
    if !emerald {
        painter.rect_stroke(
            rect,
            CornerRadius::same(11),
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(253, 182, 72, 60)),
            egui::StrokeKind::Inside,
        );
    }
    painter.text(
        rect.center(),
        Align2::CENTER_CENTER,
        text,
        font_regular(10.5),
        if emerald {
            Palette::EMERALD_TEXT
        } else {
            Palette::VIEWPORT_HUD_TEXT
        },
    );

    rect.right()
}
