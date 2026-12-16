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

//! Root `eframe::App` state controller for CharoFaceUnlock desktop dashboard.

use std::sync::Arc;
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use eframe::egui::{self, Color32, Frame, Margin, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use faceunlock_core::AuthPolicy;

use crate::camera_preview::{CameraPreviewController, PreviewSample};
use crate::system::{ActionResult, LiveAuthOutcome, SystemBackend, SystemSnapshot};
use crate::theme::{
    Palette, PillTone, apply_theme, font_semibold, load_brand_icon_texture, nav_item,
};
use crate::views::render_active_page;

/// Active left-rail navigation section.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NavPage {
    Overview,
    FaceProfiles,
    LivenessCamera,
    PamServices,
    DaemonModels,
}

/// Deferred UI action dispatched after rendering to avoid borrow conflicts.
#[derive(Debug, Clone)]
pub enum AppCommand {
    RefreshSnapshot,
    TestLiveAuth,
    ToggleCameraPreview,
    ApplyPamConfig,
    RemoveAllPam,
    LaunchEnroll { glasses_only: bool },
}

/// Main desktop application state.
pub struct CharoGuiApp {
    backend: Arc<dyn SystemBackend>,
    pub active_page: NavPage,
    pub snapshot: SystemSnapshot,
    pub selected_policy: AuthPolicy,
    pub pam_timeout_ms: u64,
    pub pam_toggles: Vec<bool>,
    pub pam_dirty: bool,
    pub auth_in_progress: bool,
    pub status_banner: Option<(PillTone, String)>,
    pub camera: CameraPreviewController,
    pub latest_preview: Option<PreviewSample>,
    pub preview_texture: Option<egui::TextureHandle>,
    brand_icon: Option<egui::TextureHandle>,
    tx: Sender<ActionResult>,
    rx: Receiver<ActionResult>,
    pending_commands: Vec<AppCommand>,
}

impl CharoGuiApp {
    pub fn new(cc: &eframe::CreationContext<'_>, backend: Arc<dyn SystemBackend>) -> Self {
        apply_theme(&cc.egui_ctx);
        let brand_icon = load_brand_icon_texture(&cc.egui_ctx);

        let snapshot = backend.collect_snapshot();
        let selected_policy = snapshot.active_policy;
        let pam_timeout_ms = snapshot.pam_timeout_ms;
        let pam_toggles = snapshot.pam_services.iter().map(|s| s.enabled).collect();
        let (tx, rx) = mpsc::channel();

        Self {
            backend,
            active_page: NavPage::Overview,
            snapshot,
            selected_policy,
            pam_timeout_ms,
            pam_toggles,
            pam_dirty: false,
            auth_in_progress: false,
            status_banner: None,
            camera: CameraPreviewController::default(),
            latest_preview: None,
            preview_texture: None,
            brand_icon,
            tx,
            rx,
            pending_commands: Vec::new(),
        }
    }

    pub fn queue_command(&mut self, cmd: AppCommand) {
        self.pending_commands.push(cmd);
    }

    fn process_commands(&mut self, ctx: &egui::Context) {
        let cmds = std::mem::take(&mut self.pending_commands);
        for cmd in cmds {
            match cmd {
                AppCommand::RefreshSnapshot => self.spawn_refresh(ctx.clone()),
                AppCommand::TestLiveAuth => {
                    // Release camera preview immediately so `faceunlockd` has exclusive V4L2 access.
                    if self.camera.is_running() {
                        self.camera.stop();
                        self.latest_preview = None;
                        self.preview_texture = None;
                    }
                    self.auth_in_progress = true;
                    self.status_banner = Some((
                        PillTone::Gold,
                        "Look at the camera and blink to verify live authentication...".to_string(),
                    ));
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let user = self.snapshot.profile.username.clone();
                    let policy = self.selected_policy;
                    let timeout_ms = self.pam_timeout_ms;
                    let ctx_clone = ctx.clone();
                    thread::spawn(move || {
                        let outcome = backend.run_live_auth(&user, policy, timeout_ms);
                        let _ = tx.send(ActionResult::LiveAuth(outcome));
                        let snap = backend.collect_snapshot();
                        let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                        ctx_clone.request_repaint();
                    });
                }
                AppCommand::ToggleCameraPreview => {
                    if self.camera.is_running() {
                        self.camera.stop();
                        self.latest_preview = None;
                        self.preview_texture = None;
                    } else {
                        self.camera.start(ctx.clone());
                    }
                }
                AppCommand::ApplyPamConfig => {
                    let selected_services: Vec<String> = self
                        .snapshot
                        .pam_services
                        .iter()
                        .zip(self.pam_toggles.iter())
                        .filter_map(|(svc, &on)| {
                            if on && svc.available {
                                Some(svc.id.clone())
                            } else {
                                None
                            }
                        })
                        .collect();
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let policy = self.selected_policy;
                    let timeout_ms = self.pam_timeout_ms;
                    let ctx_clone = ctx.clone();
                    self.status_banner = Some((
                        PillTone::Gold,
                        "Applying PAM configuration via Polkit (pkexec)...".to_string(),
                    ));
                    thread::spawn(move || {
                        let res = backend.apply_pam_config(policy, timeout_ms, &selected_services);
                        let _ = tx.send(ActionResult::PamApplied(res));
                        let snap = backend.collect_snapshot();
                        let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                        ctx_clone.request_repaint();
                    });
                }
                AppCommand::RemoveAllPam => {
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let ctx_clone = ctx.clone();
                    thread::spawn(move || {
                        let res = backend.remove_all_pam();
                        let _ = tx.send(ActionResult::PamApplied(res));
                        let snap = backend.collect_snapshot();
                        let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                        ctx_clone.request_repaint();
                    });
                }
                AppCommand::LaunchEnroll { glasses_only } => {
                    if self.camera.is_running() {
                        self.camera.stop();
                        self.latest_preview = None;
                        self.preview_texture = None;
                    }
                    let res = self
                        .backend
                        .launch_enrollment(&self.snapshot.profile.username, glasses_only);
                    let _ = self.tx.send(ActionResult::EnrollLaunched(res));
                }
            }
        }
    }

    fn spawn_refresh(&self, ctx: egui::Context) {
        let backend = Arc::clone(&self.backend);
        let tx = self.tx.clone();
        thread::spawn(move || {
            let snap = backend.collect_snapshot();
            let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
            ctx.request_repaint();
        });
    }

    fn poll_background_results(&mut self, ctx: &egui::Context) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                ActionResult::Snapshot(snap) => {
                    let snap = *snap;
                    if !self.pam_dirty {
                        self.selected_policy = snap.active_policy;
                        self.pam_timeout_ms = snap.pam_timeout_ms;
                        self.pam_toggles = snap.pam_services.iter().map(|s| s.enabled).collect();
                    }
                    self.snapshot = snap;
                }
                ActionResult::LiveAuth(outcome) => {
                    self.auth_in_progress = false;
                    match outcome {
                        LiveAuthOutcome::Authenticated {
                            similarity,
                            elapsed_ms,
                        } => {
                            self.status_banner = Some((
                                PillTone::Emerald,
                                format!(
                                    "Authenticated '{}' in {} ms (cosine similarity {:.3})",
                                    self.snapshot.profile.username, elapsed_ms, similarity
                                ),
                            ));
                        }
                        LiveAuthOutcome::Failed { message } => {
                            self.status_banner = Some((PillTone::Error, message));
                        }
                    }
                }
                ActionResult::PamApplied(res) => match res {
                    Ok(msg) => {
                        self.pam_dirty = false;
                        self.status_banner = Some((PillTone::Emerald, msg));
                    }
                    Err(err) => {
                        self.status_banner = Some((PillTone::Error, err));
                    }
                },
                ActionResult::EnrollLaunched(res) => match res {
                    Ok(msg) => self.status_banner = Some((PillTone::Emerald, msg)),
                    Err(err) => self.status_banner = Some((PillTone::Error, err)),
                },
            }
        }

        // Sync latest camera frame texture if live preview is active.
        if self.camera.is_running()
            && let Some(sample) = self.camera.latest_sample()
        {
            match self.preview_texture {
                Some(ref mut tex) => {
                    tex.set(sample.image.clone(), egui::TextureOptions::LINEAR);
                }
                None => {
                    self.preview_texture = Some(ctx.load_texture(
                        "v4l2_camera_preview",
                        sample.image.clone(),
                        egui::TextureOptions::LINEAR,
                    ));
                }
            }
            self.latest_preview = Some(sample);
        }
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("charo_sidebar")
            .exact_size(236.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(Palette::SIDEBAR)
                    .stroke(Stroke::new(1.0, Palette::OUTLINE_SOFT))
                    .inner_margin(Margin::symmetric(16, 18)),
            )
            .show(ui, |ui| {
                // Brand header (matches Stitch "Dashboard" clean rail with Designs/Icon.png)
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 10.0;
                    if let Some(ref icon_tex) = self.brand_icon {
                        let (rect, _) = ui.allocate_exact_size(Vec2::splat(36.0), Sense::hover());
                        ui.painter().image(
                            icon_tex.id(),
                            rect,
                            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                            Color32::WHITE,
                        );
                    }
                    ui.label(
                        RichText::new("CharoFaceUnlock")
                            .font(font_semibold(16.0))
                            .color(Palette::PRIMARY_DARK),
                    );
                });

                ui.add_space(22.0);

                // Navigation items
                let items = [
                    (NavPage::Overview, "Overview"),
                    (NavPage::FaceProfiles, "Face Profiles"),
                    (NavPage::LivenessCamera, "Liveness & Camera"),
                    (NavPage::PamServices, "PAM Services"),
                    (NavPage::DaemonModels, "Daemon & Models"),
                ];
                ui.spacing_mut().item_spacing.y = 6.0;
                for (page, label) in items {
                    if nav_item(ui, label, self.active_page == page).clicked() {
                        self.active_page = page;
                    }
                }
            });
    }
}

impl eframe::App for CharoGuiApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_background_results(&ctx);
        self.render_sidebar(ui);

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(Palette::BACKGROUND)
                    .inner_margin(Margin::symmetric(28, 22)),
            )
            .show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        render_active_page(self, ui);
                    });
            });

        self.process_commands(&ctx);
    }
}
