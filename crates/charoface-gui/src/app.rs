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

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread;

use eframe::egui::{self, Color32, Frame, Margin, Pos2, Rect, RichText, Sense, Stroke, Vec2};
use faceunlock_core::AuthPolicy;
use faceunlock_vision::EnrollmentMode;

use crate::camera_preview::{
    CameraMode, CameraPreviewController, EnrollmentHud, PreviewSample, list_v4l_devices,
};
use crate::lock_watcher::spawn_screen_lock_watcher;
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
    SelectCameraDevice(PathBuf),
    StartEnrollment(EnrollmentMode),
    SkipGlassesRemoval,
    CancelEnrollment,
    RemoveProfile { glasses_only: bool },
    ApplyPamConfig,
    DiscardPamEdits,
    RemoveAllPam,
    RestartDaemon,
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
    pub busy_action: bool,
    pub confirm_delete_profile: bool,
    pub status_banner: Option<(NavPage, PillTone, String)>,
    pending_banner_page: NavPage,
    pub available_cameras: Vec<PathBuf>,
    pub camera: CameraPreviewController,
    paused_for_lock: Arc<AtomicBool>,
    resume_preview_after_auth: bool,
    pub latest_preview: Option<PreviewSample>,
    pub latest_enroll_hud: Option<EnrollmentHud>,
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
        let available_cameras = list_v4l_devices();
        let camera = CameraPreviewController::default();
        let paused_for_lock = Arc::new(AtomicBool::new(false));
        let (cam_running, preview_active) = camera.lock_pause_handles();
        spawn_screen_lock_watcher(
            cam_running,
            preview_active,
            Arc::clone(&paused_for_lock),
            tx.clone(),
            cc.egui_ctx.clone(),
        );

        Self {
            backend,
            active_page: NavPage::Overview,
            snapshot,
            selected_policy,
            pam_timeout_ms,
            pam_toggles,
            pam_dirty: false,
            busy_action: false,
            confirm_delete_profile: false,
            status_banner: None,
            pending_banner_page: NavPage::Overview,
            available_cameras,
            camera,
            paused_for_lock,
            resume_preview_after_auth: false,
            latest_preview: None,
            latest_enroll_hud: None,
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

    fn stop_camera_and_clear(&mut self) {
        if self.camera.is_running() {
            self.camera.stop();
        }
        self.latest_preview = None;
        self.latest_enroll_hud = None;
        self.preview_texture = None;
    }

    fn process_commands(&mut self, ctx: &egui::Context) {
        let cmds = std::mem::take(&mut self.pending_commands);
        for cmd in cmds {
            match cmd {
                AppCommand::RefreshSnapshot => {
                    self.available_cameras = list_v4l_devices();
                    self.spawn_refresh(ctx.clone());
                }
                AppCommand::TestLiveAuth => {
                    self.resume_preview_after_auth = self.camera.mode() == CameraMode::Preview;
                    self.stop_camera_and_clear();
                    self.busy_action = true;
                    let prompt = match self.selected_policy {
                        AuthPolicy::Passive => "Scanning face (No Blink / Passive MiniFASNet)...",
                        AuthPolicy::Blink => "Look at the camera and blink once...",
                        AuthPolicy::PassiveAndBlink => {
                            "Look at the camera and blink once (Passive + Blink)..."
                        }
                    };
                    self.status_banner =
                        Some((NavPage::LivenessCamera, PillTone::Gold, prompt.to_string()));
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
                    if self.camera.mode() == CameraMode::Preview {
                        self.stop_camera_and_clear();
                    } else {
                        self.camera.start_preview(ctx.clone());
                    }
                }
                AppCommand::SelectCameraDevice(dev) => {
                    let was_preview = self.camera.mode() == CameraMode::Preview;
                    self.camera.set_device(dev);
                    self.latest_preview = None;
                    self.preview_texture = None;
                    if was_preview {
                        self.camera.start_preview(ctx.clone());
                    }
                }
                AppCommand::StartEnrollment(mode) => {
                    self.confirm_delete_profile = false;
                    self.active_page = NavPage::FaceProfiles;
                    self.status_banner = None;
                    self.camera.start_enrollment(ctx.clone(), mode);
                }
                AppCommand::SkipGlassesRemoval => {
                    self.camera.request_skip_glasses_removal();
                }
                AppCommand::CancelEnrollment => {
                    self.stop_camera_and_clear();
                    self.status_banner = Some((
                        NavPage::FaceProfiles,
                        PillTone::Neutral,
                        "Face enrollment cancelled; webcam released.".to_string(),
                    ));
                }
                AppCommand::RemoveProfile { glasses_only } => {
                    self.confirm_delete_profile = false;
                    self.busy_action = true;
                    self.pending_banner_page = NavPage::FaceProfiles;
                    self.status_banner = Some((
                        NavPage::FaceProfiles,
                        PillTone::Gold,
                        "Updating face profile via Polkit (pkexec)...".to_string(),
                    ));
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let user = self.snapshot.profile.username.clone();
                    let ctx_clone = ctx.clone();
                    thread::spawn(move || {
                        let res = backend.remove_profile(&user, glasses_only);
                        let _ = tx.send(ActionResult::CommandFeedback(res));
                        let snap = backend.collect_snapshot();
                        let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                        ctx_clone.request_repaint();
                    });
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
                    self.busy_action = true;
                    self.pending_banner_page = self.active_page;
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let policy = self.selected_policy;
                    let timeout_ms = self.pam_timeout_ms;
                    let ctx_clone = ctx.clone();
                    self.status_banner = Some((
                        self.active_page,
                        PillTone::Gold,
                        "Syncing /etc/pam.d/* via Polkit (pkexec)...".to_string(),
                    ));
                    thread::spawn(move || {
                        let res = backend.apply_pam_config(policy, timeout_ms, &selected_services);
                        let _ = tx.send(ActionResult::CommandFeedback(res));
                        let snap = backend.collect_snapshot();
                        let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                        ctx_clone.request_repaint();
                    });
                }
                AppCommand::DiscardPamEdits => {
                    self.selected_policy = self.snapshot.active_policy;
                    self.pam_timeout_ms = self.snapshot.pam_timeout_ms;
                    self.pam_toggles = self
                        .snapshot
                        .pam_services
                        .iter()
                        .map(|s| s.enabled)
                        .collect();
                    self.pam_dirty = false;
                }
                AppCommand::RemoveAllPam => {
                    self.busy_action = true;
                    self.pending_banner_page = NavPage::PamServices;
                    self.status_banner = Some((
                        NavPage::PamServices,
                        PillTone::Gold,
                        "Removing pam_faceunlock.so from /etc/pam.d/* via Polkit...".to_string(),
                    ));
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let ctx_clone = ctx.clone();
                    thread::spawn(move || {
                        let res = backend.remove_all_pam();
                        let _ = tx.send(ActionResult::CommandFeedback(res));
                        let snap = backend.collect_snapshot();
                        let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                        ctx_clone.request_repaint();
                    });
                }
                AppCommand::RestartDaemon => {
                    self.stop_camera_and_clear();
                    self.busy_action = true;
                    self.pending_banner_page = NavPage::DaemonModels;
                    self.status_banner = Some((
                        NavPage::DaemonModels,
                        PillTone::Gold,
                        "Restarting charoface.service via Polkit...".to_string(),
                    ));
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let ctx_clone = ctx.clone();
                    thread::spawn(move || {
                        let res = backend.restart_daemon();
                        let _ = tx.send(ActionResult::CommandFeedback(res));
                        let snap = backend.collect_snapshot();
                        let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                        ctx_clone.request_repaint();
                    });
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
                    self.busy_action = false;
                    match outcome {
                        LiveAuthOutcome::Authenticated {
                            similarity,
                            elapsed_ms,
                        } => {
                            self.status_banner = Some((
                                NavPage::LivenessCamera,
                                PillTone::Emerald,
                                format!(
                                    "Authenticated '{}' in {} ms (cosine similarity {:.3})",
                                    self.snapshot.profile.username, elapsed_ms, similarity
                                ),
                            ));
                        }
                        LiveAuthOutcome::Failed { message } => {
                            self.status_banner =
                                Some((NavPage::LivenessCamera, PillTone::Error, message));
                        }
                    }
                    if self.resume_preview_after_auth {
                        self.resume_preview_after_auth = false;
                        self.camera.start_preview(ctx.clone());
                    }
                }
                ActionResult::ScreenLockChanged(locked) => {
                    if locked {
                        self.latest_preview = None;
                        self.preview_texture = None;
                    } else if self.paused_for_lock.swap(false, Ordering::SeqCst) {
                        self.camera.start_preview(ctx.clone());
                    }
                }
                ActionResult::CommandFeedback(res) => {
                    self.busy_action = false;
                    let page = self.pending_banner_page;
                    match res {
                        Ok(msg) => {
                            self.pam_dirty = false;
                            self.status_banner = Some((page, PillTone::Emerald, msg));
                        }
                        Err(err) => {
                            self.status_banner = Some((page, PillTone::Error, err));
                        }
                    }
                }
            }
        }

        // Check if an in-app enrollment finished capturing and commit all captured appearances via Polkit.
        if let Some((mode, entries)) = self.camera.take_completed_enrollment() {
            let replace_all = mode == EnrollmentMode::AutoDetect;
            self.latest_preview = None;
            self.latest_enroll_hud = None;
            self.preview_texture = None;
            self.busy_action = true;
            self.pending_banner_page = NavPage::FaceProfiles;
            self.status_banner = Some((
                NavPage::FaceProfiles,
                PillTone::Gold,
                format!(
                    "Captured {} embeddings — saving to profile via Polkit...",
                    entries.len(),
                ),
            ));
            let backend = Arc::clone(&self.backend);
            let tx = self.tx.clone();
            let user = self.snapshot.profile.username.clone();
            let ctx_clone = ctx.clone();
            thread::spawn(move || {
                let res = backend.commit_enrolled_entries(&user, &entries, replace_all);
                let _ = tx.send(ActionResult::CommandFeedback(res));
                let snap = backend.collect_snapshot();
                let _ = tx.send(ActionResult::Snapshot(Box::new(snap)));
                ctx_clone.request_repaint();
            });
        }

        // Sync live camera frame & enrollment HUD if worker is active.
        if self.camera.is_running() {
            self.latest_enroll_hud = self.camera.enrollment_hud();
            if let Some(sample) = self.camera.latest_sample() {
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
    }

    fn render_sidebar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("charo_sidebar")
            .exact_size(212.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(Palette::SIDEBAR)
                    .stroke(Stroke::new(1.0, Palette::OUTLINE_SOFT))
                    .inner_margin(Margin::symmetric(14, 16)),
            )
            .show(ui, |ui| {
                let brand_w = ui.available_width();
                ui.allocate_ui_with_layout(
                    Vec2::new(brand_w, 32.0),
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        if let Some(ref icon_tex) = self.brand_icon {
                            let (rect, _) =
                                ui.allocate_exact_size(Vec2::splat(32.0), Sense::hover());
                            ui.painter().image(
                                icon_tex.id(),
                                rect,
                                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                Color32::WHITE,
                            );
                        }
                        ui.label(
                            RichText::new("Charo Face Unlock")
                                .font(font_semibold(15.0))
                                .color(Palette::PRIMARY_DARK),
                        );
                    },
                );

                ui.add_space(22.0);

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
                    .inner_margin(Margin::symmetric(20, 18)),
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
