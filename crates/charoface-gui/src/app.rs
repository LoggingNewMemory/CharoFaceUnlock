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
use std::time::{Duration, Instant};

const BANNER_AUTO_DISMISS: Duration = Duration::from_secs(5);

/// Transient notification banner scoped to a single sidebar page.
#[derive(Debug, Clone)]
pub struct StatusBanner {
    pub page: NavPage,
    pub tone: PillTone,
    pub message: String,
    pub created_at: Instant,
    pub dismiss_at: Option<Instant>,
}

use eframe::egui::{self, Color32, Frame, Margin, Pos2, Rect, Sense, Stroke, Vec2};
use faceunlock_core::{AuthPolicy, LowLightAssistMode};
use faceunlock_vision::EnrollmentMode;

use crate::camera_preview::{
    CameraMode, CameraPreviewController, EnrollmentHud, PreviewSample, list_v4l_devices,
};
use crate::lock_watcher::spawn_screen_lock_watcher;
use crate::preferences::{load_theme, save_theme};
use crate::system::{ActionResult, LiveAuthOutcome, SystemBackend, SystemSnapshot};
use crate::theme::{
    PillTone, ThemeMode, animate, apply_theme, font_regular, font_semibold,
    load_brand_icon_texture, nav_item, palette, set_theme, theme_switcher,
};
use crate::views::render_active_page;

/// Smooth UI animation state for the square-to-circle enrollment frame & progress ring.
#[derive(Debug, Default, Clone)]
pub struct EnrollAnimState {
    pub morph_t: f32,
    pub display_progress: f32,
    pub last_tick: Option<Instant>,
}

impl EnrollAnimState {
    pub fn reset(&mut self) {
        self.morph_t = 0.0;
        self.display_progress = 0.0;
        self.last_tick = None;
    }

    pub fn step(&mut self, face_locked: bool, target_progress: f32) {
        let now = Instant::now();
        let dt = self
            .last_tick
            .map(|prev| now.saturating_duration_since(prev).as_secs_f32().min(0.1))
            .unwrap_or(0.016);
        self.last_tick = Some(now);

        let target_morph = if face_locked { 1.0 } else { 0.0 };
        let morph_alpha = 1.0 - (-8.5 * dt).exp();
        self.morph_t = (self.morph_t + (target_morph - self.morph_t) * morph_alpha).clamp(0.0, 1.0);

        let tp = target_progress.clamp(0.0, 1.0);
        if tp + 0.25 < self.display_progress {
            // Clean reset when transitioning from with-glasses pass to without-glasses pass
            self.display_progress = tp;
        } else {
            let prog_alpha = 1.0 - (-7.5 * dt).exp();
            self.display_progress =
                (self.display_progress + (tp - self.display_progress) * prog_alpha).clamp(0.0, 1.0);
        }
    }
}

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
    TestLiveAuth,
    ToggleCameraPreview,
    SelectCameraDevice(PathBuf),
    SetLowLightMode(LowLightAssistMode),
    StartEnrollment(EnrollmentMode),
    CancelEnrollment,
    DismissEnrollmentDone,
    RemoveProfile { glasses_only: bool },
    ApplyPamConfig,
    DiscardPamEdits,
    RemoveAllPam,
    RestartDaemon,
    SetTheme(ThemeMode),
}

/// Main desktop application state.
pub struct CharoGuiApp {
    backend: Arc<dyn SystemBackend>,
    pub active_page: NavPage,
    pub theme_mode: ThemeMode,
    page_entered_at: Instant,
    pub snapshot: SystemSnapshot,
    pub selected_policy: AuthPolicy,
    pub low_light_mode: LowLightAssistMode,
    pub pam_timeout_ms: u64,
    pub pam_toggles: Vec<bool>,
    pub pam_dirty: bool,
    pub busy_action: bool,
    pub confirm_delete_profile: bool,
    pub status_banner: Option<StatusBanner>,
    pending_banner_page: NavPage,
    pub enrollment_saving_at: Option<Instant>,
    pub enrollment_done_at: Option<Instant>,
    enroll_token: Option<[u8; 32]>,
    pub enroll_anim: EnrollAnimState,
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
        let theme_mode = load_theme();
        apply_theme(&cc.egui_ctx, theme_mode);
        let brand_icon = load_brand_icon_texture(&cc.egui_ctx);

        let snapshot = backend.collect_snapshot();
        let selected_policy = snapshot.active_policy;
        let low_light_mode = snapshot.low_light_mode;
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
            theme_mode,
            page_entered_at: Instant::now(),
            snapshot,
            selected_policy,
            low_light_mode,
            pam_timeout_ms,
            pam_toggles,
            pam_dirty: false,
            busy_action: false,
            confirm_delete_profile: false,
            status_banner: None,
            pending_banner_page: NavPage::Overview,
            enrollment_saving_at: None,
            enrollment_done_at: None,
            enroll_token: None,
            enroll_anim: EnrollAnimState::default(),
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

    pub fn navigate_to(&mut self, page: NavPage) {
        if self.active_page != page {
            if page != NavPage::FaceProfiles {
                self.enrollment_done_at = None;
            }
            self.active_page = page;
            self.page_entered_at = Instant::now();
        }
    }

    fn set_status_banner(
        &mut self,
        page: NavPage,
        tone: PillTone,
        message: impl Into<String>,
        auto_dismiss: bool,
    ) {
        let now = Instant::now();
        self.status_banner = Some(StatusBanner {
            page,
            tone,
            message: message.into(),
            created_at: now,
            dismiss_at: auto_dismiss.then(|| now + BANNER_AUTO_DISMISS),
        });
    }

    fn update_banner_timer(&mut self, ctx: &egui::Context) {
        if let Some(ref banner) = self.status_banner
            && let Some(deadline) = banner.dismiss_at
        {
            let now = Instant::now();
            if now >= deadline {
                self.status_banner = None;
            } else {
                let remaining = deadline.saturating_duration_since(now);
                // Smoothly animate fade-in (first 0.2s) and countdown/fade-out.
                if banner.created_at.elapsed() < Duration::from_millis(220)
                    || remaining < Duration::from_millis(400)
                {
                    ctx.request_repaint();
                } else {
                    ctx.request_repaint_after(Duration::from_millis(33));
                }
            }
        }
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
                AppCommand::TestLiveAuth => {
                    self.resume_preview_after_auth = self.camera.mode() == CameraMode::Preview;
                    self.stop_camera_and_clear();
                    self.busy_action = true;
                    let prompt = match self.selected_policy {
                        AuthPolicy::Passive => "Looking for your face...",
                        AuthPolicy::Blink | AuthPolicy::PassiveAndBlink => {
                            "Look at the camera and blink once..."
                        }
                    };
                    self.pending_banner_page = self.active_page;
                    self.set_status_banner(self.active_page, PillTone::Gold, prompt, false);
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
                AppCommand::SetLowLightMode(mode) => {
                    self.low_light_mode = mode;
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let ctx_clone = ctx.clone();
                    thread::spawn(move || {
                        let res = backend.set_low_light_mode(mode);
                        let _ = tx.send(ActionResult::LowLightModeUpdated(res));
                        ctx_clone.request_repaint();
                    });
                }
                AppCommand::StartEnrollment(mode) => {
                    self.confirm_delete_profile = false;
                    self.enrollment_saving_at = None;
                    self.enrollment_done_at = None;
                    self.enroll_token = None;
                    self.enroll_anim.reset();
                    self.active_page = NavPage::FaceProfiles;
                    self.busy_action = true;
                    self.set_status_banner(
                        NavPage::FaceProfiles,
                        PillTone::Gold,
                        "Enter your password to continue...",
                        false,
                    );
                    let backend = Arc::clone(&self.backend);
                    let tx = self.tx.clone();
                    let user = self.snapshot.profile.username.clone();
                    let ctx_clone = ctx.clone();
                    thread::spawn(move || {
                        let result = backend.authorize_enrollment(&user);
                        let _ = tx.send(ActionResult::EnrollAuthorized { mode, result });
                        ctx_clone.request_repaint();
                    });
                }
                AppCommand::CancelEnrollment => {
                    self.stop_camera_and_clear();
                    self.enroll_token = None;
                    self.enroll_anim.reset();
                    self.set_status_banner(
                        NavPage::FaceProfiles,
                        PillTone::Neutral,
                        "Face setup cancelled.",
                        true,
                    );
                }
                AppCommand::DismissEnrollmentDone => {
                    self.enrollment_done_at = None;
                }
                AppCommand::RemoveProfile { glasses_only } => {
                    self.confirm_delete_profile = false;
                    self.busy_action = true;
                    self.pending_banner_page = NavPage::FaceProfiles;
                    self.set_status_banner(
                        NavPage::FaceProfiles,
                        PillTone::Gold,
                        "Removing saved face data...",
                        false,
                    );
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
                    self.set_status_banner(
                        self.active_page,
                        PillTone::Gold,
                        "Saving settings...",
                        false,
                    );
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
                    self.set_status_banner(
                        NavPage::PamServices,
                        PillTone::Gold,
                        "Disabling face unlock everywhere...",
                        false,
                    );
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
                AppCommand::SetTheme(mode) => {
                    self.theme_mode = mode;
                    save_theme(mode);
                    set_theme(ctx, mode);
                }
                AppCommand::RestartDaemon => {
                    self.stop_camera_and_clear();
                    self.busy_action = true;
                    self.pending_banner_page = self.active_page;
                    self.set_status_banner(
                        self.active_page,
                        PillTone::Gold,
                        "Restarting background service...",
                        false,
                    );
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
                    self.low_light_mode = snap.low_light_mode;
                    self.snapshot = snap;
                }
                ActionResult::LowLightModeUpdated(res) => match res {
                    Ok(mode) => {
                        self.low_light_mode = mode;
                        self.snapshot.low_light_mode = mode;
                    }
                    Err(err) => {
                        self.set_status_banner(NavPage::LivenessCamera, PillTone::Error, err, true);
                    }
                },
                ActionResult::LiveAuth(outcome) => {
                    self.busy_action = false;
                    let page = self.pending_banner_page;
                    match outcome {
                        LiveAuthOutcome::Authenticated { elapsed_ms } => {
                            self.set_status_banner(
                                page,
                                PillTone::Emerald,
                                format!("Face recognized in {elapsed_ms} ms."),
                                true,
                            );
                        }
                        LiveAuthOutcome::Failed { message } => {
                            self.set_status_banner(page, PillTone::Error, message, true);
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
                ActionResult::EnrollAuthorized { mode, result } => {
                    self.busy_action = false;
                    match result {
                        Ok(token) => {
                            self.status_banner = None;
                            self.enroll_token = Some(token);
                            self.enroll_anim.reset();
                            self.camera.start_enrollment(ctx.clone(), mode);
                        }
                        Err(err) => {
                            self.enroll_token = None;
                            self.set_status_banner(
                                NavPage::FaceProfiles,
                                PillTone::Error,
                                err,
                                true,
                            );
                        }
                    }
                }
                ActionResult::CommandFeedback(res) => {
                    self.busy_action = false;
                    let page = self.pending_banner_page;
                    let was_enroll = self.enrollment_saving_at.take().is_some();
                    match res {
                        Ok(msg) => {
                            self.pam_dirty = false;
                            if was_enroll {
                                self.status_banner = None;
                                self.enrollment_done_at = Some(Instant::now());
                            } else {
                                self.set_status_banner(page, PillTone::Emerald, msg, true);
                            }
                        }
                        Err(err) => {
                            self.set_status_banner(page, PillTone::Error, err, true);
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
            self.enrollment_saving_at = Some(Instant::now());
            self.status_banner = None;
            let backend = Arc::clone(&self.backend);
            let tx = self.tx.clone();
            let user = self.snapshot.profile.username.clone();
            let token = self.enroll_token.take();
            let ctx_clone = ctx.clone();
            thread::spawn(move || {
                let res = backend.commit_enrolled_entries(&user, &entries, replace_all, token);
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
            .exact_size(220.0)
            .resizable(false)
            .frame(
                Frame::new()
                    .fill(palette().sidebar)
                    .stroke(Stroke::new(1.0, palette().outline_soft))
                    .inner_margin(Margin::symmetric(14, 16)),
            )
            .show(ui, |ui| {
                let brand_w = ui.available_width();
                let (brand_rect, _) =
                    ui.allocate_exact_size(Vec2::new(brand_w, 36.0), Sense::hover());
                let cy = brand_rect.center().y;
                let mut text_x = brand_rect.left();
                if let Some(ref icon_tex) = self.brand_icon {
                    let icon_size = 34.0;
                    let icon_rect = Rect::from_center_size(
                        Pos2::new(brand_rect.left() + icon_size * 0.5, cy),
                        Vec2::splat(icon_size),
                    );
                    ui.painter().image(
                        icon_tex.id(),
                        icon_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                    text_x = icon_rect.right() + 9.0;
                }
                ui.painter().text(
                    Pos2::new(text_x, cy - 7.0),
                    egui::Align2::LEFT_CENTER,
                    "Charo Face Unlock",
                    font_semibold(14.5),
                    palette().primary_dark,
                );
                ui.painter().text(
                    Pos2::new(text_x, cy + 8.5),
                    egui::Align2::LEFT_CENTER,
                    "By: Kana Wesley Yamada",
                    font_regular(10.5),
                    palette().text_muted,
                );

                ui.add_space(22.0);

                let items = [
                    (NavPage::Overview, "Overview"),
                    (NavPage::FaceProfiles, "Face Profile"),
                    (NavPage::LivenessCamera, "Camera"),
                    (NavPage::PamServices, "Unlock Services"),
                    (NavPage::DaemonModels, "System Service"),
                ];
                ui.spacing_mut().item_spacing.y = 6.0;

                // Paint the gliding espresso active pill smoothly behind the nav labels.
                let item_h = 38.0;
                let item_stride = item_h + 6.0;
                let active_idx = items
                    .iter()
                    .position(|(p, _)| *p == self.active_page)
                    .unwrap_or(0);
                let nav_origin = ui.cursor().min;
                let target_y = nav_origin.y + active_idx as f32 * item_stride;
                let pill_y = ui.ctx().animate_value_with_time(
                    ui.make_persistent_id("charo_sidebar_pill_y"),
                    target_y,
                    0.22,
                );
                let pill_rect = Rect::from_min_size(
                    Pos2::new(nav_origin.x, pill_y),
                    Vec2::new(ui.available_width(), item_h),
                );
                ui.painter().rect_filled(
                    pill_rect,
                    egui::CornerRadius::same(19),
                    palette().primary,
                );

                for (page, label) in items {
                    if nav_item(ui, label, self.active_page == page).clicked() {
                        self.navigate_to(page);
                    }
                }

                ui.add_space(10.0);
                if let Some(mode) = theme_switcher(ui, self.theme_mode) {
                    self.queue_command(AppCommand::SetTheme(mode));
                }
            });
    }
}

impl eframe::App for CharoGuiApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        animate(&ctx);
        self.poll_background_results(&ctx);
        self.update_banner_timer(&ctx);
        self.render_sidebar(ui);

        egui::CentralPanel::default()
            .frame(
                Frame::new()
                    .fill(palette().background)
                    .inner_margin(Margin::symmetric(20, 18)),
            )
            .show(ui, |ui| {
                // Smooth pure-fade page transition (180ms)
                let page_elapsed = self.page_entered_at.elapsed().as_secs_f32();
                if page_elapsed < 0.18 {
                    let u = 1.0 - (page_elapsed / 0.18).clamp(0.0, 1.0);
                    let eased = 1.0 - u * u * u;
                    ui.multiply_opacity(eased);
                    ctx.request_repaint();
                }

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        render_active_page(self, ui);
                    });
            });

        self.process_commands(&ctx);
        self.update_banner_timer(&ctx);
        self.render_warm_low_light_fill(ui);
    }
}

impl CharoGuiApp {
    /// Renders a gentle warm ivory/cream (`#FFF4E0`) perimeter ring/vignette during dim-light
    /// enrollment when `LowLightAssistMode::Auto` is active — brightening the user's face softly
    /// from the window edges while keeping the center softer to avoid harsh glasses glare.
    fn render_warm_low_light_fill(&self, ui: &egui::Ui) {
        let ctx = ui.ctx();
        let want_fill = self.low_light_mode == LowLightAssistMode::Auto
            && matches!(self.camera.mode(), CameraMode::Enroll(_))
            && self
                .latest_enroll_hud
                .as_ref()
                .is_some_and(|h| h.mean_luma < 58.0);

        let target = if want_fill {
            let luma = self
                .latest_enroll_hud
                .as_ref()
                .map(|h| h.mean_luma)
                .unwrap_or(40.0);
            if luma < 25.0 { 0.85 } else { 0.62 }
        } else {
            0.0
        };

        let intensity = ctx.animate_value_with_time(
            ui.make_persistent_id("charo_warm_fill_intensity"),
            target,
            0.30,
        );
        if intensity <= 0.01 {
            return;
        }

        let screen = ctx.content_rect();
        let painter = ctx.layer_painter(egui::LayerId::new(
            egui::Order::Foreground,
            ui.make_persistent_id("charo_warm_fill_layer"),
        ));
        // Soft warm cream `#FFF4E0` stepped perimeter frame (brighter edges, clear center).
        let border_steps = [(0.0, 26.0, 0.72), (26.0, 24.0, 0.42), (50.0, 24.0, 0.18)];
        for (inset, stroke_w, weight) in border_steps {
            let r = screen.shrink(inset + stroke_w * 0.5);
            if r.width() <= 0.0 || r.height() <= 0.0 {
                continue;
            }
            let alpha = (intensity * weight * 255.0).round().clamp(0.0, 255.0) as u8;
            let col = Color32::from_rgba_unmultiplied(0xFF, 0xF4, 0xE0, alpha);
            painter.rect_stroke(
                r,
                egui::CornerRadius::ZERO,
                Stroke::new(stroke_w, col),
                egui::StrokeKind::Middle,
            );
        }
    }
}
