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

//! Charo Face Unlock visual design system tokens and custom egui widgets
//! matching the Stitch Dashboard (warm cream, espresso brown, honey gold, emerald green).

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use eframe::egui::{
    self, Align, Color32, CornerRadius, FontData, FontDefinitions, FontFamily, FontId, Frame,
    Margin, Pos2, Rect, Response, RichText, Sense, Stroke, StrokeKind, Ui, Vec2,
};

const GOOGLE_SANS_REGULAR_WOFF2: &[u8] =
    include_bytes!("../assets/fonts/GoogleSansFlex-Regular.woff2");
const GOOGLE_SANS_SEMIBOLD_WOFF2: &[u8] =
    include_bytes!("../assets/fonts/GoogleSansFlex-SemiBold.woff2");
const APP_ICON_PNG: &[u8] = include_bytes!("../../../Designs/Icon.png");

/// Decodes the bundled `Designs/Icon.png` into raw RGBA bytes `(rgba, width, height)`.
pub fn decode_app_icon_rgba() -> Option<(Vec<u8>, u32, u32)> {
    let img = image::load_from_memory(APP_ICON_PNG).ok()?.into_rgba8();
    let (w, h) = img.dimensions();
    Some((img.into_raw(), w, h))
}

/// Builds an `egui::IconData` for the native window / taskbar icon.
pub fn load_window_icon() -> Option<egui::IconData> {
    let (rgba, width, height) = decode_app_icon_rgba()?;
    Some(egui::IconData {
        rgba,
        width,
        height,
    })
}

/// Loads the bundled app icon as an `egui::TextureHandle` for the sidebar header.
pub fn load_brand_icon_texture(ctx: &egui::Context) -> Option<egui::TextureHandle> {
    let (rgba, width, height) = decode_app_icon_rgba()?;
    let color_image =
        egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], &rgba);
    Some(ctx.load_texture(
        "charo_brand_icon",
        color_image,
        egui::TextureOptions::LINEAR,
    ))
}

const FONT_REGULAR_KEY: &str = "google_sans_regular";
const FONT_SEMIBOLD_KEY: &str = "google_sans_semibold";

/// Returns a Google Sans Regular [`FontId`] at `size` points.
pub fn font_regular(size: f32) -> FontId {
    FontId::new(size, FontFamily::Proportional)
}

/// Returns a Google Sans SemiBold [`FontId`] at `size` points.
pub fn font_semibold(size: f32) -> FontId {
    FontId::new(size, FontFamily::Name(FONT_SEMIBOLD_KEY.into()))
}

/// User-selectable application appearance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Light,
    Dark,
}

impl ThemeMode {
    pub fn label(self) -> &'static str {
        match self {
            ThemeMode::Light => "Light",
            ThemeMode::Dark => "Dark",
        }
    }

    pub(crate) fn key(self) -> &'static str {
        match self {
            ThemeMode::Light => "light",
            ThemeMode::Dark => "dark",
        }
    }

    pub(crate) fn parse(value: &str) -> Option<Self> {
        match value.trim() {
            "light" | "Light" => Some(ThemeMode::Light),
            "dark" | "Dark" => Some(ThemeMode::Dark),
            _ => None,
        }
    }
}

/// Canonical color palette extracted from the Charo Face Unlock Stitch Design System.
#[derive(Clone, Copy)]
pub struct Palette {
    // Surfaces
    pub background: Color32,
    pub sidebar: Color32,
    pub card: Color32,
    pub surface_low: Color32,
    pub surface_container: Color32,
    pub outline_variant: Color32,
    pub outline_soft: Color32,

    // Primary (Espresso Brown in light / Honey Cream in dark)
    pub primary: Color32,
    pub primary_hover: Color32,
    pub primary_dark: Color32,
    pub on_primary: Color32,

    // Text
    pub text_primary: Color32,
    pub text_secondary: Color32,
    pub text_muted: Color32,

    // Secondary (Honey Gold)
    pub gold_highlight: Color32,
    pub gold_tint: Color32,
    pub gold_bg_selected: Color32,
    pub gold_text: Color32,

    // Tertiary (Emerald Green)
    pub emerald: Color32,
    pub emerald_dot: Color32,
    pub emerald_tint: Color32,
    pub emerald_text: Color32,

    // Error / Warning
    pub error_tint: Color32,
    pub error_text: Color32,

    // Disabled switch track
    pub switch_off: Color32,
}

const LIGHT_PALETTE: Palette = Palette {
    background: Color32::from_rgb(0xFF, 0xF8, 0xF5),
    sidebar: Color32::from_rgb(0xF9, 0xF2, 0xEF),
    card: Color32::from_rgb(0xFF, 0xFF, 0xFF),
    surface_low: Color32::from_rgb(0xF9, 0xF2, 0xEF),
    surface_container: Color32::from_rgb(0xF3, 0xEC, 0xEA),
    outline_variant: Color32::from_rgb(0xD4, 0xC3, 0xBC),
    outline_soft: Color32::from_rgb(0xE6, 0xD9, 0xD3),

    primary: Color32::from_rgb(0x43, 0x27, 0x1A),
    primary_hover: Color32::from_rgb(0x46, 0x35, 0x2F),
    primary_dark: Color32::from_rgb(0x2B, 0x13, 0x07),
    on_primary: Color32::WHITE,

    text_primary: Color32::from_rgb(0x21, 0x1A, 0x14),
    text_secondary: Color32::from_rgb(0x50, 0x44, 0x3F),
    text_muted: Color32::from_rgb(0x82, 0x74, 0x6F),

    gold_highlight: Color32::from_rgb(0xFD, 0xB6, 0x48),
    gold_tint: Color32::from_rgb(0xFF, 0xEE, 0xDC),
    gold_bg_selected: Color32::from_rgb(0xFF, 0xF5, 0xE6),
    gold_text: Color32::from_rgb(0x70, 0x49, 0x00),

    emerald: Color32::from_rgb(0x0F, 0x51, 0x32),
    emerald_dot: Color32::from_rgb(0x19, 0x7A, 0x4B),
    emerald_tint: Color32::from_rgb(0xB0, 0xF1, 0xC7),
    emerald_text: Color32::from_rgb(0x00, 0x36, 0x1E),

    error_tint: Color32::from_rgb(0xFF, 0xDA, 0xD6),
    error_text: Color32::from_rgb(0x93, 0x00, 0x0A),

    switch_off: Color32::from_rgb(0xDF, 0xD9, 0xD6),
};

const DARK_PALETTE: Palette = Palette {
    background: Color32::from_rgb(0x17, 0x11, 0x0D),
    sidebar: Color32::from_rgb(0x12, 0x0D, 0x0A),
    card: Color32::from_rgb(0x21, 0x18, 0x12),
    surface_low: Color32::from_rgb(0x1B, 0x13, 0x0F),
    surface_container: Color32::from_rgb(0x2C, 0x21, 0x1A),
    outline_variant: Color32::from_rgb(0x53, 0x42, 0x39),
    outline_soft: Color32::from_rgb(0x3A, 0x2C, 0x24),

    primary: Color32::from_rgb(0xF2, 0xC9, 0x8A),
    primary_hover: Color32::from_rgb(0xFF, 0xD9, 0xA3),
    primary_dark: Color32::from_rgb(0xFB, 0xEA, 0xDF),
    on_primary: Color32::from_rgb(0x2B, 0x13, 0x07),

    text_primary: Color32::from_rgb(0xF5, 0xEA, 0xE2),
    text_secondary: Color32::from_rgb(0xC9, 0xB7, 0xAC),
    text_muted: Color32::from_rgb(0x98, 0x85, 0x7A),

    gold_highlight: Color32::from_rgb(0xFD, 0xB6, 0x48),
    gold_tint: Color32::from_rgb(0x3D, 0x2B, 0x14),
    gold_bg_selected: Color32::from_rgb(0x32, 0x25, 0x14),
    gold_text: Color32::from_rgb(0xFF, 0xD2, 0x8A),

    emerald: Color32::from_rgb(0x2E, 0x9B, 0x66),
    emerald_dot: Color32::from_rgb(0x4C, 0xC9, 0x8A),
    emerald_tint: Color32::from_rgb(0x18, 0x3B, 0x29),
    emerald_text: Color32::from_rgb(0xB6, 0xF0, 0xCF),

    error_tint: Color32::from_rgb(0x4A, 0x1E, 0x1C),
    error_text: Color32::from_rgb(0xFF, 0xB4, 0xAB),

    switch_off: Color32::from_rgb(0x40, 0x34, 0x2E),
};

const THEME_TRANSITION_SECS: f32 = 0.32;

#[derive(Clone, Copy)]
struct ThemeBlend {
    from: Palette,
    to: ThemeMode,
    started_at: Instant,
    active: bool,
}

static THEME_BLEND: OnceLock<Mutex<ThemeBlend>> = OnceLock::new();

fn theme_blend() -> &'static Mutex<ThemeBlend> {
    THEME_BLEND.get_or_init(|| {
        Mutex::new(ThemeBlend {
            from: LIGHT_PALETTE,
            to: ThemeMode::Light,
            started_at: Instant::now(),
            active: false,
        })
    })
}

fn palette_for(mode: ThemeMode) -> Palette {
    match mode {
        ThemeMode::Light => LIGHT_PALETTE,
        ThemeMode::Dark => DARK_PALETTE,
    }
}

/// Smoothly interpolates every design token between two palettes.
fn blend_palettes(from: Palette, to: Palette, t: f32) -> Palette {
    let mix = |a: Color32, b: Color32| lerp_color(a, b, t);
    Palette {
        background: mix(from.background, to.background),
        sidebar: mix(from.sidebar, to.sidebar),
        card: mix(from.card, to.card),
        surface_low: mix(from.surface_low, to.surface_low),
        surface_container: mix(from.surface_container, to.surface_container),
        outline_variant: mix(from.outline_variant, to.outline_variant),
        outline_soft: mix(from.outline_soft, to.outline_soft),
        primary: mix(from.primary, to.primary),
        primary_hover: mix(from.primary_hover, to.primary_hover),
        primary_dark: mix(from.primary_dark, to.primary_dark),
        on_primary: mix(from.on_primary, to.on_primary),
        text_primary: mix(from.text_primary, to.text_primary),
        text_secondary: mix(from.text_secondary, to.text_secondary),
        text_muted: mix(from.text_muted, to.text_muted),
        gold_highlight: mix(from.gold_highlight, to.gold_highlight),
        gold_tint: mix(from.gold_tint, to.gold_tint),
        gold_bg_selected: mix(from.gold_bg_selected, to.gold_bg_selected),
        gold_text: mix(from.gold_text, to.gold_text),
        emerald: mix(from.emerald, to.emerald),
        emerald_dot: mix(from.emerald_dot, to.emerald_dot),
        emerald_tint: mix(from.emerald_tint, to.emerald_tint),
        emerald_text: mix(from.emerald_text, to.emerald_text),
        error_tint: mix(from.error_tint, to.error_tint),
        error_text: mix(from.error_text, to.error_text),
        switch_off: mix(from.switch_off, to.switch_off),
    }
}

#[inline]
fn smoothstep(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn blended_palette(blend: &mut ThemeBlend) -> Palette {
    if !blend.active {
        return palette_for(blend.to);
    }
    let t = blend.started_at.elapsed().as_secs_f32() / THEME_TRANSITION_SECS;
    if t >= 1.0 {
        blend.active = false;
        return palette_for(blend.to);
    }
    blend_palettes(blend.from, palette_for(blend.to), smoothstep(t))
}

/// Returns the currently selected application theme.
pub fn current_theme() -> ThemeMode {
    theme_blend()
        .lock()
        .map(|blend| blend.to)
        .unwrap_or(ThemeMode::Light)
}

/// Returns the active color palette, interpolated while a theme transition is running.
pub fn palette() -> Palette {
    match theme_blend().lock() {
        Ok(mut blend) => blended_palette(&mut blend),
        Err(poisoned) => {
            let mut blend = poisoned.into_inner();
            blended_palette(&mut blend)
        }
    }
}

/// Returns `true` while the palette is still animating toward the selected theme.
pub fn is_transitioning() -> bool {
    match theme_blend().lock() {
        Ok(blend) => blend.active,
        Err(poisoned) => poisoned.into_inner().active,
    }
}

/// Advances the theme transition and keeps repainting until it finishes.
pub fn animate(ctx: &egui::Context) {
    if is_transitioning() {
        apply_visuals(ctx);
        ctx.request_repaint();
    }
}

/// Applies the selected theme's visuals and the embedded Google Sans WOFF2 fonts.
pub fn apply_theme(ctx: &egui::Context, mode: ThemeMode) {
    install_google_sans_fonts(ctx);
    match theme_blend().lock() {
        Ok(mut blend) => {
            blend.from = palette_for(mode);
            blend.to = mode;
            blend.active = false;
        }
        Err(poisoned) => {
            let mut blend = poisoned.into_inner();
            blend.from = palette_for(mode);
            blend.to = mode;
            blend.active = false;
        }
    }
    apply_visuals(ctx);
    apply_base_style(ctx);
    ctx.request_repaint();
}

/// Smoothly switches the active theme and refreshes egui visuals in place.
pub fn set_theme(ctx: &egui::Context, mode: ThemeMode) {
    match theme_blend().lock() {
        Ok(mut blend) => {
            if blend.to == mode && !blend.active {
                return;
            }
            let current = blended_palette(&mut blend);
            blend.from = current;
            blend.to = mode;
            blend.started_at = Instant::now();
            blend.active = true;
        }
        Err(poisoned) => {
            let mut blend = poisoned.into_inner();
            let current = blended_palette(&mut blend);
            blend.from = current;
            blend.to = mode;
            blend.started_at = Instant::now();
            blend.active = true;
        }
    }
    apply_visuals(ctx);
    apply_base_style(ctx);
    ctx.request_repaint();
}

fn apply_visuals(ctx: &egui::Context) {
    let p = palette();
    let mode = current_theme();

    let mut visuals = match mode {
        ThemeMode::Light => egui::Visuals::light(),
        ThemeMode::Dark => egui::Visuals::dark(),
    };
    visuals.panel_fill = p.background;
    visuals.window_fill = p.card;
    visuals.faint_bg_color = p.surface_low;
    visuals.extreme_bg_color = p.card;
    visuals.override_text_color = Some(p.text_primary);

    visuals.widgets.noninteractive.bg_fill = p.surface_low;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, p.outline_variant);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(12);

    visuals.widgets.inactive.bg_fill = p.card;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, p.outline_variant);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(10);

    visuals.widgets.hovered.bg_fill = p.surface_container;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, p.primary);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, p.text_primary);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(10);

    visuals.widgets.active.bg_fill = p.primary;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, p.primary);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, p.on_primary);
    visuals.widgets.active.corner_radius = CornerRadius::same(10);

    visuals.selection.bg_fill = p.gold_tint;
    visuals.selection.stroke = Stroke::new(1.0, p.gold_highlight);

    ctx.set_visuals(visuals);
}

fn apply_base_style(ctx: &egui::Context) {
    let mut style = (*ctx.global_style()).clone();
    style.spacing.item_spacing = Vec2::new(10.0, 10.0);
    style.spacing.button_padding = Vec2::new(14.0, 8.0);
    style.spacing.scroll.bar_width = 7.0;
    ctx.set_global_style(style);
}

/// Decompresses the bundled Google Sans Flex WOFF2 assets and registers them as the primary
/// typeface for all font families (`Proportional`, `Monospace`, and `google_sans_semibold`).
fn install_google_sans_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    if let Ok(regular_ttf) = wuff::decompress_woff2(GOOGLE_SANS_REGULAR_WOFF2) {
        fonts.font_data.insert(
            FONT_REGULAR_KEY.to_owned(),
            Arc::new(FontData::from_owned(regular_ttf)),
        );
        if let Some(prop) = fonts.families.get_mut(&FontFamily::Proportional) {
            prop.insert(0, FONT_REGULAR_KEY.to_owned());
        }
        if let Some(mono) = fonts.families.get_mut(&FontFamily::Monospace) {
            mono.insert(0, FONT_REGULAR_KEY.to_owned());
        }
    }

    if let Ok(semibold_ttf) = wuff::decompress_woff2(GOOGLE_SANS_SEMIBOLD_WOFF2) {
        fonts.font_data.insert(
            FONT_SEMIBOLD_KEY.to_owned(),
            Arc::new(FontData::from_owned(semibold_ttf)),
        );
        fonts.families.insert(
            FontFamily::Name(FONT_SEMIBOLD_KEY.into()),
            vec![FONT_SEMIBOLD_KEY.to_owned(), FONT_REGULAR_KEY.to_owned()],
        );
    }

    ctx.set_fonts(fonts);
}

/// Standard white elevated card with subtle 1px warm outline and 16px corner radius.
pub fn card_frame() -> Frame {
    Frame::new()
        .fill(palette().card)
        .stroke(Stroke::new(1.0, palette().outline_soft))
        .corner_radius(CornerRadius::same(16))
        .inner_margin(Margin::same(16))
}

/// Nested parchment tile frame inside a card (12px radius).
pub fn subtile_frame() -> Frame {
    Frame::new()
        .fill(palette().surface_low)
        .stroke(Stroke::new(1.0, palette().outline_soft))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(14, 12))
}

/// Compact pill badge style options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PillTone {
    Emerald,
    Gold,
    Error,
    Neutral,
}

impl PillTone {
    fn colors(self) -> (Color32, Color32, Color32) {
        match self {
            PillTone::Emerald => (
                palette().emerald_tint,
                palette().emerald_text,
                palette().emerald_dot,
            ),
            PillTone::Gold => (
                palette().gold_tint,
                palette().gold_text,
                palette().gold_highlight,
            ),
            PillTone::Error => (
                palette().error_tint,
                palette().error_text,
                palette().error_text,
            ),
            PillTone::Neutral => (
                palette().surface_container,
                palette().text_secondary,
                palette().text_muted,
            ),
        }
    }
}

/// Renders a full-pill semantic status badge (optionally with a leading dot).
pub fn status_pill(ui: &mut Ui, label: &str, tone: PillTone, with_dot: bool) {
    let (bg, fg, dot) = tone.colors();
    Frame::new()
        .fill(bg)
        .corner_radius(CornerRadius::same(20))
        .inner_margin(Margin::symmetric(10, 4))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;
                if with_dot {
                    let (rect, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                    ui.painter().circle_filled(rect.center(), 3.2, dot);
                }
                ui.label(RichText::new(label).font(font_semibold(11.5)).color(fg));
            });
        });
}

/// Linearly interpolates between two `Color32` values (`t` clamped to `0.0..=1.0`).
#[inline]
pub fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let mix = |x: u8, y: u8| -> u8 { (x as f32 + (y as f32 - x as f32) * t).round() as u8 };
    Color32::from_rgba_unmultiplied(
        mix(a.r(), b.r()),
        mix(a.g(), b.g()),
        mix(a.b(), b.b()),
        mix(a.a(), b.a()),
    )
}

/// Smoothly animated rich espresso-brown primary action button.
pub fn primary_button(ui: &mut Ui, label: &str) -> Response {
    animated_button(
        ui,
        label,
        13.0,
        36.0,
        10,
        palette().primary,
        palette().primary_hover,
        palette().primary_dark,
        palette().on_primary,
        Stroke::NONE,
    )
}

/// Smoothly animated warm white outlined secondary action button.
pub fn secondary_button(ui: &mut Ui, label: &str) -> Response {
    animated_button(
        ui,
        label,
        13.0,
        36.0,
        10,
        palette().card,
        palette().surface_container,
        palette().surface_low,
        palette().text_primary,
        Stroke::new(1.0, palette().outline_variant),
    )
}

/// Smoothly animated compact espresso button (e.g., Save Changes / Restart Service).
pub fn small_primary_button(ui: &mut Ui, label: &str) -> Response {
    animated_button(
        ui,
        label,
        12.0,
        30.0,
        9,
        palette().primary,
        palette().primary_hover,
        palette().primary_dark,
        palette().on_primary,
        Stroke::NONE,
    )
}

#[allow(clippy::too_many_arguments)]
fn animated_button(
    ui: &mut Ui,
    label: &str,
    font_size: f32,
    height: f32,
    radius: u8,
    base_fill: Color32,
    hover_fill: Color32,
    press_fill: Color32,
    text_color: Color32,
    stroke: Stroke,
) -> Response {
    let id = ui.make_persistent_id(("anim_btn", label, height as u32));
    let (prev_hov, prev_down) = ui
        .ctx()
        .data(|d| d.get_temp::<(bool, bool)>(id).unwrap_or((false, false)));
    let hov_t = ui
        .ctx()
        .animate_bool_with_time(id.with("h"), prev_hov && ui.is_enabled(), 0.14);
    let down_t = ui
        .ctx()
        .animate_bool_with_time(id.with("d"), prev_down && ui.is_enabled(), 0.08);

    let fill = lerp_color(lerp_color(base_fill, hover_fill, hov_t), press_fill, down_t);

    let button = egui::Button::new(
        RichText::new(label)
            .font(font_semibold(font_size))
            .color(text_color),
    )
    .fill(fill)
    .stroke(stroke)
    .corner_radius(CornerRadius::same(radius))
    .min_size(Vec2::new(0.0, height));

    let resp = ui
        .add(button)
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    ui.ctx()
        .data_mut(|d| d.insert_temp(id, (resp.hovered(), resp.is_pointer_button_down_on())));
    resp
}

/// Renders a custom smooth emerald/parchment pill toggle switch with color interpolation.
pub fn toggle_switch(ui: &mut Ui, on: &mut bool) -> Response {
    let desired_size = Vec2::new(40.0, 22.0);
    let (rect, mut response) = ui.allocate_exact_size(desired_size, Sense::click());
    if response.clicked() {
        *on = !*on;
        response.mark_changed();
    }
    response = response.on_hover_cursor(egui::CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let how_on = ui.ctx().animate_bool_with_time(response.id, *on, 0.18);
        let hov = ui.ctx().animate_bool_with_time(
            response.id.with("hov"),
            response.hovered() || response.is_pointer_button_down_on(),
            0.12,
        );
        let radius = rect.height() * 0.5;
        let track_color = lerp_color(palette().switch_off, palette().emerald, how_on);
        ui.painter()
            .rect_filled(rect, CornerRadius::same(radius as u8), track_color);

        let knob_x = egui::lerp((rect.left() + radius)..=(rect.right() - radius), how_on);
        let knob_center = Pos2::new(knob_x, rect.center().y);
        let knob_r = (radius - 3.0) + hov * 0.65;
        ui.painter().circle_filled(
            knob_center + Vec2::new(0.0, 0.8),
            knob_r,
            Color32::from_rgba_unmultiplied(0, 0, 0, 26),
        );
        ui.painter()
            .circle_filled(knob_center, knob_r, Color32::WHITE);
    }

    response
}

/// Renders the compact two-segment Light / Dark theme switcher used in the sidebar.
/// Returns `Some(mode)` when the user selects a different theme.
pub fn theme_switcher(ui: &mut Ui, current: ThemeMode) -> Option<ThemeMode> {
    let mut selected = None;
    let desired = Vec2::new(ui.available_width(), 32.0);
    let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
    if !ui.is_rect_visible(rect) {
        return None;
    }

    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, CornerRadius::same(16), palette().surface_container);
    painter.rect_stroke(
        rect,
        CornerRadius::same(16),
        Stroke::new(1.0, palette().outline_soft),
        StrokeKind::Inside,
    );

    let pad = 3.0;
    let gap = 2.0;
    let seg_w = ((rect.width() - pad * 2.0 - gap) / 2.0).max(1.0);
    let seg_h = (rect.height() - pad * 2.0).max(1.0);
    let modes = [ThemeMode::Light, ThemeMode::Dark];
    let seg_rects = [
        Rect::from_min_size(
            Pos2::new(rect.left() + pad, rect.top() + pad),
            Vec2::new(seg_w, seg_h),
        ),
        Rect::from_min_size(
            Pos2::new(rect.left() + pad + seg_w + gap, rect.top() + pad),
            Vec2::new(seg_w, seg_h),
        ),
    ];

    let mut pressed = false;
    for (idx, mode) in modes.into_iter().enumerate() {
        let id = ui.make_persistent_id(("theme_switcher_seg", mode.key()));
        let response = ui
            .interact(seg_rects[idx], id, Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        pressed |= response.is_pointer_button_down_on();
        let active = current == mode;
        let hover_t =
            ui.ctx()
                .animate_bool_with_time(id.with("hover"), !active && response.hovered(), 0.14);
        if hover_t > 0.01 {
            painter.rect_filled(
                seg_rects[idx],
                CornerRadius::same(13),
                with_alpha(palette().outline_variant, 0.42 * hover_t),
            );
        }
        if response.clicked() && !active {
            selected = Some(mode);
        }
    }

    // Gliding active pill: smoothly slides between Light and Dark segments.
    let active_idx = match current {
        ThemeMode::Light => 0,
        ThemeMode::Dark => 1,
    };
    let target_x = seg_rects[active_idx].left();
    let pill_x = ui.ctx().animate_value_with_time(
        ui.make_persistent_id("theme_switcher_pill_x"),
        target_x,
        0.24,
    );
    let pill_rect =
        Rect::from_min_size(Pos2::new(pill_x, rect.top() + pad), Vec2::new(seg_w, seg_h));
    let pressed_t = ui.ctx().animate_bool_with_time(
        ui.make_persistent_id("theme_switcher_pressed"),
        pressed,
        0.10,
    );
    painter.rect_filled(
        pill_rect,
        CornerRadius::same(13),
        lerp_color(palette().primary, palette().primary_hover, pressed_t * 0.55),
    );

    for (idx, mode) in modes.into_iter().enumerate() {
        let id = ui.make_persistent_id(("theme_switcher_seg", mode.key()));
        let active_t = ui
            .ctx()
            .animate_bool_with_time(id.with("active"), current == mode, 0.16);
        let fg = lerp_color(palette().text_secondary, palette().on_primary, active_t);
        painter.text(
            seg_rects[idx].center(),
            egui::Align2::CENTER_CENTER,
            mode.label(),
            font_semibold(11.5),
            fg,
        );
    }

    selected
}

/// Renders a smoothly animated selectable radio card matching the Unlock Security section.
pub fn radio_mode_card(ui: &mut Ui, selected: bool, title: &str, description: &str) -> Response {
    let id = ui.scope_id().with(("radio_mode_card", title));
    let hovered_prev = ui.ctx().data(|d| d.get_temp::<bool>(id).unwrap_or(false));

    let sel_t = ui
        .ctx()
        .animate_bool_with_time(id.with("sel"), selected, 0.18);
    let hov_t = ui
        .ctx()
        .animate_bool_with_time(id.with("hov"), hovered_prev && !selected, 0.14);

    let base_fill = lerp_color(palette().surface_low, palette().surface_container, hov_t);
    let fill = lerp_color(base_fill, palette().gold_bg_selected, sel_t);

    let base_border = lerp_color(palette().outline_soft, palette().outline_variant, hov_t);
    let border_col = lerp_color(base_border, palette().gold_highlight, sel_t);
    let border_w = 1.0 + 0.5 * sel_t;
    let stroke = Stroke::new(border_w, border_col);

    let inner = Frame::new()
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(12))
        .inner_margin(Margin::symmetric(14, 12))
        .show(ui, |ui| {
            ui.set_min_width(ui.available_width());
            ui.horizontal(|ui| {
                // Reserve left gutter for the radio indicator; painted vertically centered below.
                ui.add_space(28.0);
                ui.vertical(|ui| {
                    ui.spacing_mut().item_spacing.y = 3.0;
                    ui.add(
                        egui::Label::new(
                            RichText::new(title)
                                .font(font_semibold(13.5))
                                .color(palette().text_primary),
                        )
                        .selectable(false),
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(description)
                                .font(font_regular(12.0))
                                .color(palette().text_secondary),
                        )
                        .selectable(false)
                        .wrap(),
                    );
                });
            });
        });

    let card_rect = inner.response.rect;
    let center = Pos2::new(card_rect.left() + 22.0, card_rect.center().y);
    let ring_col = lerp_color(palette().outline_variant, palette().primary, sel_t);
    ui.painter()
        .circle_stroke(center, 7.0, Stroke::new(1.5, ring_col));
    if sel_t > 0.02 {
        ui.painter()
            .circle_filled(center, 7.5 * sel_t, palette().primary);
        ui.painter()
            .circle_filled(center, 3.0 * sel_t, palette().card);
    }

    let response = ui
        .interact(card_rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand);
    ui.ctx().data_mut(|d| d.insert_temp(id, response.hovered()));
    response
}

/// Renders a left-rail navigation button over the smoothly gliding active pill indicator.
pub fn nav_item(ui: &mut Ui, label: &str, active: bool) -> Response {
    let desired = Vec2::new(ui.available_width(), 38.0);
    let (rect, response) = ui.allocate_exact_size(desired, Sense::click());
    let response = response.on_hover_cursor(egui::CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let active_t = ui
            .ctx()
            .animate_bool_with_time(response.id.with("act"), active, 0.20);
        let hover_t = ui.ctx().animate_bool_with_time(
            response.id.with("hov"),
            !active && response.hovered(),
            0.14,
        );

        if hover_t > 0.01 {
            ui.painter().rect_filled(
                rect,
                CornerRadius::same(19),
                with_alpha(palette().surface_container, hover_t),
            );
        }

        let fg = lerp_color(palette().text_primary, palette().on_primary, active_t);
        let text_pos = Pos2::new(rect.left() + 18.0, rect.center().y);
        let nav_font = if active_t > 0.5 {
            font_semibold(13.5)
        } else {
            font_regular(13.5)
        };
        ui.painter()
            .text(text_pos, egui::Align2::LEFT_CENTER, label, nav_font, fg);
    }

    response
}

/// Draws a subtle warm divider line across available width.
pub fn soft_divider(ui: &mut Ui) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 1.0), Sense::hover());
    ui.painter().rect(
        rect,
        CornerRadius::ZERO,
        palette().outline_soft,
        Stroke::NONE,
        StrokeKind::Inside,
    );
}

/// Draws a vertically centered left/right split row with explicit minimum row height `min_height`.
pub fn split_row_centered(
    ui: &mut Ui,
    min_height: f32,
    add_left: impl FnOnce(&mut Ui),
    add_right: impl FnOnce(&mut Ui),
) {
    let row_w = ui.available_width();
    ui.allocate_ui_with_layout(
        Vec2::new(row_w, min_height),
        egui::Layout::left_to_right(Align::Center),
        |ui| {
            add_left(ui);
            ui.with_layout(egui::Layout::right_to_left(Align::Center), add_right);
        },
    );
}

/// Draws a right-aligned row helper (`left` content on left, `right` content on right).
pub fn split_row(ui: &mut Ui, add_left: impl FnOnce(&mut Ui), add_right: impl FnOnce(&mut Ui)) {
    split_row_centered(ui, 24.0, add_left, add_right);
}

/// State passed into [`draw_radial_enrollment_ring`].
pub struct RadialRingState {
    pub morph_t: f32,
    pub display_progress: f32,
    pub active_pose: Option<faceunlock_core::PoseTarget>,
    pub blink_stage: bool,
    pub awaiting_glasses_removal: bool,
    pub glasses_clear_frames: usize,
    pub glasses_clear_required: usize,
    pub time_secs: f64,
}

fn ease_out_cubic(t: f32) -> f32 {
    let u = 1.0 - t.clamp(0.0, 1.0);
    1.0 - u * u * u
}

fn with_alpha(col: Color32, alpha: f32) -> Color32 {
    let a = (col.a() as f32 * alpha.clamp(0.0, 1.0)).round() as u8;
    Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), a)
}

fn draw_arc(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    start_rad: f32,
    sweep_rad: f32,
    width: f32,
    color: Color32,
) {
    let sweep = sweep_rad.clamp(0.0, std::f32::consts::TAU);
    if sweep <= 0.001 || color.a() == 0 {
        return;
    }
    if sweep >= std::f32::consts::TAU - 0.005 {
        painter.circle_stroke(center, radius, Stroke::new(width, color));
        return;
    }

    let steps = ((sweep / std::f32::consts::TAU) * 96.0).ceil().max(8.0) as usize;
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let a = start_rad + sweep * t;
        pts.push(center + Vec2::new(a.cos(), a.sin()) * radius);
    }
    painter.add(egui::Shape::line(pts.clone(), Stroke::new(width, color)));
    // Rounded end caps
    let cap_r = width * 0.5;
    if let Some(&first) = pts.first() {
        painter.circle_filled(first, cap_r, color);
    }
    if let Some(&last) = pts.last() {
        painter.circle_filled(last, cap_r, color);
    }
}

/// Draws the square-to-circle enrollment frame overlay with a crisp clockwise circular
/// progress ring hugging the circle.
pub fn draw_radial_enrollment_ring(
    painter: &egui::Painter,
    aperture_rect: egui::Rect,
    aperture_radius: f32,
    corner_radius: u8,
    state: &RadialRingState,
) {
    use faceunlock_core::PoseTarget;

    let center = aperture_rect.center();
    let morph = state.morph_t.clamp(0.0, 1.0);
    let ring_r = aperture_radius + 5.0;
    let track_w = 5.0;
    let top_rad = -std::f32::consts::FRAC_PI_2;

    // 1. Crisp frame border while in rounded-square framing mode (fades out as circle ring takes over)
    let square_alpha = (1.0 - (morph - 0.35).max(0.0) / 0.55).clamp(0.0, 1.0);
    if square_alpha > 0.02 {
        painter.rect_stroke(
            aperture_rect.expand(1.0),
            CornerRadius::same(corner_radius),
            Stroke::new(2.0, with_alpha(palette().outline_variant, square_alpha)),
            egui::StrokeKind::Outside,
        );
    }

    // 3. Smooth circular progress ring tightly hugging the circle perimeter (fades in as morph -> 1)
    let ring_alpha = ((morph - 0.35) / 0.65).clamp(0.0, 1.0);
    if ring_alpha <= 0.01 {
        return;
    }

    // Light background track
    painter.circle_stroke(
        center,
        ring_r,
        Stroke::new(
            track_w,
            with_alpha(palette().outline_variant, ring_alpha * 0.75),
        ),
    );

    if state.awaiting_glasses_removal {
        if state.glasses_clear_frames > 0 {
            let denom = state.glasses_clear_required.max(1) as f32;
            let frac = (state.glasses_clear_frames as f32 / denom).clamp(0.0, 1.0);
            draw_arc(
                painter,
                center,
                ring_r,
                top_rad,
                frac * std::f32::consts::TAU,
                track_w,
                with_alpha(palette().gold_highlight, ring_alpha),
            );
        } else {
            let orbit = (state.time_secs as f32 * 2.5) % std::f32::consts::TAU;
            draw_arc(
                painter,
                center,
                ring_r,
                top_rad + orbit,
                72.0_f32.to_radians(),
                track_w,
                with_alpha(palette().gold_highlight, ring_alpha),
            );
        }
    } else if state.blink_stage {
        let orbit = (state.time_secs as f32 * 2.9) % std::f32::consts::TAU;
        draw_arc(
            painter,
            center,
            ring_r,
            top_rad + orbit,
            72.0_f32.to_radians(),
            track_w,
            with_alpha(palette().gold_highlight, ring_alpha),
        );
    } else {
        draw_arc(
            painter,
            center,
            ring_r,
            top_rad,
            state.display_progress.clamp(0.0, 1.0) * std::f32::consts::TAU,
            track_w,
            with_alpha(palette().emerald_dot, ring_alpha),
        );

        // Directional cue label outside the ring when turning head
        if let Some(target) = state.active_pose {
            let dir_info = match target {
                PoseTarget::Center => None,
                PoseTarget::Up => Some((
                    -90.0_f32,
                    Pos2::new(center.x, center.y - ring_r - 18.0),
                    "Look Up",
                )),
                PoseTarget::Down => Some((
                    90.0_f32,
                    Pos2::new(center.x, center.y + ring_r + 18.0),
                    "Look Down",
                )),
                PoseTarget::Left => Some((
                    180.0_f32,
                    Pos2::new(center.x - ring_r - 34.0, center.y),
                    "Left",
                )),
                PoseTarget::Right => Some((
                    0.0_f32,
                    Pos2::new(center.x + ring_r + 36.0, center.y),
                    "Right",
                )),
            };

            if let Some((center_deg, label_pos, text)) = dir_info {
                let pulse = 0.50 + 0.50 * ((state.time_secs as f32 * 4.5).sin() * 0.5 + 0.5);
                let span_deg = 48.0;
                draw_arc(
                    painter,
                    center,
                    ring_r + 6.5,
                    (center_deg - span_deg * 0.5).to_radians(),
                    span_deg.to_radians(),
                    2.8,
                    with_alpha(palette().gold_highlight, ring_alpha * pulse),
                );
                painter.text(
                    label_pos,
                    egui::Align2::CENTER_CENTER,
                    text,
                    font_semibold(12.0),
                    with_alpha(palette().primary_dark, ring_alpha),
                );
            }
        }
    }
}

/// Draws the smooth shrinking-to-spinner loading ring while face data is being saved via Polkit,
/// bridging the 104px enrollment circle seamlessly into the 33px "Face added" confirmation circle.
pub fn draw_saving_ring(
    painter: &egui::Painter,
    center: Pos2,
    start_radius: f32,
    target_radius: f32,
    elapsed_secs: f32,
) {
    let shrink_t = ease_out_cubic((elapsed_secs / 0.28).clamp(0.0, 1.0));
    let radius = start_radius + (target_radius - start_radius) * shrink_t;
    let stroke_w = 5.0 + (3.4 - 5.0) * shrink_t;

    // Soft emerald fill fades in once settled at target radius
    painter.circle_filled(
        center,
        radius,
        with_alpha(palette().emerald_tint, shrink_t * 0.35),
    );
    // Subtle circular track
    painter.circle_stroke(
        center,
        radius,
        Stroke::new(stroke_w, with_alpha(palette().outline_variant, 0.75)),
    );

    // Smoothly transition from full completed circle (360°) into an orbiting 110° loading arc
    let sweep_deg = 360.0 - 250.0 * shrink_t;
    let spin_rad = -std::f32::consts::FRAC_PI_2 + elapsed_secs * 3.6;
    draw_arc(
        painter,
        center,
        radius,
        spin_rad,
        sweep_deg.to_radians(),
        stroke_w,
        palette().emerald_dot,
    );
}

/// Draws the animated circular checkmark confirmation icon (circle sweeps 360°, then checkmark
/// strokes in smoothly) matching the post-enrollment confirmation screen.
pub fn draw_animated_checkmark(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    elapsed_secs: f32,
) {
    let circle_t = ease_out_cubic((elapsed_secs / 0.36).clamp(0.0, 1.0));
    let check_t = ease_out_cubic(((elapsed_secs - 0.22) / 0.30).clamp(0.0, 1.0));
    let stroke_w = 3.4;

    // Gentle soft emerald tint fill fading in
    let fill_alpha = circle_t * 0.55;
    painter.circle_filled(
        center,
        radius,
        with_alpha(palette().emerald_tint, fill_alpha),
    );

    // Animated circular outline sweeping clockwise from 12 o'clock
    draw_arc(
        painter,
        center,
        radius,
        -std::f32::consts::FRAC_PI_2,
        circle_t * std::f32::consts::TAU,
        stroke_w,
        palette().emerald_dot,
    );

    if check_t <= 0.001 {
        return;
    }

    // Two-segment checkmark polyline: p0 (left) -> p1 (bottom vertex) -> p2 (top-right)
    let p0 = center + Vec2::new(-radius * 0.42, radius * 0.02);
    let p1 = center + Vec2::new(-radius * 0.11, radius * 0.33);
    let p2 = center + Vec2::new(radius * 0.44, -radius * 0.27);

    let len1 = p0.distance(p1);
    let len2 = p1.distance(p2);
    let total = len1 + len2;
    let drawn = check_t * total;

    let stroke = Stroke::new(stroke_w, palette().emerald_dot);
    let cap_r = stroke_w * 0.5;
    painter.circle_filled(p0, cap_r, palette().emerald_dot);

    if drawn <= len1 {
        let f = (drawn / len1).clamp(0.0, 1.0);
        let end = p0 + (p1 - p0) * f;
        painter.line_segment([p0, end], stroke);
        painter.circle_filled(end, cap_r, palette().emerald_dot);
    } else {
        painter.line_segment([p0, p1], stroke);
        painter.circle_filled(p1, cap_r, palette().emerald_dot);
        let f = ((drawn - len1) / len2).clamp(0.0, 1.0);
        let end = p1 + (p2 - p1) * f;
        painter.line_segment([p1, end], stroke);
        painter.circle_filled(end, cap_r, palette().emerald_dot);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundled_google_sans_woff2_assets_decompress_to_valid_ttf() {
        for bytes in [GOOGLE_SANS_REGULAR_WOFF2, GOOGLE_SANS_SEMIBOLD_WOFF2] {
            let ttf = wuff::decompress_woff2(bytes).expect("valid embedded WOFF2 font");
            assert!(ttf.len() > 10_000, "decompressed font unexpectedly small");
            let sig = &ttf[..4];
            assert!(
                sig == [0x00, 0x01, 0x00, 0x00] || sig == b"OTTO" || sig == b"true",
                "unexpected SFNT header: {sig:?}"
            );
        }
    }

    #[test]
    fn bundled_app_icon_decodes_to_rgba() {
        let (rgba, w, h) = decode_app_icon_rgba().expect("valid embedded Designs/Icon.png");
        assert_eq!(w, 512);
        assert_eq!(h, 512);
        assert_eq!(rgba.len(), (w * h * 4) as usize);
    }
}
