//! HeavenJo Native Rust Desktop Studio (`HeavenJo.exe`).
//! Industrial UE5 / NVIDIA Isaac Sim matte-charcoal layout with 1:1 HiDPI 4x MSAA MuJoCo viewport,
//! adaptive XML import, full MAVLink UDP :14540 server, and WSL2 PX4 SITL TCP :4560 lockstep bridge.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod i18n;

use std::collections::VecDeque;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use eframe::egui;
use egui::{
    Align2, Color32, ColorImage, FontFamily, FontId, Id, Margin, Order, Pos2, Rect, RichText, Rounding, Sense, Stroke,
    TextStyle, TextureHandle, TextureOptions, Vec2,
};
use std::ops::RangeInclusive;
use egui_plot::{uniform_grid_spacer, GridInput, GridMark, Line, Plot, PlotPoints};

use heavenjo_core::frames::{ned_to_mujoco_pos, GRAVITY};
use heavenjo_core::{
    AirframeSpec, ControlMode, FlightFsm, OwnedWslPx4Process, PX4HilBridge, Quad6DoF, QuadState,
    SoftPX4Controller, VirtualPX4Server, MAX_ROTORS,
};
use heavenjo_sim::composer::{detect_xml_kind, XmlKind};
use heavenjo_sim::MujocoSim;
use i18n::Lang;

// ==================== Embedded Application Icon (`assets/icons/heavenjo.ico`) ====================
const APP_ICO_BYTES: &[u8] = include_bytes!("../../../assets/icons/heavenjo.ico");

/// Extract a PNG-encoded RGBA frame from an ICO buffer (picks exact `preferred_size`,
/// falling back to the largest embedded PNG frame).
fn decode_ico_png_rgba(ico: &[u8], preferred_size: u32) -> Option<(u32, u32, Vec<u8>)> {
    if ico.len() < 6 {
        return None;
    }
    let count = u16::from_le_bytes([ico[4], ico[5]]) as usize;
    let mut best: Option<(u32, &[u8])> = None;
    for i in 0..count {
        let base = 6 + i * 16;
        if base + 16 > ico.len() {
            break;
        }
        let w = if ico[base] == 0 { 256 } else { ico[base] as u32 };
        let sz = u32::from_le_bytes([ico[base + 8], ico[base + 9], ico[base + 10], ico[base + 11]]) as usize;
        let off = u32::from_le_bytes([ico[base + 12], ico[base + 13], ico[base + 14], ico[base + 15]]) as usize;
        if off + sz > ico.len() || sz < 8 {
            continue;
        }
        let slice = &ico[off..off + sz];
        if &slice[..8] != b"\x89PNG\r\n\x1a\n" {
            continue;
        }
        if w == preferred_size {
            best = Some((w, slice));
            break;
        }
        if best.map_or(true, |(bw, _)| w > bw) {
            best = Some((w, slice));
        }
    }
    let (_, png_slice) = best?;
    let img = image::load_from_memory_with_format(png_slice, image::ImageFormat::Png).ok()?.to_rgba8();
    let (w, h) = img.dimensions();
    Some((w, h, img.into_raw()))
}

fn load_window_icon() -> Option<egui::IconData> {
    let (width, height, rgba) = decode_ico_png_rgba(APP_ICO_BYTES, 256)?;
    Some(egui::IconData { rgba, width, height })
}

// ==================== UE5 / NVIDIA Isaac Sim Neutral Matte Charcoal Tokens ====================
const C_BG_DEEP: Color32 = Color32::from_rgb(21, 21, 21); // #151515
const C_BAR_BG: Color32 = Color32::from_rgb(29, 29, 29); // #1D1D1D
const C_PANEL_BG: Color32 = Color32::from_rgb(30, 30, 30); // #1E1E1E
const C_TAB_OFF: Color32 = Color32::from_rgb(24, 24, 24); // #181818
const C_SEC_HDR: Color32 = Color32::from_rgb(38, 38, 38); // #262626
const C_INPUT_BG: Color32 = Color32::from_rgb(18, 18, 18); // #121212
const C_TROUGH: Color32 = Color32::from_rgb(11, 11, 11); // #0B0B0B
const C_BTN_BG: Color32 = Color32::from_rgb(41, 41, 41); // #292929
const C_BTN_HOV: Color32 = Color32::from_rgb(54, 54, 54); // #363636
const C_BORDER: Color32 = Color32::from_rgb(48, 48, 48); // #303030
const C_BORDER_HI: Color32 = Color32::from_rgb(62, 62, 62); // #3E3E3E
const C_TEXT: Color32 = Color32::from_rgb(226, 226, 226); // #E2E2E2
const C_TEXT_HI: Color32 = Color32::from_rgb(246, 246, 246); // #F6F6F6
const C_MUTED: Color32 = Color32::from_rgb(154, 154, 154); // #9A9A9A
const C_ACCENT: Color32 = Color32::from_rgb(47, 124, 246); // #2F7CF6 UE5 Steel Blue
const C_OK: Color32 = Color32::from_rgb(63, 185, 80); // #3FB950
const C_WARN: Color32 = Color32::from_rgb(245, 158, 11); // #F59E0B
const C_MAV: Color32 = Color32::from_rgb(167, 139, 250); // #A78BFA
const C_ERR: Color32 = Color32::from_rgb(248, 81, 73); // #F85149

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendMode {
    ManualSoftPx4,
    MavlinkSoftPx4,
    Wsl2Px4Sitl,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CameraMode {
    Follow,
    Orbit,
    Overview,
    Chase,
    Fpv,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InspectorTab {
    CtrlVision,
    PlotsRotors,
}

fn depth_to_color_image(depth_m: &[f32], w: usize, h: usize, min_m: f32, max_m: f32) -> ColorImage {
    let mut pixels = Vec::with_capacity(w * h);
    let span = (max_m - min_m).max(1e-3);
    for &d in depth_m {
        let norm = ((d - min_m) / span).clamp(0.0, 1.0);
        let t = 1.0 - norm.powf(0.72);
        let r = (1.5 - (2.0 * t - 1.5).abs()).clamp(0.0, 1.0);
        let g = (1.5 - (2.0 * t - 1.0).abs()).clamp(0.0, 1.0);
        let b = (1.5 - (2.0 * t - 0.5).abs()).clamp(0.0, 1.0);
        pixels.push(Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8));
    }
    ColorImage { size: [w, h], pixels }
}

fn rgb_to_color_image(rgb: &[u8], w: usize, h: usize) -> ColorImage {
    ColorImage::from_rgb([w, h], rgb)
}

/// Choose a standard 1-2-5 "nice" tick step so plots always show readable non-zero labels at any scale
/// (avoiding `log_grid_spacer(10)` gaps where e.g. `[-0.057, +0.057]` only labels `0`).
fn nice_125_step(span: f64, target_ticks: f64) -> f64 {
    if !span.is_finite() || span <= 1e-12 {
        return 1.0;
    }
    let raw = span / target_ticks.max(1.0);
    let exp = raw.log10().floor();
    let mag = 10.0_f64.powf(exp);
    let norm = raw / mag;
    let nice = if norm <= 1.25 {
        1.0
    } else if norm <= 2.5 {
        2.0
    } else if norm <= 5.5 {
        5.0
    } else {
        10.0
    };
    nice * mag
}

fn nice_125_y_grid_spacer(input: GridInput) -> [f64; 3] {
    let span = (input.bounds.1 - input.bounds.0).abs();
    let major = nice_125_step(span, 4.0);
    [major * 2.0, major, major * 0.5]
}

fn nice_125_x_grid_spacer(input: GridInput) -> [f64; 3] {
    let span = (input.bounds.1 - input.bounds.0).abs();
    let major = nice_125_step(span, 3.5);
    [major * 2.0, major, major * 0.5]
}

/// Compute exact decimal places needed for `step` so half-steps like `2.5` or `0.025` never round to `2` or `0.03`.
fn exact_step_decimals(step: f64) -> usize {
    if !step.is_finite() || step <= 0.0 {
        return 0;
    }
    let mut dec = (-step.log10().floor()).max(0.0) as usize;
    while dec < 6 {
        let scaled = step * 10.0_f64.powi(dec as i32);
        if (scaled - scaled.round()).abs() <= 1e-6 {
            break;
        }
        dec += 1;
    }
    dec
}

/// Format an angle tick in degrees with zero clutter:
/// - Values numerically equal to zero always render as `"0°"` (never `"-0°"` or `"0.00000000000000"`).
/// - Very small non-zero scales use compact scientific notation (`"2.0e-4°"`).
/// - Normal scales match the grid step exactly without rounding drift (`"10°"`, `"0.05°"`, `"0.025°"`).
fn format_angle_deg_tick(mark: GridMark, range: &RangeInclusive<f64>) -> String {
    let step = mark.step_size.abs();
    let span = (range.end() - range.start()).abs();
    let zero_tol = (step * 1e-6).max(span * 1e-9).max(1e-12);
    if mark.value.abs() <= zero_tol {
        return "0°".to_string();
    }
    if step < 1e-3 || (span > 0.0 && span < 5e-3) {
        format!("{:.1e}°", mark.value)
    } else {
        let dec = exact_step_decimals(step).min(3);
        format!("{:.*}°", dec, mark.value)
    }
}

/// Format a position/altitude tick in meters cleanly (`"0m"`, `"1.5m"`, `"0.25m"`).
fn format_meters_tick(mark: GridMark, range: &RangeInclusive<f64>) -> String {
    let step = mark.step_size.abs();
    let span = (range.end() - range.start()).abs();
    let zero_tol = (step * 1e-6).max(span * 1e-9).max(1e-12);
    if mark.value.abs() <= zero_tol {
        return "0m".to_string();
    }
    if step < 1e-3 || (span > 0.0 && span < 5e-3) {
        format!("{:.1e}m", mark.value)
    } else {
        let dec = exact_step_decimals(step).min(3);
        format!("{:.*}m", dec, mark.value)
    }
}

/// Format time axis ticks cleanly in seconds (`"0s"`, `"2.5s"`, `"5s"`, `"10s"`).
fn format_time_s_tick(mark: GridMark, _range: &RangeInclusive<f64>) -> String {
    let step = mark.step_size.abs();
    if mark.value.abs() < 1e-9 {
        "0s".to_string()
    } else {
        let dec = exact_step_decimals(step).min(2);
        format!("{:.*}s", dec, mark.value)
    }
}

/// Format a live/hover angle readout in degrees without mutating underlying telemetry.
fn format_angle_deg_value(val: f64) -> String {
    if !val.is_finite() || val.abs() < 1e-12 {
        "0.0°".to_string()
    } else if val.abs() < 1e-2 {
        format!("{val:+.1e}°")
    } else if val.abs() < 10.0 {
        format!("{val:+.2}°")
    } else {
        format!("{val:+.1}°")
    }
}

/// Compute clean auto-fit Y bounds `(y_min, y_max)` for the Attitude RPY (°) plot
/// directly from unmodified raw telemetry buffers:
/// - All-zero or pure floating-point noise (`max_abs < 1e-9°`): returns `(-1.0, 1.0)` so 0° sits centered
///   with readable ticks instead of amplifying `1e-14°` numerical noise.
/// - Small real variations (`1e-9° <= max_abs < 0.5°`): symmetric padded bounds `±(max_abs * 1.15)` so
///   real small-amplitude ripples remain clearly readable at their true magnitude.
/// - Normal angles (`max_abs >= 0.5°`): padded bounds covering `[min_v, max_v]` and `0.0`.
fn compute_rpy_y_bounds(rpy_buf: &[VecDeque<f64>; 3]) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut max_abs = 0.0_f64;
    for ch in rpy_buf {
        for &v in ch {
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                max_abs = max_abs.max(v.abs());
            }
        }
    }
    if !min_v.is_finite() || max_abs < 1e-9 {
        (-1.0, 1.0)
    } else if max_abs < 0.5 {
        let half = max_abs * 1.15;
        (-half, half)
    } else {
        let lo = min_v.min(0.0);
        let hi = max_v.max(0.0);
        let pad = ((hi - lo) * 0.12).max(0.25);
        (lo - pad, hi + pad)
    }
}

/// Compute clean auto-fit Y bounds `(y_min, y_max)` for the Position NED & AGL (m) plot.
fn compute_pos_y_bounds(pos_buf: &[VecDeque<f64>; 3]) -> (f64, f64) {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for ch in pos_buf {
        for &v in ch {
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
    }
    if !min_v.is_finite() {
        (-0.5, 1.5)
    } else if (max_v - min_v) < 0.1 {
        let mid = 0.5 * (min_v + max_v);
        (mid - 0.5, mid + 0.5)
    } else {
        let pad = ((max_v - min_v) * 0.12).max(0.1);
        (min_v - pad, max_v + pad)
    }
}

fn render_inline_legend_row(ui: &mut egui::Ui, items: &[(&str, Color32, String)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 10.0;
        for (name, col, val_txt) in items {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), Sense::hover());
                ui.painter().circle_filled(r.center(), 3.5, *col);
                ui.label(RichText::new(*name).size(12.0).color(C_TEXT));
                ui.label(RichText::new(val_txt).monospace().size(11.5).color(C_MUTED));
            });
        }
    });
}

/// Format a manual setpoint text value with at least `min_dec` decimal places while
/// losslessly preserving finer user-entered precision (e.g. `0.05`, `0.005`) across blur,
/// display, and recommit cycles.
fn format_setpoint_text(val: f64, min_dec: usize) -> String {
    let v = if !val.is_finite() || val.abs() < 1e-12 {
        0.0
    } else {
        val
    };
    let base = format!("{:.*}", min_dec, v);
    if let Ok(reparsed) = base.parse::<f64>() {
        if (reparsed - v).abs() <= 1e-9 {
            return base;
        }
    }
    let mut s = format!("{:.6}", v);
    while s.contains('.') && s.ends_with('0') {
        let frac_len = s.split('.').nth(1).map(|f| f.len()).unwrap_or(0);
        if frac_len <= min_dec {
            break;
        }
        s.pop();
    }
    if s.ends_with('.') {
        s.pop();
    }
    s
}

/// Parse, clamp, and canonically reformat a manual setpoint field on blur / Enter commit.
fn commit_setpoint_text(val: &mut f64, text: &mut String, lo: f64, hi: f64, min_dec: usize) {
    if let Ok(parsed) = text.trim().parse::<f64>() {
        if parsed.is_finite() {
            *val = parsed.clamp(lo, hi);
        }
    }
    *text = format_setpoint_text(*val, min_dec);
}

fn flat_button(ui: &mut egui::Ui, text: &str, active: bool) -> egui::Response {
    let fill = if active { C_ACCENT } else { C_BTN_BG };
    let stroke_col = if active { Color32::from_rgb(70, 142, 255) } else { C_BORDER_HI };
    let txt_col = if active { Color32::WHITE } else { C_TEXT };
    ui.add(
        egui::Button::new(RichText::new(text).size(13.5).color(txt_col))
            .fill(fill)
            .stroke(Stroke::new(1.0_f32, stroke_col))
            .rounding(Rounding::same(2.0))
            .min_size(Vec2::new(0.0, 26.0)),
    )
}

fn section_header(
    ui: &mut egui::Ui,
    open: &mut bool,
    title: &str,
    right_slot: impl FnOnce(&mut egui::Ui),
) {
    let w = ui.available_width().max(120.0);
    let frame = egui::Frame::none()
        .fill(C_SEC_HDR)
        .stroke(Stroke::new(1.0_f32, C_BORDER))
        .inner_margin(Margin::symmetric(10.0, 6.0));
    frame.show(ui, |ui| {
        ui.set_width((w - 20.0).max(100.0));
        ui.horizontal(|ui| {
            let arrow = if *open { "▾" } else { "▸" };
            let lbl = RichText::new(format!("{arrow}  {title}")).size(14.0).strong().color(C_TEXT_HI);
            if ui
                .add(egui::Label::new(lbl).selectable(false).sense(Sense::click()))
                .on_hover_cursor(egui::CursorIcon::PointingHand)
                .clicked()
            {
                *open = !*open;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right_slot);
        });
    });
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LogLevel {
    Info,
    Ok,
    Warn,
    Err,
}

#[derive(Debug, Clone)]
struct LogEntry {
    level: LogLevel,
    text: String,
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' {
            if chars.peek() == Some(&'[') {
                chars.next();
                for ch in chars.by_ref() {
                    if ch.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
        } else if c != '\r' {
            out.push(c);
        }
    }
    out
}

fn push_log(logs: &Arc<Mutex<VecDeque<LogEntry>>>, level: LogLevel, text: impl Into<String>) {
    let clean = strip_ansi(&text.into()).trim().to_string();
    if clean.is_empty() {
        return;
    }
    if let Ok(mut q) = logs.lock() {
        if q.len() >= 180 {
            q.pop_front();
        }
        q.push_back(LogEntry { level, text: clean });
    }
}

fn classify_px4_line(raw: &str) -> Option<(LogLevel, String)> {
    let s = strip_ansi(raw).trim().to_string();
    if s.is_empty()
        || s.contains("Too many subscriptions")
        || s.starts_with('|')
        || s.starts_with('\\')
        || s.starts_with("______")
        || s.contains("selected parameter")
        || s.contains("BSON document")
        || s.contains("importing from")
        || s.contains("dataman")
        || s.contains("LED: open")
        || s.contains("VTE for static")
        || s.contains("uxrce_dds")
        || s.contains("logger")
        || s.contains("MAVLink only on localhost")
    {
        return None;
    }
    if s.contains("Ready for takeoff") || s.contains("Armed by") || s.contains("Takeoff detected") || s.contains("Simulator connected") || s.contains("home set") {
        Some((LogLevel::Ok, s))
    } else if s.starts_with("ERROR") || s.contains("Fail") && s.contains("ERROR") || s.contains("poll timeout") || s.contains("not built") {
        Some((LogLevel::Err, s))
    } else if s.starts_with("WARN") || s.contains("Preflight Fail") {
        Some((LogLevel::Warn, s))
    } else if s.starts_with("[HeavenJo]") || s.contains("px4 starting") || s.contains("Startup script") || s.contains("partner IP") || s.contains("Landing detected") || s.contains("Disarmed") {
        Some((LogLevel::Info, s))
    } else {
        None
    }
}

fn short_name(s: &str) -> String {
    Path::new(s)
        .file_name()
        .map(|n| n.to_string_lossy().to_string())
        .unwrap_or_else(|| s.to_string())
}

fn find_demo_script() -> Option<PathBuf> {
    let mut cands = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join("examples").join("02_mavlink_offboard_demo.py"));
            cands.push(dir.join("..").join("..").join("examples").join("02_mavlink_offboard_demo.py"));
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    cands.push(cwd.join("examples").join("02_mavlink_offboard_demo.py"));
    cands.push(cwd.join("..").join("examples").join("02_mavlink_offboard_demo.py"));
    cands.push(PathBuf::from(r"D:\phd\2026\HeavenJo\examples\02_mavlink_offboard_demo.py"));
    cands.into_iter().find(|p| p.exists())
}

fn find_python_exe() -> String {
    for cand in [
        r"D:\ProgramData\anaconda3\envs_dir\drones\python.exe",
        r"C:\ProgramData\anaconda3\envs\drones\python.exe",
    ] {
        if Path::new(cand).exists() {
            return cand.to_string();
        }
    }
    "python".to_string()
}

struct SitlShared {
    quad_state: QuadState,
    connected: bool,
    peer_label: String,
    rx_count: u64,
    last_armed: bool,
    rt_ratio: f64,
    running: bool,
    speed_mult: usize,
    stop: bool,
    reset_spec: Option<AirframeSpec>,
    pending_collision: Option<([f64; 3], f64)>,
}

struct HeavenJoApp {
    lang: Lang,
    airframe: String,
    scene: String,
    spec: AirframeSpec,
    quad: Quad6DoF,
    ctrl: SoftPX4Controller,
    mj: Arc<Mutex<Option<MujocoSim>>>,

    // Networking & external processes
    backend_mode: BackendMode,
    mav_server: VirtualPX4Server,
    sitl_shared: Option<Arc<Mutex<SitlShared>>>,
    sitl_thread: Option<JoinHandle<()>>,
    wsl_proc: Option<OwnedWslPx4Process>,
    wsl_path: String,
    wsl_probe_msg: Arc<Mutex<String>>,
    wsl_probing: Arc<Mutex<bool>>,
    demo_child: Option<Child>,
    demo_last_line: Arc<Mutex<String>>,
    app_logs: Arc<Mutex<VecDeque<LogEntry>>>,
    status_msg: String,
    profile_editor: Option<String>,

    // Flight control state
    running: bool,
    speed_mult: usize,
    control_mode: ControlMode,
    sp: [f64; 4],
    sp_text: [String; 4], // Editable text buffers (normal I-beam cursor, zero double-arrow DragValue!)
    manual_landing: bool,
    crash_physics: bool,
    show_collision: bool,
    last_hit_name: String,

    // UE5 / Isaac Sim Single-Right Inspector state
    show_inspector: bool,
    inspector_width: f32,
    inspector_tab: InspectorTab,
    sec_ctrl: bool,
    sec_vision: bool,
    sec_motors: bool,
    sec_state: bool,
    show_vision: bool,

    // Camera state
    cam_mode: CameraMode,
    lookat: [f64; 3],
    cam_dist: f64,
    cam_az: f64,
    cam_el: f64,
    chase_lookat: [f64; 3],
    chase_yaw: f64,

    // GPU textures
    brand_tex: Option<TextureHandle>,
    vp_tex: Option<TextureHandle>,
    fpv_tex: Option<TextureHandle>,
    depth_tex: Option<TextureHandle>,
    last_vision_t: Instant,
    last_vp_res: (usize, usize),

    // Timing & FPS
    last_wall: Instant,
    phys_accum: f64,
    fps_ema: f64,

    // Telemetry ring buffers
    t_buf: VecDeque<f64>,
    pos_buf: [VecDeque<f64>; 3],
    rpy_buf: [VecDeque<f64>; 3],
    last_plot_t: Instant,
    last_mav_cmd: (ControlMode, [f64; 5], bool),
}

impl HeavenJoApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        Self::setup_fonts_and_style(&cc.egui_ctx);

        let airframe = "x500".to_string();
        let scene = "slalom_tilted_gap".to_string();
        let spec = AirframeSpec::x500();
        let mut quad = Quad6DoF::new(spec.clone());
        let mut ctrl = SoftPX4Controller::new(&spec);
        // Realistic default: spawn resting on ground (DISARMED standby)
        quad.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
        ctrl.reset(0.0);

        let (mj_opt, status_msg) = match MujocoSim::load(&scene, &airframe) {
            Ok(mut sim) => {
                sim.sync_pose_ned(quad.state.pos_ned, quad.state.quat_frd_to_ned);
                (Some(sim), format!("{} ({}) · {}", spec.name, spec.px4_airframe_id, scene))
            }
            Err(e) => (None, format!("MuJoCo load error: {e}")),
        };

        let app_logs = Arc::new(Mutex::new(VecDeque::with_capacity(180)));
        push_log(
            &app_logs,
            if mj_opt.is_some() { LogLevel::Ok } else { LogLevel::Err },
            format!("[Studio] {status_msg}"),
        );

        let brand_tex = decode_ico_png_rgba(APP_ICO_BYTES, 64).map(|(w, h, rgba)| {
            let img = ColorImage::from_rgba_unmultiplied([w as usize, h as usize], &rgba);
            cc.egui_ctx
                .load_texture("heavenjo_brand_icon", img, TextureOptions::LINEAR)
        });

        let now = Instant::now();
        let init_mj = ned_to_mujoco_pos(quad.state.pos_ned);
        let init_sp = [1.0, 0.0, -1.5, 0.0];
        let mut app = Self {
            lang: Lang::Zh,
            airframe,
            scene,
            spec,
            quad,
            ctrl,
            mj: Arc::new(Mutex::new(mj_opt)),
            backend_mode: BackendMode::ManualSoftPx4,
            mav_server: VirtualPX4Server::new(14540, 14580),
            sitl_shared: None,
            sitl_thread: None,
            wsl_proc: None,
            wsl_path: "~/PX4-Autopilot".to_string(),
            wsl_probe_msg: Arc::new(Mutex::new(String::new())),
            wsl_probing: Arc::new(Mutex::new(false)),
            demo_child: None,
            demo_last_line: Arc::new(Mutex::new(String::new())),
            app_logs,
            status_msg,
            profile_editor: None,
            running: true,
            speed_mult: 1,
            control_mode: ControlMode::Position,
            sp: init_sp,
            sp_text: [String::new(), String::new(), String::new(), String::new()],
            manual_landing: false,
            crash_physics: true,
            show_collision: false,
            last_hit_name: String::new(),
            show_inspector: true,
            inspector_width: 356.0,
            inspector_tab: InspectorTab::CtrlVision,
            sec_ctrl: true,
            sec_vision: true,
            sec_motors: true,
            sec_state: true,
            show_vision: true,
            cam_mode: CameraMode::Follow,
            lookat: [init_mj[0], init_mj[1], init_mj[2] + 0.4],
            cam_dist: 6.2,
            cam_az: 148.0,
            cam_el: -22.0,
            chase_lookat: [init_mj[0], init_mj[1], init_mj[2] + 0.18],
            chase_yaw: 0.0,
            brand_tex,
            vp_tex: None,
            fpv_tex: None,
            depth_tex: None,
            last_vision_t: now,
            last_vp_res: (1280, 720),
            last_wall: now,
            phys_accum: 0.0,
            fps_ema: 60.0,
            t_buf: VecDeque::with_capacity(300),
            pos_buf: [
                VecDeque::with_capacity(300),
                VecDeque::with_capacity(300),
                VecDeque::with_capacity(300),
            ],
            rpy_buf: [
                VecDeque::with_capacity(300),
                VecDeque::with_capacity(300),
                VecDeque::with_capacity(300),
            ],
            last_plot_t: now,
            last_mav_cmd: (ControlMode::Motor, [0.0; 5], false),
        };
        app.sync_sp_texts();
        app
    }

    fn setup_fonts_and_style(ctx: &egui::Context) {
        // Load native Windows Microsoft YaHei font for crisp CJK rendering
        let mut fonts = egui::FontDefinitions::default();
        let font_candidates = [
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\msyh.ttf",
            r"C:\Windows\Fonts\simhei.ttf",
            r"C:\Windows\Fonts\simsun.ttc",
        ];
        for path in font_candidates {
            if let Ok(bytes) = std::fs::read(path) {
                fonts.font_data.insert("cjk".to_owned(), egui::FontData::from_owned(bytes));
                fonts
                    .families
                    .entry(FontFamily::Proportional)
                    .or_default()
                    .insert(0, "cjk".to_owned());
                fonts
                    .families
                    .entry(FontFamily::Monospace)
                    .or_default()
                    .push("cjk".to_owned());
                break;
            }
        }
        ctx.set_fonts(fonts);

        // Comfortable, readable UE5 / NVIDIA Isaac Sim typography & neutral matte charcoal visuals
        let mut style = (*ctx.style()).clone();
        // Disable I-beam text-selection cursor on static UI labels (only TextEdit inputs show I-beam!)
        style.interaction.selectable_labels = false;
        style.text_styles.insert(TextStyle::Body, FontId::new(13.5, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Button, FontId::new(13.5, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Monospace, FontId::new(13.0, FontFamily::Monospace));
        style.text_styles.insert(TextStyle::Small, FontId::new(12.5, FontFamily::Proportional));
        style.text_styles.insert(TextStyle::Heading, FontId::new(15.5, FontFamily::Proportional));

        style.spacing.item_spacing = Vec2::new(8.0, 6.0);
        style.spacing.button_padding = Vec2::new(9.0, 4.0);
        style.spacing.interact_size = Vec2::new(40.0, 26.0);
        style.spacing.combo_height = 240.0;

        let mut v = egui::Visuals::dark();
        v.override_text_color = Some(C_TEXT);
        v.panel_fill = C_PANEL_BG;
        v.window_fill = C_PANEL_BG;
        v.faint_bg_color = C_SEC_HDR;
        v.extreme_bg_color = C_INPUT_BG;
        v.window_rounding = Rounding::same(2.0);
        v.menu_rounding = Rounding::same(2.0);
        v.window_stroke = Stroke::new(1.0_f32, C_BORDER_HI);

        v.widgets.noninteractive.bg_fill = C_PANEL_BG;
        v.widgets.noninteractive.weak_bg_fill = C_PANEL_BG;
        v.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, C_BORDER);
        v.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, C_TEXT);
        v.widgets.noninteractive.rounding = Rounding::same(2.0);

        v.widgets.inactive.bg_fill = C_BTN_BG;
        v.widgets.inactive.weak_bg_fill = C_BTN_BG;
        v.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, C_BORDER_HI);
        v.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, C_TEXT);
        v.widgets.inactive.rounding = Rounding::same(2.0);

        v.widgets.hovered.bg_fill = C_BTN_HOV;
        v.widgets.hovered.weak_bg_fill = C_BTN_HOV;
        v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(84, 84, 84));
        v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, C_TEXT_HI);
        v.widgets.hovered.rounding = Rounding::same(2.0);

        v.widgets.active.bg_fill = C_ACCENT;
        v.widgets.active.weak_bg_fill = C_ACCENT;
        v.widgets.active.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(84, 152, 255));
        v.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
        v.widgets.active.rounding = Rounding::same(2.0);

        v.widgets.open.bg_fill = C_SEC_HDR;
        v.widgets.open.weak_bg_fill = C_SEC_HDR;
        v.widgets.open.bg_stroke = Stroke::new(1.0_f32, C_ACCENT);
        v.widgets.open.fg_stroke = Stroke::new(1.0_f32, C_TEXT_HI);
        v.widgets.open.rounding = Rounding::same(2.0);

        v.selection.bg_fill = C_ACCENT;
        v.selection.stroke = Stroke::new(1.0_f32, Color32::WHITE);
        style.visuals = v;
        ctx.set_style(style);
    }

    fn sp_decimals(&self, idx: usize) -> usize {
        match self.control_mode {
            ControlMode::Position => if idx == 3 { 1 } else { 2 },
            ControlMode::Velocity => if idx == 3 { 1 } else { 2 },
            ControlMode::Attitude => 2,
            _ => if idx == 0 { 2 } else { 1 },
        }
    }

    fn sync_sp_texts(&mut self) {
        for i in 0..4 {
            let dec = self.sp_decimals(i);
            self.sp_text[i] = format_setpoint_text(self.sp[i], dec);
        }
    }

    fn reload_sim(&mut self) {
        self.spec = AirframeSpec::from_name(&self.airframe).unwrap_or_else(AirframeSpec::x500);
        self.quad = Quad6DoF::new(self.spec.clone());
        self.ctrl = SoftPX4Controller::new(&self.spec);
        self.mav_server.set_airframe_params(&self.spec);
        self.quad.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
        self.ctrl.reset(0.0);
        self.manual_landing = false;
        self.last_hit_name.clear();

        if self.backend_mode == BackendMode::MavlinkSoftPx4 {
            self.mav_server.armed = false;
            self.mav_server.fsm = FlightFsm::Disarmed;
        }

        if let Ok(mut guard) = self.mj.lock() {
            if let Some(ref mut old) = *guard {
                old.free_gl();
            }
            *guard = None;
            match MujocoSim::load(&self.scene, &self.airframe) {
                Ok(mut sim) => {
                    sim.sync_pose_ned(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned);
                    *guard = Some(sim);
                    self.status_msg = format!("{} · {}", short_name(&self.airframe), short_name(&self.scene));
                    push_log(&self.app_logs, LogLevel::Info, format!("[Reset] {}", self.status_msg));
                }
                Err(e) => {
                    self.status_msg = format!("Load error: {e}");
                    push_log(&self.app_logs, LogLevel::Err, format!("[Error] {e}"));
                }
            }
        }

        let pmj = ned_to_mujoco_pos(self.quad.state.pos_ned);
        self.lookat = [pmj[0], pmj[1], pmj[2] + 0.4];
        self.chase_lookat = [pmj[0], pmj[1], pmj[2] + 0.18];
        self.chase_yaw = 0.0;
        self.clear_plots();
        self.reset_setpoints_for_mode(self.control_mode);
        if self.backend_mode == BackendMode::Wsl2Px4Sitl {
            if let Some(mut c) = self.demo_child.take() {
                let _ = c.kill();
            }
            PX4HilBridge::stop_owned_wsl_px4(&mut self.wsl_proc);
            if let Some(ref s) = self.sitl_shared {
                if let Ok(mut g) = s.lock() {
                    g.reset_spec = Some(self.spec.clone());
                    g.quad_state = self.quad.state;
                    g.connected = false;
                    g.rx_count = 0;
                    g.last_armed = false;
                    g.rt_ratio = 0.0;
                    g.peer_label = "Waiting TCP :4560".to_string();
                }
            } else {
                let _ = self.start_sitl_worker();
            }
        }
    }

    /// Adaptive XML import: automatically distinguishes Scene-only, Airframe-only, and Combined XML!
    fn import_xml_adaptive(&mut self, path: PathBuf) {
        let lang = self.lang;
        let path_str = path.to_string_lossy().to_string();
        let fname = short_name(&path_str);
        match detect_xml_kind(&path) {
            Ok(XmlKind::AirframeOnly) => {
                self.airframe = path_str;
                self.reload_sim();
                if !self.status_msg.starts_with("Load error") {
                    self.status_msg = format!(
                        "{}: {} ({}: {})",
                        lang.t("已自适应导入机型 XML", "Imported Airframe XML"),
                        fname,
                        lang.t("保留当前场景", "Scene"),
                        short_name(&self.scene)
                    );
                    push_log(&self.app_logs, LogLevel::Ok, format!("[XML] Airframe: {fname}"));
                }
            }
            Ok(XmlKind::SceneOnly) => {
                self.scene = path_str;
                self.reload_sim();
                if !self.status_msg.starts_with("Load error") {
                    self.status_msg = format!(
                        "{}: {} ({}: {})",
                        lang.t("已自适应导入场景 XML", "Imported Scene XML"),
                        fname,
                        lang.t("注入机型", "Airframe"),
                        short_name(&self.airframe)
                    );
                    push_log(&self.app_logs, LogLevel::Ok, format!("[XML] Scene: {fname}"));
                }
            }
            Ok(XmlKind::Combined) => {
                self.scene = path_str;
                self.reload_sim();
                if !self.status_msg.starts_with("Load error") {
                    self.status_msg = format!(
                        "{}: {}",
                        lang.t("已导入完整场景+飞机 XML", "Imported Combined Scene+Drone XML"),
                        fname
                    );
                    push_log(&self.app_logs, LogLevel::Ok, format!("[XML] Combined: {fname}"));
                }
            }
            Err(e) => {
                self.status_msg = format!("XML error: {e}");
                push_log(&self.app_logs, LogLevel::Err, format!("[XML] {e}"));
            }
        }
    }

    fn clear_plots(&mut self) {
        self.t_buf.clear();
        for b in &mut self.pos_buf {
            b.clear();
        }
        for b in &mut self.rpy_buf {
            b.clear();
        }
    }

    fn reset_setpoints_for_mode(&mut self, mode: ControlMode) {
        self.control_mode = mode;
        let st = self.quad.state;
        let yaw_deg = st.euler_rpy()[2].to_degrees();
        self.sp = match mode {
            ControlMode::Position => [st.pos_ned[0], st.pos_ned[1], st.pos_ned[2].min(-1.5), yaw_deg],
            ControlMode::Velocity => [0.0, 0.0, 0.0, 0.0],
            ControlMode::Attitude => [self.spec.hover_thrust_norm(), 0.0, 0.0, yaw_deg],
            ControlMode::Ctbr => [GRAVITY, 0.0, 0.0, 0.0],
            _ => [0.0; 4],
        };
        self.sync_sp_texts();
    }

    fn manual_action_vec(&self) -> [f64; 5] {
        match self.control_mode {
            ControlMode::Position | ControlMode::Velocity => {
                [self.sp[0], self.sp[1], self.sp[2], self.sp[3].to_radians(), 0.0]
            }
            ControlMode::Attitude | ControlMode::Ctbr => [
                self.sp[0],
                self.sp[1].to_radians(),
                self.sp[2].to_radians(),
                self.sp[3].to_radians(),
                f64::NAN,
            ],
            _ => [0.0; 5],
        }
    }

    fn start_sitl_worker(&mut self) -> Result<(), String> {
        self.stop_sitl_worker();
        let mut bridge = PX4HilBridge::new(4560);
        let mut bind_err = String::new();
        for _ in 0..8 {
            match bridge.start() {
                Ok(()) => {
                    bind_err.clear();
                    break;
                }
                Err(e) => {
                    bind_err = e.to_string();
                    std::thread::sleep(Duration::from_millis(15));
                }
            }
        }
        if !bind_err.is_empty() {
            return Err(bind_err);
        }
        let spec = self.spec.clone();
        let mut quad_bg = Quad6DoF::new(spec);
        quad_bg.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);

        let shared = Arc::new(Mutex::new(SitlShared {
            quad_state: quad_bg.state,
            connected: false,
            peer_label: "Waiting TCP :4560".to_string(),
            rx_count: 0,
            last_armed: false,
            rt_ratio: 0.0,
            running: self.running,
            speed_mult: self.speed_mult,
            stop: false,
            reset_spec: None,
            pending_collision: None,
        }));
        let shared_bg = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            let dt_phys = 0.004_f64;
            let mut next_tick = Instant::now();
            let mut rt_win_t = Instant::now();
            let mut rt_sim_acc = 0.0_f64;
            let mut rt_ratio = 0.0_f64;
            let mut was_connected = false;
            loop {
                let (stop, running, speed_mult, reset_spec, pending_col) = {
                    let Ok(mut g) = shared_bg.lock() else { break };
                    (
                        g.stop,
                        g.running,
                        g.speed_mult.max(1),
                        g.reset_spec.take(),
                        g.pending_collision.take(),
                    )
                };
                if stop {
                    break;
                }
                if let Some(new_spec) = reset_spec {
                    bridge.disconnect_client();
                    was_connected = false;
                    quad_bg = Quad6DoF::new(new_spec);
                    quad_bg.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
                    rt_ratio = 0.0;
                    rt_sim_acc = 0.0;
                    rt_win_t = Instant::now();
                    next_tick = Instant::now();
                }
                if let Some((normal, pen)) = pending_col {
                    quad_bg.apply_collision_impulse(normal, pen, 0.35, true);
                }

                if !bridge.accept_if_pending() {
                    was_connected = false;
                    if let Ok(mut g) = shared_bg.lock() {
                        g.connected = false;
                        g.peer_label = bridge.peer_label.clone();
                        g.rt_ratio = 0.0;
                        g.rx_count = 0;
                        g.last_armed = false;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                    next_tick = Instant::now();
                    rt_win_t = Instant::now();
                    rt_sim_acc = 0.0;
                    continue;
                }

                // Fresh PX4 connection accepted -> guarantee sim_time = 0.0 so PX4 NEVER sees a timestamp jump!
                if !was_connected {
                    was_connected = true;
                    quad_bg.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
                    next_tick = Instant::now();
                    rt_win_t = Instant::now();
                    rt_sim_acc = 0.0;
                    rt_ratio = 0.0;
                }

                if !running {
                    std::thread::sleep(Duration::from_millis(5));
                    next_tick = Instant::now();
                    continue;
                }

                // Pace exact 250 Hz * speed_mult on wall clock (decoupled 100% from GPU rendering FPS!)
                let step_dur = Duration::from_secs_f64(dt_phys / (speed_mult as f64));
                let now = Instant::now();
                if bridge.rx_count > 0 && now < next_tick {
                    let rem = next_tick - now;
                    if rem > Duration::from_millis(1) {
                        std::thread::sleep(rem - Duration::from_micros(500));
                    } else {
                        std::thread::yield_now();
                    }
                    continue;
                }
                next_tick = if now > next_tick + Duration::from_millis(40) {
                    now + step_dur
                } else {
                    next_tick + step_dur
                };

                let (u, armed, ok) = bridge.exchange_step(&quad_bg.state);
                if ok {
                    quad_bg.state.armed = armed;
                    quad_bg.step(&u, dt_phys);
                    rt_sim_acc += dt_phys;
                } else if bridge.rx_count == 0 {
                    // Gently pace boot handshake (~100 Hz) so we never flood TCP buffer while PX4 initializes
                    std::thread::sleep(Duration::from_millis(4));
                }

                let elapsed = rt_win_t.elapsed().as_secs_f64();
                if elapsed >= 0.4 {
                    rt_ratio = rt_sim_acc / elapsed;
                    rt_win_t = Instant::now();
                    rt_sim_acc = 0.0;
                }

                if let Ok(mut g) = shared_bg.lock() {
                    g.quad_state = quad_bg.state;
                    g.connected = bridge.connected;
                    g.peer_label = bridge.peer_label.clone();
                    g.rx_count = bridge.rx_count;
                    g.last_armed = bridge.last_armed;
                    g.rt_ratio = rt_ratio;
                }
            }
            bridge.stop();
        });

        self.sitl_shared = Some(shared);
        self.sitl_thread = Some(handle);
        Ok(())
    }

    fn stop_sitl_worker(&mut self) {
        if let Some(ref s) = self.sitl_shared {
            if let Ok(mut g) = s.lock() {
                g.stop = true;
            }
        }
        // Detach rather than blocking UI thread on join() — worker exits within <=20ms on its own!
        let _ = self.sitl_thread.take();
        self.sitl_shared = None;
    }

    fn is_wsl_running(&mut self) -> bool {
        if let Some(ref mut p) = self.wsl_proc {
            if p.is_running() {
                true
            } else {
                self.wsl_proc = None;
                false
            }
        } else {
            false
        }
    }

    fn switch_backend(&mut self, new_mode: BackendMode) {
        if new_mode == self.backend_mode {
            return;
        }
        if self.backend_mode == BackendMode::MavlinkSoftPx4 {
            self.mav_server.stop();
        } else if self.backend_mode == BackendMode::Wsl2Px4Sitl {
            self.stop_sitl_worker();
            PX4HilBridge::stop_owned_wsl_px4(&mut self.wsl_proc);
        }
        self.backend_mode = new_mode;
        match new_mode {
            BackendMode::ManualSoftPx4 => {
                self.status_msg = self.lang.t("已切换至手控（内置软 PX4）", "Switched to Manual Soft PX4").to_string();
                push_log(&self.app_logs, LogLevel::Info, "[Mode] Manual Soft PX4");
            }
            BackendMode::MavlinkSoftPx4 => {
                let st = self.quad.state;
                if st.armed && !st.on_ground {
                    self.mav_server.armed = true;
                    self.mav_server.hold_pos_ned = st.pos_ned;
                    self.mav_server.hold_yaw = st.euler_rpy()[2];
                    self.mav_server.fsm = FlightFsm::Hold;
                } else {
                    self.mav_server.armed = false;
                    self.mav_server.fsm = FlightFsm::Disarmed;
                }
                match self.mav_server.start() {
                    Ok(()) => {
                        self.status_msg = self
                            .lang
                            .t(
                                "MAVLink UDP :14540 已就绪（等待 pymavlink 脚本接入）",
                                "MAVLink UDP :14540 ready (waiting for pymavlink script)",
                            )
                            .to_string();
                        push_log(&self.app_logs, LogLevel::Ok, "[MAVLink] Virtual PX4 listening on UDP :14540");
                    }
                    Err(e) => {
                        self.status_msg = format!("MAVLink UDP error: {e}");
                        push_log(&self.app_logs, LogLevel::Err, format!("[MAVLink] UDP bind error: {e}"));
                    }
                }
            }
            BackendMode::Wsl2Px4Sitl => {
                self.quad.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
                self.clear_plots();
                match self.start_sitl_worker() {
                    Ok(()) => {
                        self.status_msg = self
                            .lang
                            .t(
                                "WSL2 PX4 SITL 独立 250 Hz 锁步线程已就绪（TCP :4560）",
                                "WSL2 PX4 SITL dedicated 250 Hz lockstep thread ready (TCP :4560)",
                            )
                            .to_string();
                        push_log(&self.app_logs, LogLevel::Ok, "[SITL] Lockstep TCP :4560 listener ready");
                    }
                    Err(e) => {
                        self.status_msg = format!("SITL TCP :4560 error: {e}");
                        push_log(&self.app_logs, LogLevel::Err, format!("[SITL] TCP :4560 bind error: {e}"));
                    }
                }
            }
        }
    }

    fn launch_mavlink_demo(&mut self) {
        if let Some(mut c) = self.demo_child.take() {
            let _ = c.kill();
        }
        let Some(script) = find_demo_script() else {
            self.status_msg = self
                .lang
                .t(
                    "未找到 examples/02_mavlink_offboard_demo.py（请点击复制地址自行连接）",
                    "examples/02_mavlink_offboard_demo.py not found",
                )
                .to_string();
            return;
        };
        let py = find_python_exe();
        let mut cmd = Command::new(&py);
        cmd.arg("-u")
            .arg(&script)
            .arg("--url")
            .arg("udpin:0.0.0.0:14540")
            .arg("--airframe")
            .arg(&self.spec.name)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        match cmd.spawn() {
            Ok(mut child) => {
                if let Ok(mut s) = self.demo_last_line.lock() {
                    *s = "[pymavlink] Starting demo...".to_string();
                }
                if let Some(stdout) = child.stdout.take() {
                    let dst = Arc::clone(&self.demo_last_line);
                    let logs = Arc::clone(&self.app_logs);
                    std::thread::spawn(move || {
                        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                            let t = line.trim().to_string();
                            if !t.is_empty() {
                                let lvl = if t.contains("ARMED") || t.contains("Reached") || t.contains("Done") || t.contains("Connected") {
                                    LogLevel::Ok
                                } else if t.contains("Failed") || t.contains("Timed out") {
                                    LogLevel::Err
                                } else {
                                    LogLevel::Info
                                };
                                push_log(&logs, lvl, t.clone());
                                if let Ok(mut s) = dst.lock() {
                                    *s = t;
                                }
                            }
                        }
                    });
                }
                if let Some(stderr) = child.stderr.take() {
                    let dst = Arc::clone(&self.demo_last_line);
                    let logs = Arc::clone(&self.app_logs);
                    std::thread::spawn(move || {
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            let t = line.trim().to_string();
                            if !t.is_empty() {
                                push_log(&logs, LogLevel::Err, format!("[Demo] {t}"));
                                if let Ok(mut s) = dst.lock() {
                                    *s = format!("Demo err: {t}");
                                }
                            }
                        }
                    });
                }
                self.demo_child = Some(child);
                self.status_msg = self
                    .lang
                    .t(
                        "已启动示例脚本 02_mavlink_offboard_demo.py（UDP :14540）",
                        "Started 02_mavlink_offboard_demo.py (UDP :14540)",
                    )
                    .to_string();
                push_log(&self.app_logs, LogLevel::Info, "[Demo] Started 02_mavlink_offboard_demo.py");
            }
            Err(e) => self.status_msg = format!("Failed to run Python demo: {e}"),
        }
    }

    fn is_demo_running(&mut self) -> bool {
        if let Some(ref mut c) = self.demo_child {
            match c.try_wait() {
                Ok(Some(_)) => {
                    self.demo_child = None;
                    false
                }
                Ok(None) => true,
                Err(_) => false,
            }
        } else {
            false
        }
    }

    fn trigger_wsl_probe(&self) {
        if let Ok(mut probing) = self.wsl_probing.lock() {
            if *probing {
                return;
            }
            *probing = true;
        }
        let path = self.wsl_path.clone();
        let msg_arc = Arc::clone(&self.wsl_probe_msg);
        let probe_arc = Arc::clone(&self.wsl_probing);
        let logs_arc = Arc::clone(&self.app_logs);
        push_log(&self.app_logs, LogLevel::Info, format!("[WSL2] Checking {path} ..."));
        std::thread::spawn(move || {
            let res = match PX4HilBridge::check_wsl2_env(&path) {
                Ok(s) => {
                    let lvl = if s.starts_with("OK|") { LogLevel::Ok } else { LogLevel::Warn };
                    push_log(&logs_arc, lvl, format!("[WSL2] {s}"));
                    s
                }
                Err(e) => {
                    push_log(&logs_arc, LogLevel::Err, format!("[WSL2] {e}"));
                    format!("ERR|{e}")
                }
            };
            if let Ok(mut m) = msg_arc.lock() {
                *m = res;
            }
            if let Ok(mut p) = probe_arc.lock() {
                *p = false;
            }
        });
    }

    fn quick_takeoff(&mut self) {
        self.manual_landing = false;
        self.quad.state.crashed = false;
        self.last_hit_name.clear();
        match self.backend_mode {
            BackendMode::ManualSoftPx4 => {
                self.quad.state.armed = true;
                self.ctrl.reset(self.quad.state.euler_rpy()[2]);
                self.control_mode = ControlMode::Position;
                let p = self.quad.state.pos_ned;
                self.sp = [p[0], p[1], -1.5, self.quad.state.euler_rpy()[2].to_degrees()];
                self.sync_sp_texts();
                push_log(&self.app_logs, LogLevel::Ok, "[SoftPX4] Takeoff -> 1.50 m");
            }
            BackendMode::MavlinkSoftPx4 => {
                let p = self.quad.state.pos_ned;
                self.mav_server.armed = true;
                self.mav_server.takeoff_target_ned = [p[0], p[1], -1.5];
                self.mav_server.hold_yaw = self.quad.state.euler_rpy()[2];
                self.mav_server.fsm = FlightFsm::Takeoff;
                push_log(&self.app_logs, LogLevel::Ok, "[MAVLink] Takeoff -> 1.50 m");
            }
            BackendMode::Wsl2Px4Sitl => {
                self.status_msg = self
                    .lang
                    .t(
                        "SITL 模式下由真 PX4 控制起飞（请点击「演示飞行」或用 QGC / pymavlink）",
                        "In SITL mode, use Run Demo, QGC, or pymavlink :14540 to takeoff",
                    )
                    .to_string();
                push_log(&self.app_logs, LogLevel::Warn, "[SITL] Use Run Demo or MAVLink :14540 to arm/takeoff");
            }
        }
    }

    fn quick_hover(&mut self) {
        self.manual_landing = false;
        match self.backend_mode {
            BackendMode::ManualSoftPx4 if self.quad.state.armed => {
                self.control_mode = ControlMode::Position;
                let p = self.quad.state.pos_ned;
                self.sp = [p[0], p[1], p[2].min(-0.4), self.quad.state.euler_rpy()[2].to_degrees()];
                self.sync_sp_texts();
                push_log(&self.app_logs, LogLevel::Info, format!("[SoftPX4] Hover at [{:.2}, {:.2}, {:.2}]", self.sp[0], self.sp[1], self.sp[2]));
            }
            BackendMode::MavlinkSoftPx4 => {
                let p = self.quad.state.pos_ned;
                self.mav_server.armed = true;
                self.mav_server.hold_pos_ned = [p[0], p[1], p[2].min(-0.5)];
                self.mav_server.hold_yaw = self.quad.state.euler_rpy()[2];
                self.mav_server.fsm = FlightFsm::Hold;
                push_log(&self.app_logs, LogLevel::Info, "[MAVLink] Hold position");
            }
            _ => {}
        }
    }

    fn quick_land(&mut self) {
        match self.backend_mode {
            BackendMode::ManualSoftPx4 if self.quad.state.armed => {
                self.manual_landing = true;
                self.control_mode = ControlMode::Velocity;
                self.sp = [0.0, 0.0, 0.6, 0.0];
                self.sync_sp_texts();
                push_log(&self.app_logs, LogLevel::Info, "[SoftPX4] Landing...");
            }
            BackendMode::MavlinkSoftPx4 => {
                self.mav_server.fsm = FlightFsm::Land;
                push_log(&self.app_logs, LogLevel::Info, "[MAVLink] Landing...");
            }
            _ => {}
        }
    }

    fn handle_keyboard_flight(&mut self, ctx: &egui::Context, dt_wall: f64) {
        if self.backend_mode != BackendMode::ManualSoftPx4 || ctx.wants_keyboard_input() {
            return;
        }
        let (w, s, a, d, r, f, q, e) = ctx.input(|i| {
            (
                i.key_down(egui::Key::W),
                i.key_down(egui::Key::S),
                i.key_down(egui::Key::A),
                i.key_down(egui::Key::D),
                i.key_down(egui::Key::R),
                i.key_down(egui::Key::F),
                i.key_down(egui::Key::Q),
                i.key_down(egui::Key::E),
            )
        });
        if !(w || s || a || d || r || f || q || e) {
            return;
        }
        if !self.quad.state.armed {
            if r {
                self.quick_takeoff();
            }
            return;
        }
        self.manual_landing = false;
        if self.control_mode != ControlMode::Position {
            self.reset_setpoints_for_mode(ControlMode::Position);
        }
        let fwd = (w as i32 - s as i32) as f64;
        let right = (d as i32 - a as i32) as f64;
        let down = (f as i32 - r as i32) as f64;
        let dyaw = (e as i32 - q as i32) as f64;

        let yaw = self.sp[3].to_radians();
        let spd = 2.8 * dt_wall;
        self.sp[0] += (fwd * yaw.cos() - right * yaw.sin()) * spd;
        self.sp[1] += (fwd * yaw.sin() + right * yaw.cos()) * spd;
        self.sp[2] = (self.sp[2] + down * 1.8 * dt_wall).clamp(-12.0, -0.15);
        if dyaw.abs() > 0.0 {
            self.sp[3] = ((self.sp[3] + dyaw * 75.0 * dt_wall + 180.0).rem_euclid(360.0)) - 180.0;
        }
        self.sync_sp_texts();
    }

    fn step_simulation(&mut self, dt_wall: f64) {
        // Sync running/speed to dedicated SITL background thread & read latest 250 Hz state (ZERO UI blocking!)
        if self.backend_mode == BackendMode::Wsl2Px4Sitl {
            if let Some(ref s) = self.sitl_shared {
                if let Ok(mut g) = s.lock() {
                    g.running = self.running;
                    g.speed_mult = self.speed_mult;
                    self.quad.state = g.quad_state;
                }
            }
        } else if !self.running {
            if self.backend_mode == BackendMode::MavlinkSoftPx4 {
                self.last_mav_cmd = self.mav_server.poll(&self.quad.state);
                if self.last_mav_cmd.2 {
                    self.running = true;
                }
            }
            return;
        } else {
            let dt_phys = 0.004;
            self.phys_accum = (self.phys_accum + dt_wall * (self.speed_mult as f64)).min(0.04 * self.speed_mult as f64);
            let mut steps = 0usize;
            let max_steps = 40;
            while self.phys_accum >= dt_phys && steps < max_steps {
                let u = if self.backend_mode == BackendMode::MavlinkSoftPx4 {
                    if steps % 5 == 0 {
                        self.last_mav_cmd = self.mav_server.poll(&self.quad.state);
                    }
                    let (mode, act, armed) = self.last_mav_cmd;
                    self.quad.state.armed = armed;
                    if armed {
                        self.ctrl.compute_motor_commands(&self.quad.state, &act, mode, dt_phys)
                    } else {
                        [0.0; MAX_ROTORS]
                    }
                } else {
                    if self.manual_landing && self.quad.state.on_ground && self.quad.state.vel_ned[2].abs() < 0.15 {
                        self.quad.state.armed = false;
                        self.manual_landing = false;
                    }
                    if self.quad.state.armed {
                        let act = self.manual_action_vec();
                        self.ctrl.compute_motor_commands(&self.quad.state, &act, self.control_mode, dt_phys)
                    } else {
                        [0.0; MAX_ROTORS]
                    }
                };
                self.quad.step(&u, dt_phys);
                self.phys_accum -= dt_phys;
                steps += 1;
            }
        }

        // Sync pose & exact collision response
        if let Ok(mut guard) = self.mj.lock() {
            if let Some(ref mut sim) = *guard {
                sim.sync_pose_ned(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned);
                if let Some(hit) = sim.get_collision(true) {
                    if self.last_hit_name != hit.obstacle {
                        push_log(&self.app_logs, LogLevel::Err, format!("[Collision] Hit obstacle: {}", hit.obstacle));
                    }
                    self.last_hit_name = hit.obstacle;
                    if self.crash_physics {
                        if self.backend_mode == BackendMode::Wsl2Px4Sitl {
                            if let Some(ref s) = self.sitl_shared {
                                if let Ok(mut g) = s.lock() {
                                    g.pending_collision = Some((hit.normal_ned, hit.penetration_m));
                                }
                            }
                        } else {
                            self.quad.apply_collision_impulse(hit.normal_ned, hit.penetration_m, 0.35, true);
                            if self.backend_mode == BackendMode::MavlinkSoftPx4 {
                                self.mav_server.armed = false;
                                self.mav_server.fsm = FlightFsm::Disarmed;
                            }
                            sim.sync_pose_ned(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned);
                        }
                    }
                } else if !self.quad.state.crashed {
                    self.last_hit_name.clear();
                }
            }
        }

        // Update Follow & Horizon-leveled Chase cameras
        let pmj = ned_to_mujoco_pos(self.quad.state.pos_ned);
        let yaw_mj_deg = -self.quad.state.euler_rpy()[2].to_degrees();
        if self.cam_mode == CameraMode::Follow {
            let tgt = [pmj[0], pmj[1], pmj[2] + 0.15];
            for k in 0..3 {
                self.lookat[k] = 0.85 * self.lookat[k] + 0.15 * tgt[k];
            }
        }
        let diff = ((yaw_mj_deg - self.chase_yaw + 180.0).rem_euclid(360.0)) - 180.0;
        self.chase_yaw = (self.chase_yaw + 0.12 * diff).rem_euclid(360.0);
        let ctgt = [pmj[0], pmj[1], pmj[2] + 0.18];
        for k in 0..3 {
            self.chase_lookat[k] = 0.78 * self.chase_lookat[k] + 0.22 * ctgt[k];
        }
    }

    fn render_rotors_table(&self, ui: &mut egui::Ui) {
        let max_w = self.spec.max_rot_velocity.max(1.0) as f32;
        let n_rot = self.spec.num_rotors();
        let quad_names = ["M0 FR", "M1 RL", "M2 FL", "M3 RR"];
        let hex_names = ["M0 R ", "M1 L ", "M2 FL", "M3 BR", "M4 FR", "M5 BL"];
        egui::Frame::none().inner_margin(Margin::symmetric(12.0, 10.0)).show(ui, |ui| {
            ui.spacing_mut().item_spacing.y = 7.0;
            let w_total = ui.available_width().max(200.0);
            for idx in 0..n_rot {
                let label = if n_rot == 4 {
                    quad_names[idx].to_string()
                } else if n_rot == 6 {
                    hex_names[idx].to_string()
                } else {
                    format!("M{idx}   ")
                };
                let wv = self.quad.state.motor_omega[idx] as f32;
                let frac = (wv / max_w).clamp(0.0, 1.0);
                ui.horizontal(|ui| {
                    ui.add_sized([54.0, 18.0], egui::Label::new(RichText::new(label).monospace().size(13.0).color(C_MUTED)));
                    let bar_w = (w_total - 134.0).max(50.0);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 8.0), Sense::hover());
                    ui.painter().rect(rect, Rounding::same(1.5), C_TROUGH, Stroke::new(1.0_f32, C_BORDER));
                    if frac > 0.001 {
                        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height()));
                        ui.painter().rect_filled(fill_rect, Rounding::same(1.5), C_ACCENT);
                    }
                    ui.add_sized(
                        [44.0, 18.0],
                        egui::Label::new(RichText::new(format!("{wv:4.0}")).monospace().size(13.0).color(C_TEXT)),
                    );
                });
            }
        });
    }

    fn render_log_panel(&self, ui: &mut egui::Ui) {
        let entries: Vec<LogEntry> = self
            .app_logs
            .lock()
            .map(|q| q.iter().cloned().collect())
            .unwrap_or_default();

        egui::Frame::none().inner_margin(Margin::symmetric(10.0, 8.0)).show(ui, |ui| {
            let log_h = ui.available_height().max(150.0).min(280.0);
            let inner_w = (ui.available_width() - 18.0).max(160.0);
            egui::Frame::none()
                .fill(C_TROUGH)
                .stroke(Stroke::new(1.0_f32, C_BORDER))
                .rounding(Rounding::same(2.0))
                .inner_margin(Margin::symmetric(8.0, 6.0))
                .show(ui, |ui| {
                    ui.set_width(inner_w);
                    egui::ScrollArea::vertical()
                        .id_salt("studio_console_log")
                        .max_height(log_h)
                        .max_width(inner_w)
                        .stick_to_bottom(true)
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            ui.spacing_mut().item_spacing.y = 3.0;
                            if entries.is_empty() {
                                ui.label(
                                    RichText::new(self.lang.t("暂无日志", "No log entries yet"))
                                        .monospace()
                                        .size(12.0)
                                        .color(C_MUTED),
                                );
                            } else {
                                for entry in &entries {
                                    let col = match entry.level {
                                        LogLevel::Ok => C_OK,
                                        LogLevel::Warn => C_WARN,
                                        LogLevel::Err => C_ERR,
                                        LogLevel::Info => C_TEXT,
                                    };
                                    ui.add(
                                        egui::Label::new(
                                            RichText::new(&entry.text).monospace().size(12.0).color(col),
                                        )
                                        .wrap(),
                                    );
                                }
                            }
                        });
                });
        });
    }

    fn render_control_properties(&mut self, ctx: &egui::Context, ui: &mut egui::Ui) {
        let lang = self.lang;
        egui::Frame::none().inner_margin(Margin::symmetric(12.0, 10.0)).show(ui, |ui| {
            match self.backend_mode {
                BackendMode::MavlinkSoftPx4 => {
                    let connected = self.mav_server.client_connected();
                    let demo_running = self.is_demo_running();
                    egui::Grid::new("mav_props")
                        .num_columns(2)
                        .spacing([12.0, 7.0])
                        .min_col_width(88.0)
                        .show(ui, |ui| {
                            ui.label(RichText::new(lang.t("链路状态", "Link")).size(13.0).color(C_MUTED));
                            let (txt, col) = if connected {
                                (lang.t("● 已接入外部脚本", "● Client Connected"), C_OK)
                            } else {
                                (lang.t("○ 等待脚本接入", "○ Listening..."), C_MAV)
                            };
                            ui.label(RichText::new(txt).size(13.0).strong().color(col));
                            ui.end_row();

                            ui.label(RichText::new(lang.t("连接地址", "Endpoint")).size(13.0).color(C_MUTED));
                            ui.label(RichText::new("udpin:0.0.0.0:14540").monospace().size(12.5).color(C_TEXT_HI));
                            ui.end_row();

                            ui.label(RichText::new(lang.t("飞控状态", "Flight FSM")).size(13.0).color(C_MUTED));
                            ui.label(
                                RichText::new(format!("{}  (RX {})", self.mav_server.fsm.as_str(), self.mav_server.rx_packets))
                                    .monospace()
                                    .size(12.5)
                                    .color(C_TEXT),
                            );
                            ui.end_row();

                            ui.label(RichText::new(lang.t("目标指令", "Setpoint")).size(13.0).color(C_MUTED));
                            ui.label(RichText::new(self.mav_server.target_summary()).monospace().size(12.5).color(C_TEXT));
                            ui.end_row();
                        });

                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if flat_button(ui, lang.t("复制地址", "Copy URL"), false).clicked() {
                            ctx.copy_text("udpin:0.0.0.0:14540".to_string());
                            self.status_msg = lang
                                .t("已复制连接地址: udpin:0.0.0.0:14540", "Copied: udpin:0.0.0.0:14540")
                                .to_string();
                        }
                        if demo_running {
                            if flat_button(ui, lang.t("停止示例", "Stop Demo"), true).clicked() {
                                if let Some(mut c) = self.demo_child.take() {
                                    let _ = c.kill();
                                }
                            }
                        } else if flat_button(ui, lang.t("运行演示脚本", "Run Demo"), true).clicked() {
                            self.launch_mavlink_demo();
                        }
                        if flat_button(ui, lang.t("清零", "Clear"), false).clicked() {
                            self.mav_server.rx_packets = 0;
                        }
                    });
                }

                BackendMode::Wsl2Px4Sitl => {
                    let wsl_running = self.is_wsl_running();
                    let (connected, peer_label, rx_count, last_armed, rt_ratio) = self
                        .sitl_shared
                        .as_ref()
                        .and_then(|s| s.lock().ok())
                        .map(|g| (g.connected, g.peer_label.clone(), g.rx_count, g.last_armed, g.rt_ratio))
                        .unwrap_or((false, "Disconnected".to_string(), 0, false, 0.0));
                    let probing = self.wsl_probing.lock().map(|g| *g).unwrap_or(false);
                    let probe_raw = self.wsl_probe_msg.lock().map(|g| g.clone()).unwrap_or_default();

                    egui::Grid::new("sitl_props")
                        .num_columns(2)
                        .spacing([12.0, 7.0])
                        .min_col_width(88.0)
                        .show(ui, |ui| {
                            ui.label(RichText::new(lang.t("锁步链路", "Lockstep")).size(13.0).color(C_MUTED));
                            let (st_txt, st_col) = if connected {
                                (
                                    format!(
                                        "{} ({:.2}×)",
                                        lang.t("● TCP :4560 已锁步", "● TCP :4560 Linked"),
                                        rt_ratio
                                    ),
                                    C_OK,
                                )
                            } else {
                                (lang.t("○ 监听 TCP :4560", "○ Waiting TCP :4560").to_string(), C_WARN)
                            };
                            ui.label(RichText::new(st_txt).size(13.0).strong().color(st_col));
                            ui.end_row();

                            ui.label(RichText::new(lang.t("对端 / 帧数", "Peer / RX")).size(13.0).color(C_MUTED));
                            ui.label(
                                RichText::new(format!("{peer_label}  (RX {rx_count})"))
                                    .monospace()
                                    .size(12.5)
                                    .color(C_TEXT),
                            );
                            ui.end_row();

                            ui.label(RichText::new(lang.t("PX4 解锁", "PX4 Arm")).size(13.0).color(C_MUTED));
                            let (arm_txt, arm_col) = if last_armed {
                                ("ARMED", C_OK)
                            } else {
                                ("DISARMED", C_MUTED)
                            };
                            ui.label(RichText::new(arm_txt).monospace().size(13.0).color(arm_col));
                            ui.end_row();
                        });

                    ui.add_space(8.0);
                    ui.label(RichText::new(lang.t("WSL2 PX4 源码目录", "WSL2 PX4 Directory")).size(12.5).color(C_MUTED));
                    ui.add_sized(
                        [ui.available_width(), 26.0],
                        egui::TextEdit::singleline(&mut self.wsl_path).font(FontId::monospace(13.0)),
                    );

                    let demo_running = self.is_demo_running();
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        let probe_lbl = if probing {
                            lang.t("检测中...", "Checking...")
                        } else {
                            lang.t("检测 WSL2", "Check WSL2")
                        };
                        if flat_button(ui, probe_lbl, false).clicked() && !probing {
                            self.trigger_wsl_probe();
                        }
                        if wsl_running {
                            if flat_button(ui, lang.t("停止 PX4", "Stop PX4"), true).clicked() {
                                PX4HilBridge::stop_owned_wsl_px4(&mut self.wsl_proc);
                                self.status_msg = lang.t("已停止 WSL2 PX4 SITL 进程", "Stopped WSL2 PX4 SITL").to_string();
                                push_log(&self.app_logs, LogLevel::Warn, "[SITL] Stopped owned WSL2 PX4 process");
                            }
                        } else if flat_button(ui, lang.t("启动 WSL2 PX4", "Launch PX4"), true).clicked() {
                            // Stop any previous process owned by THIS Studio instance before launching a fresh one
                            PX4HilBridge::stop_owned_wsl_px4(&mut self.wsl_proc);
                            // Drop any stale TCP session & reset sim clock before spawning fresh PX4
                            self.quad.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
                            self.clear_plots();
                            if let Some(ref s) = self.sitl_shared {
                                if let Ok(mut g) = s.lock() {
                                    g.reset_spec = Some(self.spec.clone());
                                    g.quad_state = self.quad.state;
                                    g.connected = false;
                                    g.rx_count = 0;
                                    g.last_armed = false;
                                    g.rt_ratio = 0.0;
                                }
                            }
                            let logs = Arc::clone(&self.app_logs);
                            match PX4HilBridge::spawn_owned_wsl2_px4(&self.wsl_path, 0, &self.spec, move |line, _is_err| {
                                if let Some((lvl, txt)) = classify_px4_line(&line) {
                                    push_log(&logs, lvl, txt);
                                }
                            }) {
                                Ok((proc_handle, msg)) => {
                                    push_log(&self.app_logs, LogLevel::Info, format!("[SITL] {msg}"));
                                    self.wsl_proc = Some(proc_handle);
                                    self.status_msg = msg;
                                }
                                Err(msg) => {
                                    push_log(&self.app_logs, LogLevel::Err, format!("[SITL] {msg}"));
                                    self.status_msg = msg;
                                }
                            }
                        }
                        if demo_running {
                            if flat_button(ui, lang.t("停止脚本", "Stop Demo"), true).clicked() {
                                if let Some(mut c) = self.demo_child.take() {
                                    let _ = c.kill();
                                }
                            }
                        } else if flat_button(ui, lang.t("演示飞行", "Run Demo"), false).clicked() {
                            self.launch_mavlink_demo();
                        }
                    });

                    if !probe_raw.is_empty() {
                        ui.add_space(6.0);
                        let (diag_txt, diag_col) = if probe_raw.starts_with("OK|") {
                            (
                                format!(
                                    "{} ({})",
                                    lang.t("✓ WSL2 与 PX4 SITL 可用", "✓ WSL2 & PX4 binary ready"),
                                    probe_raw.split('|').nth(2).unwrap_or("")
                                ),
                                C_OK,
                            )
                        } else if probe_raw.contains("DIR_NO_BUILD") {
                            (
                                lang.t(
                                    "⚠ 找到 PX4 目录，但尚未编译：请在 WSL2 运行 make px4_sitl_default",
                                    "⚠ PX4 dir found, build first: make px4_sitl_default",
                                )
                                .to_string(),
                                C_WARN,
                            )
                        } else if probe_raw.contains("DIR_NOT_FOUND") {
                            (
                                lang.t(
                                    "⚠ WSL2 中未找到该 PX4 目录，请修改上方路径",
                                    "⚠ PX4 directory not found in WSL2",
                                )
                                .to_string(),
                                C_WARN,
                            )
                        } else {
                            (probe_raw.trim_start_matches("ERR|").to_string(), C_ERR)
                        };
                        ui.label(RichText::new(diag_txt).size(12.5).color(diag_col));
                    }
                }

                BackendMode::ManualSoftPx4 => {
                    let mut cm = self.control_mode;
                    let cm_name = |c: ControlMode| match c {
                        ControlMode::Position => "position",
                        ControlMode::Velocity => "velocity",
                        ControlMode::Attitude => "attitude",
                        ControlMode::Ctbr => "ctbr",
                        _ => "other",
                    };
                    let avail_w = ui.available_width().max(240.0);
                    let lbl_w = 78.0_f32;
                    let val_w = (avail_w - lbl_w - 10.0).max(150.0);
                    ui.spacing_mut().item_spacing.y = 8.0;

                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 10.0;
                        ui.add_sized([lbl_w, 26.0], egui::Label::new(RichText::new(lang.t("控制模式", "Mode")).size(13.5).color(C_MUTED)));
                        egui::ComboBox::from_id_salt("cm_cmb")
                            .width(val_w)
                            .selected_text(RichText::new(cm_name(self.control_mode)).monospace().size(13.5))
                            .show_ui(ui, |ui| {
                                for c in [ControlMode::Position, ControlMode::Velocity, ControlMode::Attitude, ControlMode::Ctbr] {
                                    ui.selectable_value(&mut cm, c, cm_name(c));
                                }
                            });
                    });
                    if cm != self.control_mode {
                        self.reset_setpoints_for_mode(cm);
                    }

                    let rows: [(&str, &str, f64, f64, f64, usize); 4] = match self.control_mode {
                        ControlMode::Position => [
                            ("X (N)", "m", -20.0, 30.0, 0.20, 2),
                            ("Y (E)", "m", -20.0, 20.0, 0.20, 2),
                            ("Z (D)", "m", -12.0, -0.15, 0.20, 2),
                            ("Yaw", "°", -180.0, 180.0, 5.0, 1),
                        ],
                        ControlMode::Velocity => [
                            ("Vx", "m/s", -8.0, 8.0, 0.25, 2),
                            ("Vy", "m/s", -8.0, 8.0, 0.25, 2),
                            ("Vz", "m/s", -3.0, 1.5, 0.20, 2),
                            ("Yaw r", "°/s", -120.0, 120.0, 5.0, 1),
                        ],
                        ControlMode::Attitude => [
                            ("Thrust", "", 0.0, 1.0, 0.02, 2),
                            ("Roll", "°", -45.0, 45.0, 2.0, 2),
                            ("Pitch", "°", -45.0, 45.0, 2.0, 2),
                            ("Yaw", "°", -180.0, 180.0, 5.0, 2),
                        ],
                        _ => [
                            ("Thrust c", "m/s²", 0.0, self.spec.max_specific_thrust(), 0.25, 2),
                            ("ωx", "°/s", -180.0, 180.0, 5.0, 1),
                            ("ωy", "°/s", -180.0, 180.0, 5.0, 1),
                            ("ωz", "°/s", -120.0, 120.0, 5.0, 1),
                        ],
                    };

                    for (i, (lbl, unit, lo, hi, step, dec)) in rows.into_iter().enumerate() {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 10.0;
                            ui.add_sized([lbl_w, 26.0], egui::Label::new(RichText::new(lbl).size(13.5).color(C_MUTED)));
                            // Clean numeric stepper: normal I-beam TextEdit + [-] [+] buttons (ZERO double-arrow cursor!)
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                let btn_s = Vec2::new(26.0, 26.0);
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new("−").size(14.0).color(C_TEXT))
                                            .fill(C_BTN_BG)
                                            .stroke(Stroke::new(1.0_f32, C_BORDER_HI))
                                            .rounding(Rounding::same(2.0))
                                            .min_size(btn_s),
                                    )
                                    .clicked()
                                {
                                    self.sp[i] = (self.sp[i] - step).clamp(lo, hi);
                                    self.sp_text[i] = format_setpoint_text(self.sp[i], dec);
                                }

                                let unit_w = if unit.is_empty() { 0.0 } else { 34.0 };
                                let edit_w = (val_w - 60.0 - unit_w).max(58.0);
                                let resp = ui.add_sized(
                                    [edit_w, 26.0],
                                    egui::TextEdit::singleline(&mut self.sp_text[i])
                                        .font(FontId::monospace(13.5))
                                        .horizontal_align(egui::Align::Center),
                                );
                                let enter_pressed = resp.lost_focus() || (resp.has_focus() && ui.input(|inp| inp.key_pressed(egui::Key::Enter)));
                                if enter_pressed {
                                    commit_setpoint_text(&mut self.sp[i], &mut self.sp_text[i], lo, hi, dec);
                                }

                                if ui
                                    .add(
                                        egui::Button::new(RichText::new("+").size(14.0).color(C_TEXT))
                                            .fill(C_BTN_BG)
                                            .stroke(Stroke::new(1.0_f32, C_BORDER_HI))
                                            .rounding(Rounding::same(2.0))
                                            .min_size(btn_s),
                                    )
                                    .clicked()
                                {
                                    self.sp[i] = (self.sp[i] + step).clamp(lo, hi);
                                    self.sp_text[i] = format_setpoint_text(self.sp[i], dec);
                                }

                                if !unit.is_empty() {
                                    ui.add_sized([30.0, 26.0], egui::Label::new(RichText::new(unit).monospace().size(12.5).color(C_MUTED)));
                                }
                            });
                        });
                    }
                }
            }
        });
    }
}

impl eframe::App for HeavenJoApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt_wall = now.duration_since(self.last_wall).as_secs_f64().clamp(0.0005, 0.05);
        self.last_wall = now;
        self.fps_ema = 0.90 * self.fps_ema + 0.10 * (1.0 / dt_wall);

        if let Some(mut raw)=self.profile_editor.take() {
            let mut open=true;
            let mut done=false;
            egui::Window::new(self.lang.t("自定义多旋翼", "Custom multirotor"))
                .open(&mut open).default_width(510.).show(ctx,|ui|{
                ui.label(self.lang.t("输入 ID、质量、惯量、旋翼和增益 (SI, FRD)", "Edit the new ID, mass, inertia, rotors, propulsion and gains. SI units, FRD."));
                ui.label(self.lang.t("自动生成外观, 无 PX4 启动脚本","Generated geometry. No native PX4 startup for a custom profile."));
                egui::ScrollArea::vertical().max_height(370.).show(ui,|ui|{
                    ui.add(egui::TextEdit::multiline(&mut raw).code_editor().desired_width(f32::INFINITY));
                });
                match serde_json::from_str::<AirframeSpec>(&raw).map_err(|e|e.to_string())
                    .and_then(|p|p.validate().map(|_|p)) {
                    Err(e)=>{ui.colored_label(egui::Color32::LIGHT_RED,e);}
                    Ok(mut profile)=>{
                        ui.label(format!("{} motors   Hover {:.4}",profile.num_rotors(),profile.hover_thrust_norm()));
                        if ui.button(self.lang.t("保存并加载","Save and load")).clicked(){
                            profile.provider="local".into();
                            profile.px4_airframe_id="custom".into();
                            profile.firmware_hover=None;
                            match profile.register(){
                                Ok(())=>{self.airframe=profile.name;self.reload_sim();done=true;}
                                Err(e)=>self.status_msg=e,
                            }
                        }
                    }
                }
            });
            if open && !done {self.profile_editor=Some(raw);}
        } else {
            self.handle_keyboard_flight(ctx, dt_wall);
        }
        self.step_simulation(dt_wall);

        // Surface live demo script progress directly in the bottom status bar!
        if let Ok(mut s) = self.demo_last_line.lock() {
            if !s.is_empty() {
                self.status_msg = std::mem::take(&mut *s);
            }
        }

        // Update 20 Hz telemetry ring buffers
        if now.duration_since(self.last_plot_t).as_secs_f64() >= 0.05 {
            self.last_plot_t = now;
            let st = self.quad.state;
            if let Some(&last_t) = self.t_buf.back() {
                if st.sim_time < last_t {
                    self.clear_plots();
                }
            }
            if self.t_buf.len() >= 260 {
                self.t_buf.pop_front();
                for b in &mut self.pos_buf {
                    b.pop_front();
                }
                for b in &mut self.rpy_buf {
                    b.pop_front();
                }
            }
            let agl = (-st.pos_ned[2] - self.spec.landing_gear_height).max(0.0);
            let rpy = st.euler_rpy();
            self.t_buf.push_back(st.sim_time);
            self.pos_buf[0].push_back(st.pos_ned[0]);
            self.pos_buf[1].push_back(st.pos_ned[1]);
            self.pos_buf[2].push_back(agl);
            self.rpy_buf[0].push_back(rpy[0].to_degrees());
            self.rpy_buf[1].push_back(rpy[1].to_degrees());
            self.rpy_buf[2].push_back(rpy[2].to_degrees());
        }

        // Update 12 Hz crisp 256x192 FPV RGB + D435i Depth thumbnails (only when visible)
        let vision_visible = self.show_inspector
            && self.inspector_tab == InspectorTab::CtrlVision
            && self.sec_vision
            && self.show_vision;
        if vision_visible && now.duration_since(self.last_vision_t).as_secs_f64() >= 0.08 {
            self.last_vision_t = now;
            if let Ok(mut guard) = self.mj.lock() {
                if let Some(ref mut sim) = *guard {
                    if let Some((rgb, dep)) = sim.render_fpv_rgb_depth(256, 192, 10.0) {
                        let img_rgb = rgb_to_color_image(&rgb, 256, 192);
                        let img_dep = depth_to_color_image(&dep, 256, 192, 0.3, 10.0);
                        match &mut self.fpv_tex {
                            Some(tex) => tex.set(img_rgb, TextureOptions::LINEAR),
                            None => self.fpv_tex = Some(ctx.load_texture("fpv_rgb", img_rgb, TextureOptions::LINEAR)),
                        }
                        match &mut self.depth_tex {
                            Some(tex) => tex.set(img_dep, TextureOptions::LINEAR),
                            None => self.depth_tex = Some(ctx.load_texture("fpv_dep", img_dep, TextureOptions::LINEAR)),
                        }
                    }
                }
            }
        }

        let lang = self.lang;

        // ==================== 1. FLAT 42px INDUSTRIAL TOP TOOLBAR ====================
        let top_frame = egui::Frame::none()
            .fill(C_BAR_BG)
            .stroke(Stroke::new(1.0_f32, C_BORDER))
            .inner_margin(Margin::symmetric(12.0, 0.0));
        egui::TopBottomPanel::top("top_bar")
            .exact_height(42.0)
            .frame(top_frame)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    if let Some(ref tex) = self.brand_tex {
                        ui.add(egui::Image::new((tex.id(), Vec2::splat(22.0))));
                    }
                    ui.label(RichText::new("HeavenJo").size(15.5).strong().color(C_TEXT_HI));
                    ui.add_space(4.0);

                    let mut reload = false;
                    let af_label = short_name(&self.airframe);
                    egui::ComboBox::from_id_salt("af_cmb")
                        .width(114.0)
                        .selected_text(RichText::new(af_label).monospace().size(13.0))
                        .show_ui(ui, |ui| {
                            for af in AirframeSpec::names() {
                                if ui.selectable_label(self.airframe == af, &af).clicked() {
                                    self.airframe = af.to_string();
                                    reload = true;
                                }
                            }
                        });

                    if flat_button(ui, lang.t("新机型", "New model"), false).clicked() {
                        let mut profile=self.spec.clone();
                        profile.provenance=serde_json::json!({"template":self.spec.name, "source":"Studio", "visual_source":"procedural"});
                        profile.name="custom_quad".to_string();
                        profile.provider="local".into();
                        profile.px4_airframe_id="custom".into();
                        profile.firmware_hover=None;
                        self.profile_editor=serde_json::to_string_pretty(&profile).ok();
                    }
                    let sc_label = short_name(&self.scene);
                    egui::ComboBox::from_id_salt("sc_cmb")
                        .width(168.0)
                        .selected_text(RichText::new(sc_label).monospace().size(13.0))
                        .show_ui(ui, |ui| {
                            for sc in [
                                "slalom_tilted_gap",
                                "courtyard_pillars",
                                "warehouse_logistics",
                                "industrial_park",
                            ] {
                                if ui.selectable_label(self.scene == sc, sc).clicked() {
                                    self.scene = sc.to_string();
                                    reload = true;
                                }
                            }
                        });

                    if flat_button(ui, lang.t("导入 XML", "XML"), false)
                        .on_hover_text(lang.t(
                            "自适应导入 MuJoCo XML：自动识别纯场景 / 自定义机型 / 完整联合场景",
                            "Adaptive XML Import: auto-detects Scene-only, Airframe-only, or Combined XML",
                        ))
                        .clicked()
                    {
                        if let Some(path) = rfd::FileDialog::new().add_filter("MuJoCo XML", &["xml"]).pick_file() {
                            self.import_xml_adaptive(path);
                        }
                    }
                    if reload {
                        self.reload_sim();
                    }

                    ui.separator();

                    // Transport & Flight Actions
                    let play_lbl = if self.running {
                        lang.t("暂停", "Pause")
                    } else {
                        lang.t("运行", "Play")
                    };
                    if flat_button(ui, play_lbl, self.running).clicked() {
                        self.running = !self.running;
                    }
                    if flat_button(ui, lang.t("重置", "Reset"), false).clicked() {
                        self.reload_sim();
                    }
                    if flat_button(ui, lang.t("起飞", "Takeoff"), false).clicked() {
                        self.quick_takeoff();
                    }
                    if flat_button(ui, lang.t("悬停", "Hover"), false).clicked() {
                        self.quick_hover();
                    }
                    if flat_button(ui, lang.t("降落", "Land"), false).clicked() {
                        self.quick_land();
                    }

                    egui::ComboBox::from_id_salt("spd_cmb")
                        .width(56.0)
                        .selected_text(RichText::new(format!("{}×", self.speed_mult)).monospace().size(13.0))
                        .show_ui(ui, |ui| {
                            for m in [1usize, 2, 5, 10] {
                                ui.selectable_value(&mut self.speed_mult, m, format!("{m}×"));
                            }
                        });

                    // Right: Language + Inspector Toggle + Status Pill
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        let lang_lbl = match self.lang {
                            Lang::Zh => "中文",
                            Lang::En => "EN",
                        };
                        if flat_button(ui, lang_lbl, false).clicked() {
                            self.lang = match self.lang {
                                Lang::Zh => Lang::En,
                                Lang::En => Lang::Zh,
                            };
                        }

                        if flat_button(ui, lang.t("检查器", "Inspector"), self.show_inspector).clicked() {
                            self.show_inspector = !self.show_inspector;
                        }

                        let (dot_col, st_txt) = match self.backend_mode {
                            BackendMode::ManualSoftPx4 => {
                                if self.quad.state.crashed {
                                    (C_ERR, lang.t("撞机", "CRASH").to_string())
                                } else if self.quad.state.armed {
                                    (C_OK, lang.t("飞行中", "AIR").to_string())
                                } else {
                                    (C_MUTED, lang.t("待命", "IDLE").to_string())
                                }
                            }
                            BackendMode::MavlinkSoftPx4 => (
                                if self.mav_server.client_connected() { C_OK } else { C_MAV },
                                format!(":14540 {}", self.mav_server.fsm.as_str()),
                            ),
                            BackendMode::Wsl2Px4Sitl => {
                                let (conn, rt) = self
                                    .sitl_shared
                                    .as_ref()
                                    .and_then(|s| s.lock().ok())
                                    .map(|g| (g.connected, g.rt_ratio))
                                    .unwrap_or((false, 0.0));
                                if conn {
                                    (C_OK, format!("SITL {rt:.1}×"))
                                } else {
                                    (C_WARN, "WAIT :4560".to_string())
                                }
                            }
                        };
                        egui::Frame::none()
                            .fill(C_INPUT_BG)
                            .stroke(Stroke::new(1.0_f32, C_BORDER))
                            .rounding(Rounding::same(2.0))
                            .inner_margin(Margin::symmetric(9.0, 4.0))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;
                                    let (r, _) = ui.allocate_exact_size(Vec2::splat(7.0), Sense::hover());
                                    ui.painter().circle_filled(r.center(), 3.5, dot_col);
                                    ui.label(RichText::new(st_txt).size(13.0).color(C_TEXT));
                                });
                            });
                    });
                });
            });

        // ==================== 2. FLAT 28px STATUS BAR ====================
        let bot_frame = egui::Frame::none()
            .fill(C_BAR_BG)
            .stroke(Stroke::new(1.0_f32, C_BORDER))
            .inner_margin(Margin::symmetric(12.0, 0.0));
        egui::TopBottomPanel::bottom("status_bar")
            .exact_height(28.0)
            .frame(bot_frame)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    let hint = lang.t(
                        "WASD/RF/QE 试飞 · 左键旋转 · 右键平移 · 滚轮缩放 · 双击聚焦",
                        "WASD/RF/QE Fly · L-Drag Orbit · R-Drag Pan · Scroll Zoom · Dbl-Click Focus",
                    );
                    ui.label(
                        RichText::new(format!("{}   |   {}", self.status_msg, hint))
                            .size(12.5)
                            .color(C_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "250 Hz RK4  |  {}×{} 4×MSAA  |  {:.0} FPS",
                                self.last_vp_res.0, self.last_vp_res.1, self.fps_ema
                            ))
                            .monospace()
                            .size(12.5)
                            .color(C_MUTED),
                        );
                    });
                });
            });

        // ==================== 3. SINGLE RIGHT DOCKED DETAILS INSPECTOR (UE5 / ISAAC SIM) ====================
        if self.show_inspector {
            let max_insp_w = (ctx.screen_rect().width() * 0.48).clamp(360.0, 560.0);
            self.inspector_width = self.inspector_width.clamp(316.0, max_insp_w);
            let panel_w = self.inspector_width;

            let insp_frame = egui::Frame::none()
                .fill(C_PANEL_BG)
                .stroke(Stroke::new(1.0_f32, C_BORDER))
                .inner_margin(Margin::ZERO);
            let panel_resp = egui::SidePanel::right("inspector_panel")
                .resizable(false)
                .exact_width(panel_w)
                .frame(insp_frame)
                .show(ctx, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;

                    // Flat 34px 2-Tab Bar with 2px bottom accent underline
                    let tab_w = (panel_w * 0.5).floor();
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        for (tab, zh, en) in [
                            (InspectorTab::CtrlVision, "控制与视觉", "Control & Vision"),
                            (InspectorTab::PlotsRotors, "遥测与电机", "Plots & Rotors"),
                        ] {
                            let active = self.inspector_tab == tab;
                            let (rect, resp) = ui.allocate_exact_size(Vec2::new(tab_w, 34.0), Sense::click());
                            if resp.clicked() {
                                self.inspector_tab = tab;
                            }
                            let bg = if active { C_PANEL_BG } else { C_TAB_OFF };
                            ui.painter().rect_filled(rect, Rounding::ZERO, bg);
                            ui.painter().line_segment(
                                [rect.left_bottom(), rect.right_bottom()],
                                Stroke::new(if active { 2.0_f32 } else { 1.0_f32 }, if active { C_ACCENT } else { C_BORDER }),
                            );
                            ui.painter().text(
                                rect.center(),
                                Align2::CENTER_CENTER,
                                lang.t(zh, en),
                                FontId::proportional(14.0),
                                if active { C_TEXT_HI } else { C_MUTED },
                            );
                        }
                    });

                    egui::ScrollArea::vertical()
                        .id_salt("inspector_main_scroll")
                        .auto_shrink([false, false])
                        .max_width(panel_w)
                        .show(ui, |ui| {
                        ui.set_max_width(panel_w);
                        ui.spacing_mut().item_spacing.y = 0.0;

                        match self.inspector_tab {
                            InspectorTab::CtrlVision => {
                                // Section 1: Control + Segmented Backend Switcher
                                let mut desired_backend = self.backend_mode;
                                section_header(ui, &mut self.sec_ctrl, lang.t("控制", "Control"), |ui| {
                                    egui::Frame::none()
                                        .fill(C_BG_DEEP)
                                        .stroke(Stroke::new(1.0_f32, C_BORDER_HI))
                                        .rounding(Rounding::same(2.0))
                                        .inner_margin(Margin::same(2.0))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 3.0;
                                                for (m, lbl) in [
                                                    (BackendMode::Wsl2Px4Sitl, "SITL"),
                                                    (BackendMode::MavlinkSoftPx4, "MAV"),
                                                    (BackendMode::ManualSoftPx4, lang.t("手控", "UI")),
                                                ] {
                                                    let on = self.backend_mode == m;
                                                    let btn = egui::Button::new(
                                                        RichText::new(lbl)
                                                            .size(12.5)
                                                            .color(if on { Color32::WHITE } else { C_MUTED }),
                                                    )
                                                    .fill(if on { C_ACCENT } else { Color32::TRANSPARENT })
                                                    .stroke(Stroke::NONE)
                                                    .rounding(Rounding::same(1.5))
                                                    .min_size(Vec2::new(0.0, 22.0));
                                                    if ui.add(btn).clicked() {
                                                        desired_backend = m;
                                                    }
                                                }
                                            });
                                        });
                                });
                                if desired_backend != self.backend_mode {
                                    self.switch_backend(desired_backend);
                                }
                                if self.sec_ctrl {
                                    self.render_control_properties(ctx, ui);
                                }

                                // Section 2: Onboard Vision (FPV RGB + D435i Depth)
                                section_header(ui, &mut self.sec_vision, lang.t("机载视觉", "Onboard Vision"), |ui| {
                                    ui.checkbox(&mut self.show_vision, RichText::new(lang.t("预览", "Live")).size(12.5).color(C_MUTED));
                                });
                                if self.sec_vision && self.show_vision {
                                    egui::Frame::none().inner_margin(Margin::symmetric(12.0, 10.0)).show(ui, |ui| {
                                        let avail = (ui.available_width() - 2.0).max(200.0);
                                        let w_img = ((avail - 10.0) * 0.5).floor().max(95.0);
                                        let h_img = (w_img * 0.75).min(130.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 10.0;
                                            ui.vertical(|ui| {
                                                ui.spacing_mut().item_spacing.y = 4.0;
                                                ui.label(RichText::new("FPV RGB").size(12.5).color(C_MUTED));
                                                let (rect, _) = ui.allocate_exact_size(Vec2::new(w_img, h_img), Sense::hover());
                                                ui.painter().rect_filled(rect, Rounding::same(2.0), C_TROUGH);
                                                if let Some(ref tex) = self.fpv_tex {
                                                    ui.painter().image(
                                                        tex.id(),
                                                        rect,
                                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                                        Color32::WHITE,
                                                    );
                                                }
                                                ui.painter().rect_stroke(rect, Rounding::same(2.0), Stroke::new(1.0_f32, C_BORDER_HI));
                                            });
                                            ui.vertical(|ui| {
                                                ui.spacing_mut().item_spacing.y = 4.0;
                                                ui.label(RichText::new("D435i (0.5–10m)").size(12.5).color(C_MUTED));
                                                let (rect, _) = ui.allocate_exact_size(Vec2::new(w_img, h_img), Sense::hover());
                                                ui.painter().rect_filled(rect, Rounding::same(2.0), C_TROUGH);
                                                if let Some(ref tex) = self.depth_tex {
                                                    ui.painter().image(
                                                        tex.id(),
                                                        rect,
                                                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                                                        Color32::WHITE,
                                                    );
                                                }
                                                ui.painter().rect_stroke(rect, Rounding::same(2.0), Stroke::new(1.0_f32, C_BORDER_HI));
                                            });
                                        });
                                    });
                                }

                                // Section 3: Compact Engineering Rotors
                                section_header(ui, &mut self.sec_motors, lang.t("电机转速", "Rotors"), |ui| {
                                    ui.label(RichText::new("rad/s").monospace().size(12.5).color(C_MUTED));
                                });
                                if self.sec_motors {
                                    self.render_rotors_table(ui);
                                }

                                // Section 4: Embedded Console Log (replaces black cmd/WSL popups!)
                                section_header(ui, &mut self.sec_state, lang.t("运行日志", "Console Log"), |ui| {
                                    if ui
                                        .add(
                                            egui::Button::new(RichText::new(lang.t("清空", "Clear")).size(12.0).color(C_MUTED))
                                                .fill(Color32::TRANSPARENT)
                                                .stroke(Stroke::NONE)
                                                .min_size(Vec2::new(0.0, 20.0)),
                                        )
                                        .clicked()
                                    {
                                        if let Ok(mut q) = self.app_logs.lock() {
                                            q.clear();
                                        }
                                    }
                                });
                                if self.sec_state {
                                    self.render_log_panel(ui);
                                }
                            }

                            InspectorTab::PlotsRotors => {
                                let mut open_plots = true;
                                section_header(ui, &mut open_plots, lang.t("遥测曲线", "Telemetry"), |_| {});
                                egui::Frame::none().inner_margin(Margin::symmetric(12.0, 10.0)).show(ui, |ui| {
                                    ui.spacing_mut().item_spacing.y = 6.0;
                                    let col_n = Color32::from_rgb(224, 108, 117);
                                    let col_e = Color32::from_rgb(152, 195, 121);
                                    let col_agl = Color32::from_rgb(97, 175, 239);
                                    let last_n = self.pos_buf[0].back().copied().unwrap_or(0.0);
                                    let last_e = self.pos_buf[1].back().copied().unwrap_or(0.0);
                                    let last_agl = self.pos_buf[2].back().copied().unwrap_or(0.0);

                                    ui.label(RichText::new(lang.t("位置 NED & 净高 AGL (m)", "Position NED & AGL (m)")).size(13.0).color(C_MUTED));
                                    render_inline_legend_row(
                                        ui,
                                        &[
                                            ("N", col_n, format!("{last_n:+.2}m")),
                                            ("E", col_e, format!("{last_e:+.2}m")),
                                            ("AGL", col_agl, format!("{last_agl:.2}m")),
                                        ],
                                    );
                                    let (pos_ymin, pos_ymax) = compute_pos_y_bounds(&self.pos_buf);
                                    Plot::new("plot_pos")
                                        .height(175.0)
                                        .include_y(pos_ymin)
                                        .include_y(pos_ymax)
                                        .y_axis_min_width(50.0)
                                        .y_grid_spacer(uniform_grid_spacer(nice_125_y_grid_spacer))
                                        .x_grid_spacer(uniform_grid_spacer(nice_125_x_grid_spacer))
                                        .y_axis_formatter(format_meters_tick)
                                        .x_axis_formatter(format_time_s_tick)
                                        .label_formatter(|name, val| {
                                            if name.is_empty() {
                                                format!("t = {:.2} s\n{:.2} m", val.x, val.y)
                                            } else {
                                                format!("{name}: {:+.2} m\nt = {:.2} s", val.y, val.x)
                                            }
                                        })
                                        .show(ui, |pui| {
                                            let pn: PlotPoints = self.t_buf.iter().zip(self.pos_buf[0].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let pe: PlotPoints = self.t_buf.iter().zip(self.pos_buf[1].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let alt: PlotPoints = self.t_buf.iter().zip(self.pos_buf[2].iter()).map(|(&t, &v)| [t, v]).collect();
                                            pui.line(Line::new(pn).name("N").color(col_n));
                                            pui.line(Line::new(pe).name("E").color(col_e));
                                            pui.line(Line::new(alt).name("AGL").color(col_agl));
                                        });

                                    ui.add_space(6.0);
                                    let col_roll = Color32::from_rgb(224, 108, 117);
                                    let col_pitch = Color32::from_rgb(229, 192, 123);
                                    let col_yaw = Color32::from_rgb(198, 120, 221);
                                    let last_r = self.rpy_buf[0].back().copied().unwrap_or(0.0);
                                    let last_p = self.rpy_buf[1].back().copied().unwrap_or(0.0);
                                    let last_y = self.rpy_buf[2].back().copied().unwrap_or(0.0);

                                    ui.label(RichText::new(lang.t("姿态 RPY (°)", "Attitude RPY (°)")).size(13.0).color(C_MUTED));
                                    render_inline_legend_row(
                                        ui,
                                        &[
                                            ("Roll", col_roll, format_angle_deg_value(last_r)),
                                            ("Pitch", col_pitch, format_angle_deg_value(last_p)),
                                            ("Yaw", col_yaw, format_angle_deg_value(last_y)),
                                        ],
                                    );
                                    let (rpy_ymin, rpy_ymax) = compute_rpy_y_bounds(&self.rpy_buf);
                                    Plot::new("plot_att")
                                        .height(175.0)
                                        .include_y(rpy_ymin)
                                        .include_y(rpy_ymax)
                                        .y_axis_min_width(50.0)
                                        .y_grid_spacer(uniform_grid_spacer(nice_125_y_grid_spacer))
                                        .x_grid_spacer(uniform_grid_spacer(nice_125_x_grid_spacer))
                                        .y_axis_formatter(format_angle_deg_tick)
                                        .x_axis_formatter(format_time_s_tick)
                                        .label_formatter(|name, val| {
                                            if name.is_empty() {
                                                format!("t = {:.2} s\n{}", val.x, format_angle_deg_value(val.y))
                                            } else {
                                                format!("{name}: {}\nt = {:.2} s", format_angle_deg_value(val.y), val.x)
                                            }
                                        })
                                        .show(ui, |pui| {
                                            let rl: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[0].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let pt: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[1].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let yw: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[2].iter()).map(|(&t, &v)| [t, v]).collect();
                                            pui.line(Line::new(rl).name("Roll").color(col_roll));
                                            pui.line(Line::new(pt).name("Pitch").color(col_pitch));
                                            pui.line(Line::new(yw).name("Yaw").color(col_yaw));
                                        });
                                });

                                section_header(ui, &mut self.sec_motors, lang.t("电机转速", "Rotors"), |ui| {
                                    ui.label(RichText::new("rad/s").monospace().size(12.5).color(C_MUTED));
                                });
                                if self.sec_motors {
                                    self.render_rotors_table(ui);
                                }
                            }
                        }
                    });
                });

            // Dedicated rock-solid left-edge splitter handle (1:1 cursor tracking, ZERO jelly bounce!)
            let prect = panel_resp.response.rect;
            let handle_rect = Rect::from_min_size(
                Pos2::new(prect.left() - 6.0, prect.top()),
                Vec2::new(12.0, prect.height()),
            );
            egui::Area::new(egui::Id::new("inspector_splitter_area"))
                .order(egui::Order::Foreground)
                .movable(false)
                .constrain(false)
                .interactable(true)
                .fixed_pos(handle_rect.min)
                .show(ctx, |ui| {
                    ui.set_min_size(handle_rect.size());
                    let resp = ui
                        .interact(handle_rect, egui::Id::new("inspector_splitter_drag"), Sense::drag())
                        .on_hover_cursor(egui::CursorIcon::ResizeHorizontal);
                    if resp.hovered() || resp.dragged() {
                        ui.painter().line_segment(
                            [Pos2::new(prect.left(), prect.top()), Pos2::new(prect.left(), prect.bottom())],
                            Stroke::new(2.0_f32, C_ACCENT),
                        );
                    }
                    if resp.dragged() {
                        if let Some(pos) = ctx.input(|i| i.pointer.latest_pos()) {
                            self.inspector_width = (ctx.screen_rect().right() - pos.x).clamp(316.0, max_insp_w);
                        }
                    }
                });
        }

        // ==================== 4. MAXIMUM-WIDTH UNOBSTRUCTED 3D VIEWPORT ====================
        let mut vp_rect_out = Rect::NOTHING;
        egui::CentralPanel::default()
            .frame(egui::Frame::none().fill(C_BG_DEEP))
            .show(ctx, |ui| {
                let vp_rect = ui.max_rect();
                vp_rect_out = vp_rect;

                // Interactive mouse controls (120+ FPS native Orbit / Pan / Zoom)
                let resp = ui.allocate_rect(vp_rect, Sense::click_and_drag());
                if resp.double_clicked() {
                    let pmj = ned_to_mujoco_pos(self.quad.state.pos_ned);
                    self.lookat = [pmj[0], pmj[1], pmj[2] + 0.2];
                    self.cam_dist = self.cam_dist.clamp(3.0, 7.5);
                }
                let drag = resp.drag_delta();
                if drag.length_sq() > 0.0 {
                    let shift = ui.input(|i| i.modifiers.shift);
                    if resp.dragged_by(egui::PointerButton::Primary) && !shift {
                        if !matches!(self.cam_mode, CameraMode::Follow | CameraMode::Orbit) {
                            self.cam_mode = CameraMode::Orbit;
                        }
                        self.cam_az = (self.cam_az - drag.x as f64 * 0.35).rem_euclid(360.0);
                        self.cam_el = (self.cam_el - drag.y as f64 * 0.30).clamp(-89.0, 89.0);
                    } else if resp.dragged_by(egui::PointerButton::Secondary)
                        || resp.dragged_by(egui::PointerButton::Middle)
                        || (resp.dragged_by(egui::PointerButton::Primary) && shift)
                    {
                        self.cam_mode = CameraMode::Orbit;
                        let az = self.cam_az.to_radians();
                        let el = self.cam_el.to_radians();
                        let fwd = [el.cos() * az.cos(), el.cos() * az.sin(), el.sin()];
                        let right_raw = [fwd[1], -fwd[0], 0.0];
                        let rn = (right_raw[0] * right_raw[0] + right_raw[1] * right_raw[1]).sqrt();
                        let right = if rn > 1e-6 {
                            [right_raw[0] / rn, right_raw[1] / rn, 0.0]
                        } else {
                            [0.0, 1.0, 0.0]
                        };
                        let up = [
                            right[1] * fwd[2] - right[2] * fwd[1],
                            right[2] * fwd[0] - right[0] * fwd[2],
                            right[0] * fwd[1] - right[1] * fwd[0],
                        ];
                        let ps = self.cam_dist * 0.0020;
                        for k in 0..3 {
                            self.lookat[k] += (-drag.x as f64 * ps) * right[k] + (drag.y as f64 * ps) * up[k];
                        }
                    }
                }
                if resp.hovered() {
                    let scroll_y = ui.input(|i| i.raw_scroll_delta.y);
                    if scroll_y.abs() > 0.0 {
                        if !matches!(self.cam_mode, CameraMode::Follow | CameraMode::Orbit) {
                            self.cam_mode = CameraMode::Orbit;
                        }
                        self.cam_dist = (self.cam_dist * 0.88_f64.powf(scroll_y as f64 / 40.0)).clamp(1.0, 45.0);
                    }
                }

                // Render native 1:1 HiDPI physical-pixel 3D viewport (4x MSAA)
                let (cam_int, lookat, dist, az, el) = match self.cam_mode {
                    CameraMode::Overview => (1, self.lookat, self.cam_dist, self.cam_az, self.cam_el),
                    CameraMode::Fpv => (2, self.lookat, self.cam_dist, self.cam_az, self.cam_el),
                    CameraMode::Chase => (0, self.chase_lookat, 2.6, self.chase_yaw, -18.0),
                    CameraMode::Follow | CameraMode::Orbit => (0, self.lookat, self.cam_dist, self.cam_az, self.cam_el),
                };
                let ppp = ctx.pixels_per_point() as f64;
                let phys_w = (vp_rect.width().max(240.0) as f64 * ppp).round();
                let phys_h = (vp_rect.height().max(180.0) as f64 * ppp).round();

                if let Ok(mut guard) = self.mj.lock() {
                    if let Some(ref mut sim) = *guard {
                        let (max_w, max_h) = sim.offscreen_max();
                        let scale = (max_w as f64 / phys_w).min(max_h as f64 / phys_h).min(1.0);
                        let rw = ((phys_w * scale).round() as usize).clamp(256, max_w);
                        let rh = ((phys_h * scale).round() as usize).clamp(192, max_h);
                        self.last_vp_res = (rw, rh);
                        let tex_opt = if scale >= 0.999 {
                            TextureOptions::NEAREST
                        } else {
                            TextureOptions::LINEAR
                        };
                        if let Some(rgb) = sim.render_viewport_rgb(rw, rh, cam_int, lookat, dist, az, el, self.show_collision) {
                            let cimg = rgb_to_color_image(&rgb, rw, rh);
                            match &mut self.vp_tex {
                                Some(tex) => tex.set(cimg, tex_opt),
                                None => self.vp_tex = Some(ctx.load_texture("vp_main", cimg, tex_opt)),
                            }
                        }
                    }
                }
                if let Some(ref tex) = self.vp_tex {
                    ui.painter().image(
                        tex.id(),
                        vp_rect,
                        Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }

                // Top-Left Clean 2-Line UE5 Viewport Stats (comfortable 13px monospace)
                let st = self.quad.state;
                let rpy = st.euler_rpy();
                let agl = (-st.pos_ned[2] - self.spec.landing_gear_height).max(0.0);
                let alert = if st.crashed {
                    format!("  |  {} [{}]", lang.t("撞机(请重置)", "CRASHED"), self.last_hit_name)
                } else if !self.last_hit_name.is_empty() {
                    format!("  |  HIT [{}]", self.last_hit_name)
                } else {
                    String::new()
                };
                let line1 = format!(
                    "{}  |  {:.0} FPS  |  AGL {:.2} m  |  {:.1} V{}",
                    self.spec.name.to_uppercase(),
                    self.fps_ema,
                    agl,
                    st.battery_voltage,
                    alert
                );
                let line2 = format!(
                    "NED [{:+6.2}, {:+6.2}, {:+6.2}]   RPY [{:+5.1}, {:+5.1}, {:+5.1}]°",
                    st.pos_ned[0],
                    st.pos_ned[1],
                    st.pos_ned[2],
                    rpy[0].to_degrees(),
                    rpy[1].to_degrees(),
                    rpy[2].to_degrees()
                );
                let font_m = FontId::monospace(13.0);
                let g1 = ui.painter().layout_no_wrap(line1, font_m.clone(), if alert.is_empty() { C_TEXT_HI } else { C_ERR });
                let g2 = ui.painter().layout_no_wrap(line2, font_m, Color32::from_rgb(212, 212, 212));
                let box_w = g1.size().x.max(g2.size().x) + 20.0;
                let box_h = g1.size().y + g2.size().y + 14.0;
                let stat_rect = Rect::from_min_size(vp_rect.min + Vec2::new(12.0, 10.0), Vec2::new(box_w, box_h));
                ui.painter().rect_filled(
                    stat_rect,
                    Rounding::same(2.0),
                    Color32::from_rgba_unmultiplied(18, 18, 18, 196),
                );
                ui.painter().galley(stat_rect.min + Vec2::new(10.0, 6.0), g1, C_TEXT_HI);
                ui.painter().galley(stat_rect.min + Vec2::new(10.0, 6.0 + 18.0), g2, C_TEXT);
            });

        // Top-Right Slim Flat UE5 Viewport Camera Toolbar (comfortable 13px text)
        if vp_rect_out.width() > 100.0 {
            egui::Area::new(Id::new("vp_cam_toolbar"))
                .order(Order::Foreground)
                .fixed_pos(Pos2::new(vp_rect_out.max.x - 12.0, vp_rect_out.min.y + 10.0))
                .pivot(Align2::RIGHT_TOP)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(27, 27, 27, 236))
                        .stroke(Stroke::new(1.0_f32, C_BORDER_HI))
                        .rounding(Rounding::same(2.0))
                        .inner_margin(Margin::symmetric(6.0, 4.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 4.0;
                                for (m, zh, en) in [
                                    (CameraMode::Follow, "跟随", "Follow"),
                                    (CameraMode::Orbit, "自由", "Orbit"),
                                    (CameraMode::Overview, "俯瞰", "Top"),
                                    (CameraMode::Chase, "尾随", "Chase"),
                                    (CameraMode::Fpv, "机载", "FPV"),
                                ] {
                                    let on = self.cam_mode == m;
                                    let btn = egui::Button::new(
                                        RichText::new(lang.t(zh, en))
                                            .size(13.0)
                                            .color(if on { Color32::WHITE } else { C_TEXT }),
                                    )
                                    .fill(if on { C_ACCENT } else { Color32::TRANSPARENT })
                                    .stroke(Stroke::NONE)
                                    .rounding(Rounding::same(2.0))
                                    .min_size(Vec2::new(0.0, 24.0));
                                    if ui.add(btn).clicked() {
                                        self.cam_mode = m;
                                        if m == CameraMode::Chase {
                                            self.chase_yaw = -self.quad.state.euler_rpy()[2].to_degrees();
                                        }
                                    }
                                }
                                ui.separator();
                                if ui
                                    .add(
                                        egui::Button::new(RichText::new(lang.t("聚焦", "Focus")).size(13.0).color(C_MUTED))
                                            .fill(Color32::TRANSPARENT)
                                            .stroke(Stroke::NONE)
                                            .min_size(Vec2::new(0.0, 24.0)),
                                    )
                                    .clicked()
                                {
                                    let pmj = ned_to_mujoco_pos(self.quad.state.pos_ned);
                                    self.lookat = [pmj[0], pmj[1], pmj[2] + 0.2];
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(lang.t("碰撞体", "Col"))
                                                .size(13.0)
                                                .color(if self.show_collision { Color32::WHITE } else { C_MUTED }),
                                        )
                                        .fill(if self.show_collision { C_BTN_HOV } else { Color32::TRANSPARENT })
                                        .stroke(Stroke::NONE)
                                        .rounding(Rounding::same(2.0))
                                        .min_size(Vec2::new(0.0, 24.0)),
                                    )
                                    .clicked()
                                {
                                    self.show_collision = !self.show_collision;
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(lang.t("撞机", "Crash"))
                                                .size(13.0)
                                                .color(if self.crash_physics { C_OK } else { C_MUTED }),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(Stroke::NONE)
                                        .min_size(Vec2::new(0.0, 24.0)),
                                    )
                                    .clicked()
                                {
                                    self.crash_physics = !self.crash_physics;
                                }
                            });
                        });
                });
        }

        ctx.request_repaint();
    }

    fn on_exit(&mut self, _gl: Option<&egui_glow::glow::Context>) {
        if let Some(mut c) = self.demo_child.take() {
            let _ = c.kill();
        }
        self.mav_server.stop();
        self.stop_sitl_worker();
        PX4HilBridge::stop_owned_wsl_px4(&mut self.wsl_proc);
        if let Ok(mut guard) = self.mj.lock() {
            if let Some(ref mut sim) = *guard {
                sim.free_gl();
            }
            *guard = None;
        }
    }
}

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default()
        .with_title("HeavenJo — Native Rust MuJoCo Quadrotor Studio")
        .with_inner_size([1440.0, 860.0])
        .with_min_inner_size([1020.0, 640.0]);
    if let Some(icon) = load_window_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }
    let options = eframe::NativeOptions {
        viewport,
        depth_buffer: 24,
        multisampling: 4,
        ..Default::default()
    };
    eframe::run_native("HeavenJo", options, Box::new(|cc| Ok(Box::new(HeavenJoApp::new(cc)))))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_mark(value: f64, step_size: f64) -> GridMark {
        GridMark { value, step_size }
    }

    #[test]
    fn test_rpy_tick_formatter_zero_small_and_normal_scales() {
        // Zero must always render cleanly as "0°" (never "-0°" or "0.00000000000000")
        assert_eq!(format_angle_deg_tick(mk_mark(0.0, 1e-14), &(-1e-13..=1e-13)), "0°");
        assert_eq!(format_angle_deg_tick(mk_mark(-0.0, 0.5), &(-1.0..=1.0)), "0°");
        assert_eq!(format_angle_deg_tick(mk_mark(1e-15, 0.1), &(-1.0..=1.0)), "0°");

        // Tiny real non-zero scale uses compact scientific notation with distinct ticks
        let t_neg = format_angle_deg_tick(mk_mark(-2.0e-4, 2.0e-4), &(-5.0e-4..=5.0e-4));
        let t_zero = format_angle_deg_tick(mk_mark(0.0, 2.0e-4), &(-5.0e-4..=5.0e-4));
        let t_pos = format_angle_deg_tick(mk_mark(2.0e-4, 2.0e-4), &(-5.0e-4..=5.0e-4));
        assert_eq!(t_zero, "0°");
        assert_ne!(t_neg, t_zero);
        assert_ne!(t_pos, t_zero);
        assert!(t_neg.contains("e-4") && t_pos.contains("e-4"));
        assert!(t_neg.len() <= 12 && t_pos.len() <= 12);

        // Small decimal, half-step, and normal angles are exact, distinct, and carry unit
        assert_eq!(format_angle_deg_tick(mk_mark(0.05, 0.05), &(-0.1..=0.1)), "0.05°");
        assert_eq!(format_angle_deg_tick(mk_mark(0.025, 0.025), &(-0.06..=0.06)), "0.025°");
        assert_eq!(format_angle_deg_tick(mk_mark(-0.5, 0.5), &(-1.0..=1.0)), "-0.5°");
        assert_eq!(format_angle_deg_tick(mk_mark(15.0, 5.0), &(-20.0..=20.0)), "15°");
        assert_eq!(format_time_s_tick(mk_mark(2.5, 2.5), &(0.0..=10.0)), "2.5s");

        // 1-2-5 grid spacer always places non-zero labeled ticks inside small spans like [-0.057, +0.057]
        let steps = nice_125_y_grid_spacer(GridInput {
            bounds: (-0.057, 0.057),
            base_step_size: 0.001,
        });
        assert!((steps[1] - 0.05).abs() < 1e-9 || (steps[1] - 0.02).abs() < 1e-9, "Unexpected step: {:?}", steps);
        assert!(steps[1] < 0.057, "Major tick step must fit inside [-0.057, +0.057]: {:?}", steps);
    }

    #[test]
    fn test_rpy_y_bounds_and_source_data_fidelity() {
        // 1. All-zero & floating-point noise (< 1e-9 deg) -> clean symmetric [-1°, +1°]
        let zeros = [
            VecDeque::from(vec![0.0, 1e-14, -2e-14, 0.0]),
            VecDeque::from(vec![0.0, -1e-15, 0.0, 1e-15]),
            VecDeque::from(vec![0.0; 4]),
        ];
        assert_eq!(compute_rpy_y_bounds(&zeros), (-1.0, 1.0));

        // 2. Near-zero small real ripple (0.04 deg) -> symmetric padded bounds framing true peak
        let small = [
            VecDeque::from(vec![0.0, 0.04, -0.02]),
            VecDeque::from(vec![0.0, 0.01, -0.01]),
            VecDeque::from(vec![0.0, 0.0, 0.0]),
        ];
        let (lo_s, hi_s) = compute_rpy_y_bounds(&small);
        assert!(lo_s < -0.04 && hi_s > 0.04 && hi_s < 0.06, "Unexpected small bounds: ({lo_s}, {hi_s})");

        // 3. Real simulated roll maneuver: plotted RPY values match Quad6DoF source telemetry bit-for-bit
        let spec = AirframeSpec::x500();
        let mut quad = Quad6DoF::new(spec.clone());
        let mut ctrl = SoftPX4Controller::new(&spec);
        quad.reset([0.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
        ctrl.reset(0.0);
        let mut rpy_buf = [VecDeque::new(), VecDeque::new(), VecDeque::new()];
        let mut src_peak_roll = 0.0_f64;
        let act = [spec.hover_thrust_norm(), 12.0_f64.to_radians(), 0.0, 0.0, f64::NAN];
        for i in 0..250 {
            let u = ctrl.compute_motor_commands(&quad.state, &act, ControlMode::Attitude, 0.004);
            quad.step(&u, 0.004);
            if i % 12 == 0 {
                let rpy = quad.state.euler_rpy();
                let r_deg = rpy[0].to_degrees();
                src_peak_roll = src_peak_roll.max(r_deg.abs());
                rpy_buf[0].push_back(r_deg);
                rpy_buf[1].push_back(rpy[1].to_degrees());
                rpy_buf[2].push_back(rpy[2].to_degrees());
            }
        }
        let plotted_peak_roll = rpy_buf[0].iter().copied().map(f64::abs).fold(0.0_f64, f64::max);
        assert!((plotted_peak_roll - src_peak_roll).abs() < 1e-12);
        assert!(plotted_peak_roll > 8.0, "Expected >8 deg roll response, got {plotted_peak_roll}");
        let (lo_n, hi_n) = compute_rpy_y_bounds(&rpy_buf);
        assert!(lo_n <= 0.0 && hi_n >= plotted_peak_roll, "Bounds ({lo_n}, {hi_n}) failed to frame peak {plotted_peak_roll}");
    }

    #[test]
    fn test_manual_attitude_preserves_005_deg_on_blur_display_and_recommit() {
        let mut val = 0.0_f64;
        let mut text = "0.05".to_string();

        // First commit (blur): preserves exact 0.05 and displays "0.05"
        commit_setpoint_text(&mut val, &mut text, -45.0, 45.0, 2);
        assert!((val - 0.05).abs() < 1e-12, "Expected 0.05 after blur, got {val}");
        assert_eq!(text, "0.05");

        // Second commit (re-focus & blur / Enter without editing): must remain exact 0.05
        commit_setpoint_text(&mut val, &mut text, -45.0, 45.0, 2);
        assert!((val - 0.05).abs() < 1e-12, "Expected 0.05 after recommit, got {val}");
        assert_eq!(text, "0.05");

        // Negative & finer precision (e.g. -0.05 and 0.005) also round-trip losslessly
        let mut val_neg = 0.0_f64;
        let mut text_neg = "-0.05".to_string();
        commit_setpoint_text(&mut val_neg, &mut text_neg, -45.0, 45.0, 2);
        assert!((val_neg + 0.05).abs() < 1e-12);
        assert_eq!(text_neg, "-0.05");
        commit_setpoint_text(&mut val_neg, &mut text_neg, -45.0, 45.0, 2);
        assert!((val_neg + 0.05).abs() < 1e-12);

        let mut val_fine = 0.0_f64;
        let mut text_fine = "0.005".to_string();
        commit_setpoint_text(&mut val_fine, &mut text_fine, -45.0, 45.0, 1);
        assert!((val_fine - 0.005).abs() < 1e-12);
        assert_eq!(text_fine, "0.005");
        commit_setpoint_text(&mut val_fine, &mut text_fine, -45.0, 45.0, 1);
        assert!((val_fine - 0.005).abs() < 1e-12);
    }
}
