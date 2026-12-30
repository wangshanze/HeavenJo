//! HeavenJo Native Rust Desktop Studio (`HeavenJo.exe`).
//! Industrial UE5 / NVIDIA Isaac Sim matte-charcoal layout with native 1:1 HiDPI 4x MSAA MuJoCo viewport.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod i18n;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui;
use egui::{
    Align2, Color32, ColorImage, FontId, Id, Margin, Order, Pos2, Rect, RichText, Rounding, Sense, Stroke,
    TextureHandle, TextureOptions, Vec2,
};
use egui_plot::{Legend, Line, Plot, PlotPoints};

use heavenjo_core::frames::{ned_to_mujoco_pos, GRAVITY};
use heavenjo_core::{
    AirframeSpec, ControlMode, FlightFsm, PX4HilBridge, Quad6DoF, SoftPX4Controller, VirtualPX4Server,
};
use heavenjo_sim::MujocoSim;
use i18n::Lang;

// ==================== UE5 / NVIDIA Isaac Sim Neutral Matte Charcoal Tokens ====================
const C_BG_DEEP: Color32 = Color32::from_rgb(21, 21, 21); // #151515
const C_BAR_BG: Color32 = Color32::from_rgb(29, 29, 29); // #1D1D1D
const C_PANEL_BG: Color32 = Color32::from_rgb(30, 30, 30); // #1E1E1E
const C_TAB_OFF: Color32 = Color32::from_rgb(24, 24, 24); // #181818
const C_SEC_HDR: Color32 = Color32::from_rgb(38, 38, 38); // #262626
const C_INPUT_BG: Color32 = Color32::from_rgb(18, 18, 18); // #121212
const C_TROUGH: Color32 = Color32::from_rgb(11, 11, 11); // #0B0B0B
const C_BTN_BG: Color32 = Color32::from_rgb(39, 39, 39); // #272727
const C_BTN_HOV: Color32 = Color32::from_rgb(49, 49, 49); // #313131
const C_BORDER: Color32 = Color32::from_rgb(46, 46, 46); // #2E2E2E
const C_BORDER_HI: Color32 = Color32::from_rgb(56, 56, 56); // #383838
const C_TEXT: Color32 = Color32::from_rgb(220, 220, 220); // #DCDCDC
const C_TEXT_HI: Color32 = Color32::from_rgb(242, 242, 242); // #F2F2F2
const C_MUTED: Color32 = Color32::from_rgb(142, 142, 142); // #8E8E8E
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

fn flat_button(ui: &mut egui::Ui, text: &str, active: bool) -> egui::Response {
    let fill = if active { C_ACCENT } else { C_BTN_BG };
    let stroke_col = if active { Color32::from_rgb(59, 134, 255) } else { C_BORDER_HI };
    let txt_col = if active { Color32::WHITE } else { C_TEXT };
    ui.add(
        egui::Button::new(RichText::new(text).size(12.0).color(txt_col))
            .fill(fill)
            .stroke(Stroke::new(1.0_f32, stroke_col))
            .rounding(Rounding::same(2.0))
            .min_size(Vec2::new(0.0, 22.0)),
    )
}

fn section_header(
    ui: &mut egui::Ui,
    open: &mut bool,
    title: &str,
    right_slot: impl FnOnce(&mut egui::Ui),
) {
    let frame = egui::Frame::none()
        .fill(C_SEC_HDR)
        .stroke(Stroke::new(1.0_f32, C_BORDER))
        .inner_margin(Margin::symmetric(8.0, 4.0));
    frame.show(ui, |ui| {
        ui.set_min_width(ui.available_width());
        ui.horizontal(|ui| {
            let arrow = if *open { "▾" } else { "▸" };
            let lbl = RichText::new(format!("{arrow}  {title}")).size(12.0).strong().color(C_TEXT_HI);
            if ui.add(egui::Label::new(lbl).sense(Sense::click())).clicked() {
                *open = !*open;
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), right_slot);
        });
    });
}

struct HeavenJoApp {
    lang: Lang,
    airframe: String,
    scene: String,
    spec: AirframeSpec,
    quad: Quad6DoF,
    ctrl: SoftPX4Controller,
    mj: Arc<Mutex<Option<MujocoSim>>>,

    // Networking
    backend_mode: BackendMode,
    mav_server: VirtualPX4Server,
    hil_bridge: PX4HilBridge,
    wsl_path: String,
    status_msg: String,

    // Flight control state
    running: bool,
    speed_mult: usize,
    control_mode: ControlMode,
    sp: [f64; 4],
    manual_landing: bool,
    crash_physics: bool,
    show_collision: bool,
    last_hit_name: String,

    // UE5 / Isaac Sim Single-Right Inspector state
    show_inspector: bool,
    inspector_tab: InspectorTab,
    sec_ctrl: bool,
    sec_vision: bool,
    sec_motors: bool,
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

        let now = Instant::now();
        let init_mj = ned_to_mujoco_pos(quad.state.pos_ned);
        Self {
            lang: Lang::Zh,
            airframe,
            scene,
            spec,
            quad,
            ctrl,
            mj: Arc::new(Mutex::new(mj_opt)),
            backend_mode: BackendMode::ManualSoftPx4,
            mav_server: VirtualPX4Server::new(14540, 14580),
            hil_bridge: PX4HilBridge::new(4560),
            wsl_path: "~/PX4-Autopilot".to_string(),
            status_msg,
            running: true,
            speed_mult: 1,
            control_mode: ControlMode::Position,
            sp: [1.0, 0.0, -1.5, 0.0],
            manual_landing: false,
            crash_physics: true,
            show_collision: false,
            last_hit_name: String::new(),
            show_inspector: true,
            inspector_tab: InspectorTab::CtrlVision,
            sec_ctrl: true,
            sec_vision: true,
            sec_motors: true,
            show_vision: true,
            cam_mode: CameraMode::Follow,
            lookat: [init_mj[0], init_mj[1], init_mj[2] + 0.4],
            cam_dist: 6.2,
            cam_az: 148.0,
            cam_el: -22.0,
            chase_lookat: [init_mj[0], init_mj[1], init_mj[2] + 0.18],
            chase_yaw: 0.0,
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
        }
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
                    .entry(egui::FontFamily::Proportional)
                    .or_default()
                    .insert(0, "cjk".to_owned());
                fonts
                    .families
                    .entry(egui::FontFamily::Monospace)
                    .or_default()
                    .push("cjk".to_owned());
                break;
            }
        }
        ctx.set_fonts(fonts);

        // UE5 / NVIDIA Isaac Sim Neutral Matte Charcoal Visuals (zero blue tint, crisp 2px corners)
        let mut style = (*ctx.style()).clone();
        style.spacing.item_spacing = Vec2::new(6.0, 4.0);
        style.spacing.button_padding = Vec2::new(7.0, 2.5);
        style.spacing.interact_size = Vec2::new(36.0, 20.0);
        style.spacing.combo_height = 200.0;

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
        v.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(76, 76, 76));
        v.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, C_TEXT_HI);
        v.widgets.hovered.rounding = Rounding::same(2.0);

        v.widgets.active.bg_fill = C_ACCENT;
        v.widgets.active.weak_bg_fill = C_ACCENT;
        v.widgets.active.bg_stroke = Stroke::new(1.0_f32, Color32::from_rgb(80, 148, 255));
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

    fn reload_sim(&mut self) {
        self.spec = AirframeSpec::from_name(&self.airframe).unwrap_or_else(AirframeSpec::x500);
        self.quad = Quad6DoF::new(self.spec.clone());
        self.ctrl = SoftPX4Controller::new(&self.spec);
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
                    self.status_msg = format!("{} ({}) · {}", self.spec.name, self.spec.px4_airframe_id, self.scene);
                }
                Err(e) => self.status_msg = format!("Load error: {e}"),
            }
        }

        let pmj = ned_to_mujoco_pos(self.quad.state.pos_ned);
        self.lookat = [pmj[0], pmj[1], pmj[2] + 0.4];
        self.chase_lookat = [pmj[0], pmj[1], pmj[2] + 0.18];
        self.chase_yaw = 0.0;
        self.clear_plots();
        self.reset_setpoints_for_mode(self.control_mode);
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
            ControlMode::Attitude => [self.spec.hover_throttle(), 0.0, 0.0, yaw_deg],
            ControlMode::Ctbr => [GRAVITY, 0.0, 0.0, 0.0],
            _ => [0.0; 4],
        };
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

    fn switch_backend(&mut self, new_mode: BackendMode) {
        if new_mode == self.backend_mode {
            return;
        }
        if self.backend_mode == BackendMode::MavlinkSoftPx4 {
            self.mav_server.stop();
        } else if self.backend_mode == BackendMode::Wsl2Px4Sitl {
            self.hil_bridge.stop();
        }
        self.backend_mode = new_mode;
        match new_mode {
            BackendMode::ManualSoftPx4 => {}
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
                if let Err(e) = self.mav_server.start() {
                    self.status_msg = format!("MAVLink UDP error: {e}");
                }
            }
            BackendMode::Wsl2Px4Sitl => {
                self.quad.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
                self.clear_plots();
                if let Err(e) = self.hil_bridge.start() {
                    self.status_msg = format!("SITL TCP :4560 error: {e}");
                }
            }
        }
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
            }
            BackendMode::MavlinkSoftPx4 => {
                let p = self.quad.state.pos_ned;
                self.mav_server.armed = true;
                self.mav_server.takeoff_target_ned = [p[0], p[1], -1.5];
                self.mav_server.hold_yaw = self.quad.state.euler_rpy()[2];
                self.mav_server.fsm = FlightFsm::Takeoff;
            }
            BackendMode::Wsl2Px4Sitl => {}
        }
    }

    fn quick_hover(&mut self) {
        self.manual_landing = false;
        match self.backend_mode {
            BackendMode::ManualSoftPx4 if self.quad.state.armed => {
                self.control_mode = ControlMode::Position;
                let p = self.quad.state.pos_ned;
                self.sp = [p[0], p[1], p[2].min(-0.4), self.quad.state.euler_rpy()[2].to_degrees()];
            }
            BackendMode::MavlinkSoftPx4 => {
                let p = self.quad.state.pos_ned;
                self.mav_server.armed = true;
                self.mav_server.hold_pos_ned = [p[0], p[1], p[2].min(-0.5)];
                self.mav_server.hold_yaw = self.quad.state.euler_rpy()[2];
                self.mav_server.fsm = FlightFsm::Hold;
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
            }
            BackendMode::MavlinkSoftPx4 => {
                self.mav_server.fsm = FlightFsm::Land;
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
    }

    fn step_simulation(&mut self, dt_wall: f64) {
        if !self.running {
            return;
        }
        let dt_phys = 0.004;
        match self.backend_mode {
            BackendMode::Wsl2Px4Sitl => {
                for _ in 0..4 {
                    let (u, armed, ok) = self.hil_bridge.exchange_step(&self.quad.state);
                    if !ok {
                        break;
                    }
                    self.quad.state.armed = armed;
                    self.quad.step(u, dt_phys);
                }
            }
            BackendMode::MavlinkSoftPx4 | BackendMode::ManualSoftPx4 => {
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
                            self.ctrl.compute_motor_commands(&self.quad.state, act, mode, dt_phys)
                        } else {
                            [0.0; 4]
                        }
                    } else {
                        if self.manual_landing && self.quad.state.on_ground && self.quad.state.vel_ned[2].abs() < 0.15 {
                            self.quad.state.armed = false;
                            self.manual_landing = false;
                        }
                        if self.quad.state.armed {
                            let act = self.manual_action_vec();
                            self.ctrl.compute_motor_commands(&self.quad.state, act, self.control_mode, dt_phys)
                        } else {
                            [0.0; 4]
                        }
                    };
                    self.quad.step(u, dt_phys);
                    self.phys_accum -= dt_phys;
                    steps += 1;
                }
            }
        }

        // Sync pose & exact collision response
        if let Ok(mut guard) = self.mj.lock() {
            if let Some(ref mut sim) = *guard {
                sim.sync_pose_ned(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned);
                if let Some(hit) = sim.get_collision(true) {
                    self.last_hit_name = hit.obstacle;
                    if self.crash_physics {
                        self.quad.apply_collision_impulse(hit.normal_ned, hit.penetration_m, 0.35, true);
                        if self.backend_mode == BackendMode::MavlinkSoftPx4 {
                            self.mav_server.armed = false;
                            self.mav_server.fsm = FlightFsm::Disarmed;
                        }
                        sim.sync_pose_ned(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned);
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
        let names = ["M0 FR", "M1 RL", "M2 FL", "M3 RR"];
        egui::Frame::none().inner_margin(Margin::symmetric(10.0, 8.0)).show(ui, |ui| {
            let w_total = ui.available_width();
            for (idx, name) in names.iter().enumerate() {
                let wv = self.quad.state.motor_omega[idx] as f32;
                let frac = (wv / max_w).clamp(0.0, 1.0);
                ui.horizontal(|ui| {
                    ui.add_sized([46.0, 16.0], egui::Label::new(RichText::new(*name).monospace().size(11.5).color(C_MUTED)));
                    let bar_w = (w_total - 96.0).max(60.0);
                    let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 7.0), Sense::hover());
                    ui.painter().rect(rect, Rounding::same(1.0), C_TROUGH, Stroke::new(1.0_f32, C_BORDER));
                    if frac > 0.001 {
                        let fill_rect = Rect::from_min_size(rect.min, Vec2::new(rect.width() * frac, rect.height()));
                        ui.painter().rect_filled(fill_rect, Rounding::same(1.0), C_ACCENT);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(RichText::new(format!("{wv:4.0}")).monospace().size(11.5).color(C_TEXT));
                    });
                });
            }
        });
    }

    fn render_control_properties(&mut self, ui: &mut egui::Ui) {
        let lang = self.lang;
        egui::Frame::none().inner_margin(Margin::symmetric(10.0, 8.0)).show(ui, |ui| {
            match self.backend_mode {
                BackendMode::MavlinkSoftPx4 => {
                    egui::Grid::new("mav_props").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                        ui.label(RichText::new("Endpoint").size(11.5).color(C_MUTED));
                        ui.label(RichText::new("udp:0.0.0.0:14540").monospace().size(11.5).color(C_TEXT_HI));
                        ui.end_row();
                        ui.label(RichText::new(lang.t("状态", "State")).size(11.5).color(C_MUTED));
                        ui.label(RichText::new(self.mav_server.fsm.as_str()).monospace().size(11.5).color(C_MAV));
                        ui.end_row();
                    });
                }
                BackendMode::Wsl2Px4Sitl => {
                    egui::Grid::new("sitl_props").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                        ui.label(RichText::new("Lockstep").size(11.5).color(C_MUTED));
                        let (st_txt, st_col) = if self.hil_bridge.connected {
                            (lang.t("TCP :4560 已连接", "TCP :4560 Linked"), C_OK)
                        } else {
                            (lang.t("TCP :4560 等待中", "TCP :4560 Waiting"), C_WARN)
                        };
                        ui.label(RichText::new(st_txt).size(11.5).color(st_col));
                        ui.end_row();
                    });
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let w = (ui.available_width() - 82.0).max(90.0);
                        ui.add_sized([w, 22.0], egui::TextEdit::singleline(&mut self.wsl_path).font(FontId::monospace(11.5)));
                        if flat_button(ui, lang.t("启动 WSL2", "Launch WSL"), true).clicked() {
                            match self.hil_bridge.launch_wsl2_px4_sitl(&self.wsl_path) {
                                Ok(msg) | Err(msg) => self.status_msg = msg,
                            }
                        }
                    });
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
                    let val_w = (ui.available_width() * 0.56).max(115.0);
                    egui::Grid::new("ctrl_props")
                        .num_columns(2)
                        .spacing([8.0, 5.0])
                        .min_col_width(82.0)
                        .show(ui, |ui| {
                            ui.label(RichText::new(lang.t("模式", "Mode")).size(11.5).color(C_MUTED));
                            egui::ComboBox::from_id_salt("cm_cmb")
                                .width(val_w)
                                .selected_text(RichText::new(cm_name(self.control_mode)).monospace().size(11.5))
                                .show_ui(ui, |ui| {
                                    for c in [ControlMode::Position, ControlMode::Velocity, ControlMode::Attitude, ControlMode::Ctbr] {
                                        ui.selectable_value(&mut cm, c, cm_name(c));
                                    }
                                });
                            ui.end_row();
                            if cm != self.control_mode {
                                self.reset_setpoints_for_mode(cm);
                            }

                            let rows: [(&str, &str, f64, f64, f64, usize); 4] = match self.control_mode {
                                ControlMode::Position => [
                                    ("X (N)", " m", -20.0, 30.0, 0.05, 2),
                                    ("Y (E)", " m", -20.0, 20.0, 0.05, 2),
                                    ("Z (D)", " m", -12.0, -0.15, 0.05, 2),
                                    ("Yaw", " °", -180.0, 180.0, 1.0, 1),
                                ],
                                ControlMode::Velocity => [
                                    ("Vx", " m/s", -8.0, 8.0, 0.1, 2),
                                    ("Vy", " m/s", -8.0, 8.0, 0.1, 2),
                                    ("Vz", " m/s", -3.0, 1.5, 0.1, 2),
                                    ("Yaw r", " °/s", -120.0, 120.0, 2.0, 1),
                                ],
                                ControlMode::Attitude => [
                                    ("Thrust", "", 0.0, 1.0, 0.01, 2),
                                    ("Roll", " °", -45.0, 45.0, 0.5, 1),
                                    ("Pitch", " °", -45.0, 45.0, 0.5, 1),
                                    ("Yaw", " °", -180.0, 180.0, 1.0, 1),
                                ],
                                _ => [
                                    ("Thrust c", " m/s²", 0.0, self.spec.max_specific_thrust(), 0.1, 2),
                                    ("ωx", " °/s", -180.0, 180.0, 2.0, 1),
                                    ("ωy", " °/s", -180.0, 180.0, 2.0, 1),
                                    ("ωz", " °/s", -120.0, 120.0, 2.0, 1),
                                ],
                            };

                            for (i, (lbl, suffix, lo, hi, spd, dec)) in rows.into_iter().enumerate() {
                                ui.label(RichText::new(lbl).size(11.5).color(C_MUTED));
                                ui.add_sized(
                                    [val_w, 20.0],
                                    egui::DragValue::new(&mut self.sp[i])
                                        .range(lo..=hi)
                                        .speed(spd)
                                        .fixed_decimals(dec)
                                        .suffix(suffix),
                                );
                                ui.end_row();
                            }
                        });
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

        self.handle_keyboard_flight(ctx, dt_wall);
        self.step_simulation(dt_wall);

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

        // ==================== 1. FLAT 34px INDUSTRIAL TOP TOOLBAR ====================
        let top_frame = egui::Frame::none()
            .fill(C_BAR_BG)
            .stroke(Stroke::new(1.0_f32, C_BORDER))
            .inner_margin(Margin::symmetric(10.0, 0.0));
        egui::TopBottomPanel::top("top_bar")
            .exact_height(34.0)
            .frame(top_frame)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    // Left: Brand + Airframe + Scene + XML
                    ui.label(RichText::new("HeavenJo").size(13.0).strong().color(C_TEXT_HI));
                    ui.add_space(4.0);

                    let mut reload = false;
                    egui::ComboBox::from_id_salt("af_cmb")
                        .width(62.0)
                        .selected_text(RichText::new(&self.airframe).monospace().size(11.5))
                        .show_ui(ui, |ui| {
                            for af in ["x500", "iris"] {
                                if ui.selectable_label(self.airframe == af, af).clicked() {
                                    self.airframe = af.to_string();
                                    reload = true;
                                }
                            }
                        });

                    let sc_label = std::path::Path::new(&self.scene)
                        .file_name()
                        .map(|s| s.to_string_lossy().to_string())
                        .unwrap_or_else(|| self.scene.clone());
                    egui::ComboBox::from_id_salt("sc_cmb")
                        .width(134.0)
                        .selected_text(RichText::new(sc_label).monospace().size(11.5))
                        .show_ui(ui, |ui| {
                            for sc in ["slalom_tilted_gap", "courtyard_pillars"] {
                                if ui.selectable_label(self.scene == sc, sc).clicked() {
                                    self.scene = sc.to_string();
                                    reload = true;
                                }
                            }
                        });

                    if flat_button(ui, "XML", false)
                        .on_hover_text(lang.t("导入自定义 MuJoCo XML", "Import Custom MuJoCo XML"))
                        .clicked()
                    {
                        if let Some(path) = rfd::FileDialog::new().add_filter("MuJoCo XML", &["xml"]).pick_file() {
                            self.scene = path.to_string_lossy().to_string();
                            reload = true;
                        }
                    }
                    if reload {
                        self.reload_sim();
                    }

                    ui.separator();

                    // Center: Disciplined Transport & Flight Actions
                    let play_lbl = if self.running {
                        lang.t("⏸ 暂停", "⏸ Pause")
                    } else {
                        lang.t("▶ 运行", "▶ Play")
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
                        .width(46.0)
                        .selected_text(RichText::new(format!("{}×", self.speed_mult)).monospace().size(11.5))
                        .show_ui(ui, |ui| {
                            for m in [1usize, 2, 5, 10] {
                                ui.selectable_value(&mut self.speed_mult, m, format!("{m}×"));
                            }
                        });

                    // Right: Language + Inspector Toggle + Compact Status Indicator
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

                        // Compact flat status badge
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
                            BackendMode::MavlinkSoftPx4 => (C_MAV, format!(":14540 {}", self.mav_server.fsm.as_str())),
                            BackendMode::Wsl2Px4Sitl => {
                                if self.hil_bridge.connected {
                                    (C_OK, "SITL :4560".to_string())
                                } else {
                                    (C_WARN, "WAIT :4560".to_string())
                                }
                            }
                        };
                        egui::Frame::none()
                            .fill(C_INPUT_BG)
                            .stroke(Stroke::new(1.0_f32, C_BORDER))
                            .rounding(Rounding::same(2.0))
                            .inner_margin(Margin::symmetric(7.0, 2.5))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.spacing_mut().item_spacing.x = 5.0;
                                    let (r, _) = ui.allocate_exact_size(Vec2::splat(6.0), Sense::hover());
                                    ui.painter().circle_filled(r.center(), 3.0, dot_col);
                                    ui.label(RichText::new(st_txt).size(11.5).color(C_TEXT));
                                });
                            });
                    });
                });
            });

        // ==================== 2. FLAT 24px STATUS BAR ====================
        let bot_frame = egui::Frame::none()
            .fill(C_BAR_BG)
            .stroke(Stroke::new(1.0_f32, C_BORDER))
            .inner_margin(Margin::symmetric(10.0, 0.0));
        egui::TopBottomPanel::bottom("status_bar")
            .exact_height(24.0)
            .frame(bot_frame)
            .show(ctx, |ui| {
                ui.horizontal_centered(|ui| {
                    let hint = lang.t(
                        "WASD/RF/QE 试飞 · 左键旋转 · 右键平移 · 滚轮缩放 · 双击聚焦",
                        "WASD/RF/QE Fly · L-Drag Orbit · R-Drag Pan · Scroll Zoom · Dbl-Click Focus",
                    );
                    ui.label(
                        RichText::new(format!("{}   |   {}", self.status_msg, hint))
                            .size(11.0)
                            .color(C_MUTED),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!(
                                "250 Hz RK4  |  {}×{} 4×MSAA  |  {:.0} FPS",
                                self.last_vp_res.0, self.last_vp_res.1, self.fps_ema
                            ))
                            .monospace()
                            .size(11.0)
                            .color(C_MUTED),
                        );
                    });
                });
            });

        // ==================== 3. SINGLE RIGHT DOCKED DETAILS INSPECTOR (UE5 / ISAAC SIM) ====================
        if self.show_inspector {
            let insp_frame = egui::Frame::none()
                .fill(C_PANEL_BG)
                .stroke(Stroke::new(1.0_f32, C_BORDER))
                .inner_margin(Margin::ZERO);
            egui::SidePanel::right("inspector_panel")
                .resizable(true)
                .default_width(298.0)
                .min_width(264.0)
                .max_width(420.0)
                .frame(insp_frame)
                .show(ctx, |ui| {
                    ui.spacing_mut().item_spacing.y = 0.0;

                    // Flat 2-Tab Bar with 2px bottom accent underline
                    let tab_w = ui.available_width() * 0.5;
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 0.0;
                        for (tab, zh, en) in [
                            (InspectorTab::CtrlVision, "控制与视觉", "Control & Vision"),
                            (InspectorTab::PlotsRotors, "遥测与电机", "Plots & Rotors"),
                        ] {
                            let active = self.inspector_tab == tab;
                            let (rect, resp) = ui.allocate_exact_size(Vec2::new(tab_w, 28.0), Sense::click());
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
                                FontId::proportional(12.0),
                                if active { C_TEXT_HI } else { C_MUTED },
                            );
                        }
                    });

                    egui::ScrollArea::vertical().show(ui, |ui| {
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
                                        .inner_margin(Margin::same(1.5))
                                        .show(ui, |ui| {
                                            ui.horizontal(|ui| {
                                                ui.spacing_mut().item_spacing.x = 2.0;
                                                for (m, lbl) in [
                                                    (BackendMode::Wsl2Px4Sitl, "SITL"),
                                                    (BackendMode::MavlinkSoftPx4, "MAV"),
                                                    (BackendMode::ManualSoftPx4, lang.t("手控", "UI")),
                                                ] {
                                                    let on = self.backend_mode == m;
                                                    let btn = egui::Button::new(
                                                        RichText::new(lbl)
                                                            .size(11.0)
                                                            .color(if on { Color32::WHITE } else { C_MUTED }),
                                                    )
                                                    .fill(if on { C_ACCENT } else { Color32::TRANSPARENT })
                                                    .stroke(Stroke::NONE)
                                                    .rounding(Rounding::same(1.5))
                                                    .min_size(Vec2::new(0.0, 17.0));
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
                                    self.render_control_properties(ui);
                                }

                                // Section 2: Onboard Vision (FPV RGB + D435i Depth)
                                section_header(ui, &mut self.sec_vision, lang.t("机载视觉", "Onboard Vision"), |ui| {
                                    ui.checkbox(&mut self.show_vision, RichText::new(lang.t("预览", "Live")).size(11.0).color(C_MUTED));
                                });
                                if self.sec_vision && self.show_vision {
                                    egui::Frame::none().inner_margin(Margin::symmetric(10.0, 8.0)).show(ui, |ui| {
                                        let avail = ui.available_width();
                                        let w_img = ((avail - 8.0) * 0.5).max(96.0);
                                        let h_img = (w_img * 0.75).min(110.0);
                                        ui.horizontal(|ui| {
                                            ui.spacing_mut().item_spacing.x = 8.0;
                                            ui.vertical(|ui| {
                                                ui.spacing_mut().item_spacing.y = 3.0;
                                                ui.label(RichText::new("FPV RGB").size(11.0).color(C_MUTED));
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
                                                ui.spacing_mut().item_spacing.y = 3.0;
                                                ui.label(RichText::new("D435i (0.5–10m)").size(11.0).color(C_MUTED));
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
                                    ui.label(RichText::new("rad/s").monospace().size(11.0).color(C_MUTED));
                                });
                                if self.sec_motors {
                                    self.render_rotors_table(ui);
                                }
                            }

                            InspectorTab::PlotsRotors => {
                                let mut open_plots = true;
                                section_header(ui, &mut open_plots, lang.t("遥测曲线", "Telemetry"), |_| {});
                                egui::Frame::none().inner_margin(Margin::symmetric(10.0, 8.0)).show(ui, |ui| {
                                    ui.spacing_mut().item_spacing.y = 6.0;
                                    ui.label(RichText::new(lang.t("位置 NED & 净高 AGL (m)", "Position NED & AGL (m)")).size(11.0).color(C_MUTED));
                                    Plot::new("plot_pos")
                                        .height(155.0)
                                        .legend(Legend::default())
                                        .show(ui, |pui| {
                                            let pn: PlotPoints = self.t_buf.iter().zip(self.pos_buf[0].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let pe: PlotPoints = self.t_buf.iter().zip(self.pos_buf[1].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let alt: PlotPoints = self.t_buf.iter().zip(self.pos_buf[2].iter()).map(|(&t, &v)| [t, v]).collect();
                                            pui.line(Line::new(pn).name("N").color(Color32::from_rgb(224, 108, 117)));
                                            pui.line(Line::new(pe).name("E").color(Color32::from_rgb(152, 195, 121)));
                                            pui.line(Line::new(alt).name("AGL").color(Color32::from_rgb(97, 175, 239)));
                                        });

                                    ui.add_space(4.0);
                                    ui.label(RichText::new(lang.t("姿态 RPY (°)", "Attitude RPY (deg)")).size(11.0).color(C_MUTED));
                                    Plot::new("plot_att")
                                        .height(155.0)
                                        .legend(Legend::default())
                                        .show(ui, |pui| {
                                            let rl: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[0].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let pt: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[1].iter()).map(|(&t, &v)| [t, v]).collect();
                                            let yw: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[2].iter()).map(|(&t, &v)| [t, v]).collect();
                                            pui.line(Line::new(rl).name("Roll").color(Color32::from_rgb(224, 108, 117)));
                                            pui.line(Line::new(pt).name("Pitch").color(Color32::from_rgb(229, 192, 123)));
                                            pui.line(Line::new(yw).name("Yaw").color(Color32::from_rgb(198, 120, 221)));
                                        });
                                });

                                section_header(ui, &mut self.sec_motors, lang.t("电机转速", "Rotors"), |ui| {
                                    ui.label(RichText::new("rad/s").monospace().size(11.0).color(C_MUTED));
                                });
                                if self.sec_motors {
                                    self.render_rotors_table(ui);
                                }
                            }
                        }
                    });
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

                // Top-Left Minimal 2-Line UE5 Viewport Stats (no heavy card!)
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
                let font_m = FontId::monospace(11.5);
                let g1 = ui.painter().layout_no_wrap(line1, font_m.clone(), if alert.is_empty() { C_TEXT_HI } else { C_ERR });
                let g2 = ui.painter().layout_no_wrap(line2, font_m, Color32::from_rgb(205, 205, 205));
                let box_w = g1.size().x.max(g2.size().x) + 16.0;
                let box_h = g1.size().y + g2.size().y + 12.0;
                let stat_rect = Rect::from_min_size(vp_rect.min + Vec2::new(10.0, 8.0), Vec2::new(box_w, box_h));
                ui.painter().rect_filled(
                    stat_rect,
                    Rounding::same(2.0),
                    Color32::from_rgba_unmultiplied(18, 18, 18, 190),
                );
                ui.painter().galley(stat_rect.min + Vec2::new(8.0, 5.0), g1, C_TEXT_HI);
                ui.painter().galley(stat_rect.min + Vec2::new(8.0, 21.0), g2, C_TEXT);
            });

        // Top-Right Slim Flat UE5 Viewport Camera Toolbar (Foreground Area over Viewport!)
        if vp_rect_out.width() > 100.0 {
            egui::Area::new(Id::new("vp_cam_toolbar"))
                .order(Order::Foreground)
                .fixed_pos(Pos2::new(vp_rect_out.max.x - 10.0, vp_rect_out.min.y + 8.0))
                .pivot(Align2::RIGHT_TOP)
                .show(ctx, |ui| {
                    egui::Frame::none()
                        .fill(Color32::from_rgba_unmultiplied(27, 27, 27, 232))
                        .stroke(Stroke::new(1.0_f32, C_BORDER_HI))
                        .rounding(Rounding::same(2.0))
                        .inner_margin(Margin::symmetric(5.0, 3.0))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 3.0;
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
                                            .size(11.5)
                                            .color(if on { Color32::WHITE } else { C_TEXT }),
                                    )
                                    .fill(if on { C_ACCENT } else { Color32::TRANSPARENT })
                                    .stroke(Stroke::NONE)
                                    .rounding(Rounding::same(2.0))
                                    .min_size(Vec2::new(0.0, 20.0));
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
                                        egui::Button::new(RichText::new(lang.t("聚焦", "Focus")).size(11.5).color(C_MUTED))
                                            .fill(Color32::TRANSPARENT)
                                            .stroke(Stroke::NONE)
                                            .min_size(Vec2::new(0.0, 20.0)),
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
                                                .size(11.5)
                                                .color(if self.show_collision { Color32::WHITE } else { C_MUTED }),
                                        )
                                        .fill(if self.show_collision { C_BTN_HOV } else { Color32::TRANSPARENT })
                                        .stroke(Stroke::NONE)
                                        .rounding(Rounding::same(2.0))
                                        .min_size(Vec2::new(0.0, 20.0)),
                                    )
                                    .clicked()
                                {
                                    self.show_collision = !self.show_collision;
                                }
                                if ui
                                    .add(
                                        egui::Button::new(
                                            RichText::new(lang.t("撞机", "Crash"))
                                                .size(11.5)
                                                .color(if self.crash_physics { C_OK } else { C_MUTED }),
                                        )
                                        .fill(Color32::TRANSPARENT)
                                        .stroke(Stroke::NONE)
                                        .min_size(Vec2::new(0.0, 20.0)),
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
        self.mav_server.stop();
        self.hil_bridge.stop();
        if let Ok(mut guard) = self.mj.lock() {
            if let Some(ref mut sim) = *guard {
                sim.free_gl();
            }
            *guard = None;
        }
    }
}

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("HeavenJo — Native Rust MuJoCo Quadrotor Studio")
            .with_inner_size([1400.0, 820.0])
            .with_min_inner_size([960.0, 600.0]),
        depth_buffer: 24,
        multisampling: 4,
        ..Default::default()
    };
    eframe::run_native("HeavenJo", options, Box::new(|cc| Ok(Box::new(HeavenJoApp::new(cc)))))
}
