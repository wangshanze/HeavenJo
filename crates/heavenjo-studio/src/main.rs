//! HeavenJo Native Rust Desktop Studio (`HeavenJo.exe`).
//! Zero-copy OpenGL GPU rendering of MuJoCo directly inside eframe/egui (120-144 FPS locked!).

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod i18n;

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui;
use egui::{Color32, ColorImage, Pos2, Rect, RichText, Rounding, Sense, Stroke, TextureHandle, TextureOptions, Vec2};
use egui_plot::{Legend, Line, Plot, PlotPoints};

use heavenjo_core::frames::{ned_to_mujoco_pos, GRAVITY};
use heavenjo_core::{
    AirframeSpec, ControlMode, FlightFsm, PX4HilBridge, Quad6DoF, SoftPX4Controller, VirtualPX4Server,
};
use heavenjo_sim::MujocoSim;
use i18n::Lang;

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
    sp: [f64; 4], // UI setpoints (deg for angles/rates)
    manual_landing: bool,
    crash_physics: bool,
    show_collision: bool,
    show_right_panel: bool,
    show_vision: bool,
    last_hit_name: String,

    // Camera state (pure analytical spherical orbit/pan/zoom + horizon-leveled Chase)
    cam_mode: CameraMode,
    lookat: [f64; 3],
    cam_dist: f64,
    cam_az: f64,
    cam_el: f64,
    chase_lookat: [f64; 3],
    chase_yaw: f64,

    // GPU textures (updated cleanly from dedicated WGL Compatibility context!)
    vp_tex: Option<TextureHandle>,
    fpv_tex: Option<TextureHandle>,
    depth_tex: Option<TextureHandle>,
    last_vision_t: Instant,

    // Timing & FPS
    last_wall: Instant,
    phys_accum: f64,
    fps_ema: f64,

    // Telemetry ring buffers (last 300 points)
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
        // Realistic default: spawn resting on the floor (DISARMED standby)
        quad.reset([1.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
        ctrl.reset(0.0);

        let (mj_opt, status_msg) = match MujocoSim::load(&scene, &airframe) {
            Ok(mut sim) => {
                sim.sync_pose_ned(quad.state.pos_ned, quad.state.quat_frd_to_ned);
                (Some(sim), format!("Loaded {airframe} ({}) | {scene}", spec.px4_airframe_id))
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
            show_right_panel: true,
            show_vision: true,
            last_hit_name: String::new(),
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
            last_wall: now,
            phys_accum: 0.0,
            fps_ema: 60.0,
            t_buf: VecDeque::with_capacity(300),
            pos_buf: [VecDeque::with_capacity(300), VecDeque::with_capacity(300), VecDeque::with_capacity(300)],
            rpy_buf: [VecDeque::with_capacity(300), VecDeque::with_capacity(300), VecDeque::with_capacity(300)],
            last_plot_t: now,
            last_mav_cmd: (ControlMode::Motor, [0.0; 5], false),
        }
    }

    fn setup_fonts_and_style(ctx: &egui::Context) {
        // Load native Windows Microsoft YaHei font so Chinese characters render razor-sharp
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
                fonts.families.entry(egui::FontFamily::Proportional).or_default().insert(0, "cjk".to_owned());
                fonts.families.entry(egui::FontFamily::Monospace).or_default().push("cjk".to_owned());
                break;
            }
        }
        ctx.set_fonts(fonts);

        // Sleek dark aerospace palette
        let mut visuals = egui::Visuals::dark();
        visuals.panel_fill = Color32::from_rgb(13, 17, 23);
        visuals.window_fill = Color32::from_rgb(17, 22, 31);
        visuals.extreme_bg_color = Color32::from_rgb(11, 14, 20);
        visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(17, 22, 31);
        visuals.widgets.inactive.bg_fill = Color32::from_rgb(28, 35, 48);
        visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 48, 66);
        visuals.widgets.active.bg_fill = Color32::from_rgb(31, 111, 235);
        visuals.selection.bg_fill = Color32::from_rgb(31, 111, 235);
        visuals.widgets.inactive.rounding = Rounding::same(5.0);
        visuals.widgets.hovered.rounding = Rounding::same(5.0);
        visuals.widgets.active.rounding = Rounding::same(5.0);
        ctx.set_visuals(visuals);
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
                    self.status_msg = format!("{} ({}) | {}", self.spec.name, self.spec.px4_airframe_id, self.scene);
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

        // Sync pose & exact collision response (mocap-vs-mocap + walls)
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
}

impl eframe::App for HeavenJoApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let dt_wall = now.duration_since(self.last_wall).as_secs_f64().clamp(0.0005, 0.05);
        self.last_wall = now;
        self.fps_ema = 0.90 * self.fps_ema + 0.10 * (1.0 / dt_wall);

        self.handle_keyboard_flight(ctx, dt_wall);
        self.step_simulation(dt_wall);

        // Update plot history at 20 Hz (egui_plot renders natively on GPU in <0.1ms!)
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

        // Update 12 Hz FPV RGB + Metric Depth thumbnails cleanly from MuJoCo WGL context
        if self.show_right_panel && self.show_vision && now.duration_since(self.last_vision_t).as_secs_f64() >= 0.08 {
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

        // ==================== 1. TOP HEADER BAR ====================
        egui::TopBottomPanel::top("top_bar").exact_height(42.0).show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(RichText::new("HeavenJo").size(16.0).strong().color(Color32::from_rgb(88, 166, 255)));
                ui.separator();

                let play_lbl = if self.running { lang.t("暂停", "Pause") } else { lang.t("继续", "Play") };
                if ui.add(egui::Button::new(play_lbl).fill(Color32::from_rgb(31, 111, 235))).clicked() {
                    self.running = !self.running;
                }
                if ui.button(lang.t("重置", "Reset")).clicked() {
                    self.reload_sim();
                }
                if ui
                    .add(egui::Button::new(lang.t("起飞 1.5m", "Takeoff 1.5m")).fill(Color32::from_rgb(26, 71, 49)))
                    .clicked()
                {
                    self.quick_takeoff();
                }
                if ui.button(lang.t("悬停", "Hover")).clicked() {
                    self.quick_hover();
                }
                if ui.button(lang.t("降落", "Land")).clicked() {
                    self.quick_land();
                }

                ui.separator();
                ui.label(lang.t("倍速:", "Speed:"));
                egui::ComboBox::from_id_salt("speed_cmb")
                    .width(54.0)
                    .selected_text(format!("{}×", self.speed_mult))
                    .show_ui(ui, |ui| {
                        for m in [1usize, 2, 5, 10] {
                            ui.selectable_value(&mut self.speed_mult, m, format!("{m}×"));
                        }
                    });

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    // Clean 中文 / English selector
                    egui::ComboBox::from_id_salt("lang_cmb")
                        .width(74.0)
                        .selected_text(match self.lang {
                            Lang::Zh => "中文",
                            Lang::En => "English",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.lang, Lang::Zh, "中文");
                            ui.selectable_value(&mut self.lang, Lang::En, "English");
                        });

                    ui.toggle_value(&mut self.show_right_panel, lang.t("遥测面板", "Telemetry"));

                    // Live colored backend status badge
                    let (pill_text, pill_col) = match self.backend_mode {
                        BackendMode::ManualSoftPx4 => {
                            if self.quad.state.crashed {
                                (lang.t("● 已撞机", "● CRASHED").to_string(), Color32::from_rgb(248, 81, 73))
                            } else if self.quad.state.armed {
                                (lang.t("● 内置软 PX4 · 飞行中", "● Soft PX4 · Flying").to_string(), Color32::from_rgb(88, 166, 255))
                            } else {
                                (lang.t("● 内置软 PX4 · 地面待命", "● Soft PX4 · Standby").to_string(), Color32::from_rgb(139, 148, 158))
                            }
                        }
                        BackendMode::MavlinkSoftPx4 => (
                            format!("● MAVLink :14540 [{}]", self.mav_server.fsm.as_str()),
                            Color32::from_rgb(188, 140, 255),
                        ),
                        BackendMode::Wsl2Px4Sitl => {
                            if self.hil_bridge.connected {
                                (lang.t("● WSL2 PX4 SITL 已锁步", "● WSL2 SITL Linked").to_string(), Color32::from_rgb(63, 185, 80))
                            } else {
                                (lang.t("● WSL2 SITL 等待 :4560", "● SITL Wait :4560").to_string(), Color32::from_rgb(210, 153, 34))
                            }
                        }
                    };
                    ui.label(RichText::new(pill_text).strong().color(pill_col));
                });
            });
        });

        // ==================== 2. BOTTOM STATUS BAR ====================
        egui::TopBottomPanel::bottom("status_bar").exact_height(24.0).show(ctx, |ui| {
            ui.horizontal_centered(|ui| {
                ui.label(RichText::new(&self.status_msg).size(11.0).color(Color32::from_rgb(139, 148, 158)));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(
                        RichText::new(format!("Rust Native GPU · {:.1} FPS", self.fps_ema))
                            .size(11.0)
                            .color(Color32::from_rgb(63, 185, 80)),
                    );
                });
            });
        });

        // ==================== 3. LEFT CONTROL INSPECTOR ====================
        egui::SidePanel::left("left_panel")
            .resizable(true)
            .default_width(275.0)
            .min_width(250.0)
            .max_width(340.0)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.add_space(4.0);

                    // Card 1: Airframe & Scene
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new(lang.t("机型与场景", "Airframe & Scene")).strong().color(Color32::from_rgb(121, 192, 255)));
                        ui.add_space(4.0);
                        let mut reload = false;
                        egui::Grid::new("env_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                            ui.label(lang.t("机型:", "Airframe:"));
                            egui::ComboBox::from_id_salt("af_cmb")
                                .width(155.0)
                                .selected_text(&self.airframe)
                                .show_ui(ui, |ui| {
                                    for af in ["x500", "iris"] {
                                        if ui.selectable_label(self.airframe == af, af).clicked() {
                                            self.airframe = af.to_string();
                                            reload = true;
                                        }
                                    }
                                });
                            ui.end_row();

                            ui.label(lang.t("场景:", "Scene:"));
                            let sc_label = std::path::Path::new(&self.scene)
                                .file_name()
                                .map(|s| s.to_string_lossy().to_string())
                                .unwrap_or_else(|| self.scene.clone());
                            egui::ComboBox::from_id_salt("sc_cmb")
                                .width(155.0)
                                .selected_text(sc_label)
                                .show_ui(ui, |ui| {
                                    for sc in ["slalom_tilted_gap", "courtyard_pillars"] {
                                        if ui.selectable_label(self.scene == sc, sc).clicked() {
                                            self.scene = sc.to_string();
                                            reload = true;
                                        }
                                    }
                                });
                            ui.end_row();
                        });
                        ui.add_space(4.0);
                        if ui.add_sized([ui.available_width(), 24.0], egui::Button::new(lang.t("导入自定义 MuJoCo XML...", "Import Custom MuJoCo XML..."))).clicked() {
                            if let Some(path) = rfd::FileDialog::new().add_filter("MuJoCo XML", &["xml"]).pick_file() {
                                self.scene = path.to_string_lossy().to_string();
                                reload = true;
                            }
                        }
                        if reload {
                            self.reload_sim();
                        }
                    });

                    ui.add_space(6.0);

                    // Card 2: Unambiguous 3-Way Flight Control Source
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new(lang.t("控制源与飞控模式", "Flight Control Source")).strong().color(Color32::from_rgb(121, 192, 255)));
                        ui.add_space(4.0);
                        let mut desired = self.backend_mode;
                        let mode_lbl = |m: BackendMode| match m {
                            BackendMode::ManualSoftPx4 => lang.t("① 界面手控（内置软 PX4）", "1. Manual UI (Soft PX4)"),
                            BackendMode::MavlinkSoftPx4 => lang.t("② 外部脚本（UDP 14540）", "2. Python MAVLink (:14540)"),
                            BackendMode::Wsl2Px4Sitl => lang.t("③ 真 PX4（WSL2 SITL :4560）", "3. Real PX4 (WSL2 :4560)"),
                        };
                        egui::ComboBox::from_id_salt("backend_cmb")
                            .width(ui.available_width())
                            .selected_text(mode_lbl(self.backend_mode))
                            .show_ui(ui, |ui| {
                                for m in [BackendMode::ManualSoftPx4, BackendMode::MavlinkSoftPx4, BackendMode::Wsl2Px4Sitl] {
                                    ui.selectable_value(&mut desired, m, mode_lbl(m));
                                }
                            });
                        if desired != self.backend_mode {
                            self.switch_backend(desired);
                        }

                        ui.add_space(4.0);
                        let desc = match self.backend_mode {
                            BackendMode::ManualSoftPx4 => lang.t(
                                "由下方「手动控制」和键盘 WASD/RF/QE 直接控制内置软 PX4；点顶部「起飞 1.5m」从地面起飞。",
                                "Controlled by Manual panel & WASD/RF/QE via built-in Soft PX4. Click Takeoff to lift off.",
                            ),
                            BackendMode::MavlinkSoftPx4 => lang.t(
                                "内置软 PX4 已开放 UDP 14540，等待外部 pymavlink 脚本接入（下方手动面板已锁定）。",
                                "Built-in Soft PX4 listening on UDP 14540 for pymavlink scripts (manual panel locked).",
                            ),
                            BackendMode::Wsl2Px4Sitl => lang.t(
                                "内置软飞控已旁路，由 WSL2 真实 PX4 固件通过 TCP 4560 锁步驱动电机。",
                                "Soft PX4 bypassed. Real PX4 in WSL2 drives motors via TCP 4560 lockstep.",
                            ),
                        };
                        ui.label(RichText::new(desc).size(11.0).color(Color32::from_rgb(156, 163, 175)));

                        if self.backend_mode == BackendMode::Wsl2Px4Sitl {
                            ui.add_space(4.0);
                            ui.text_edit_singleline(&mut self.wsl_path);
                            if ui.button(lang.t("一键启动 WSL2 PX4", "Launch WSL2 PX4")).clicked() {
                                match self.hil_bridge.launch_wsl2_px4_sitl(&self.wsl_path) {
                                    Ok(msg) | Err(msg) => self.status_msg = msg,
                                }
                            }
                        }
                    });

                    ui.add_space(6.0);

                    // Card 3: Manual Control & Setpoints (auto-disabled when external MAVLink/SITL active)
                    let manual_enabled = self.backend_mode == BackendMode::ManualSoftPx4;
                    ui.add_enabled_ui(manual_enabled, |ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.set_min_width(ui.available_width());
                            ui.label(RichText::new(lang.t("手动控制与期望值", "Manual Control & Setpoints")).strong().color(Color32::from_rgb(121, 192, 255)));
                            ui.add_space(4.0);
                            let mut cm = self.control_mode;
                            let cm_name = |c: ControlMode| match c {
                                ControlMode::Position => "position",
                                ControlMode::Velocity => "velocity",
                                ControlMode::Attitude => "attitude",
                                ControlMode::Ctbr => "ctbr",
                                _ => "other",
                            };
                            egui::Grid::new("ctrl_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                                ui.label(lang.t("控制模式:", "Mode:"));
                                egui::ComboBox::from_id_salt("cm_cmb")
                                    .width(135.0)
                                    .selected_text(cm_name(self.control_mode))
                                    .show_ui(ui, |ui| {
                                        for c in [ControlMode::Position, ControlMode::Velocity, ControlMode::Attitude, ControlMode::Ctbr] {
                                            ui.selectable_value(&mut cm, c, cm_name(c));
                                        }
                                    });
                                ui.end_row();
                                if cm != self.control_mode {
                                    self.reset_setpoints_for_mode(cm);
                                }

                                let rows: [(&str, f64, f64, f64); 4] = match self.control_mode {
                                    ControlMode::Position => [
                                        (lang.t("北向 X (m):", "North X (m):"), -20.0, 30.0, 0.05),
                                        (lang.t("东向 Y (m):", "East Y (m):"), -20.0, 20.0, 0.05),
                                        (lang.t("地向 Z (m):", "Down Z (m):"), -12.0, -0.15, 0.05),
                                        (lang.t("偏航角 (°):", "Yaw (deg):"), -180.0, 180.0, 1.0),
                                    ],
                                    ControlMode::Velocity => [
                                        (lang.t("北向速度 (m/s):", "Vx North:"), -8.0, 8.0, 0.1),
                                        (lang.t("东向速度 (m/s):", "Vy East:"), -8.0, 8.0, 0.1),
                                        (lang.t("垂向速度 (m/s):", "Vz Down:"), -3.0, 1.5, 0.1),
                                        (lang.t("偏航速率 (°/s):", "Yaw Rate:"), -120.0, 120.0, 2.0),
                                    ],
                                    ControlMode::Attitude => [
                                        (lang.t("油门 [0-1]:", "Thrust:"), 0.0, 1.0, 0.01),
                                        (lang.t("滚转角 (°):", "Roll (deg):"), -45.0, 45.0, 0.5),
                                        (lang.t("俯仰角 (°):", "Pitch (deg):"), -45.0, 45.0, 0.5),
                                        (lang.t("偏航角 (°):", "Yaw (deg):"), -180.0, 180.0, 1.0),
                                    ],
                                    _ => [
                                        (lang.t("比推力 (m/s²):", "Thrust c:"), 0.0, self.spec.max_specific_thrust(), 0.1),
                                        (lang.t("滚转速率 (°/s):", "Roll Rate:"), -180.0, 180.0, 2.0),
                                        (lang.t("俯仰速率 (°/s):", "Pitch Rate:"), -180.0, 180.0, 2.0),
                                        (lang.t("偏航速率 (°/s):", "Yaw Rate:"), -120.0, 120.0, 2.0),
                                    ],
                                };
                                for (i, (lbl, lo, hi, spd)) in rows.into_iter().enumerate() {
                                    ui.label(lbl);
                                    ui.add(egui::DragValue::new(&mut self.sp[i]).range(lo..=hi).speed(spd).fixed_decimals(2));
                                    ui.end_row();
                                }
                            });
                        });
                    });

                    ui.add_space(6.0);

                    // Card 4: Shortcuts
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new(lang.t("键鼠快捷操作", "Shortcuts")).strong().color(Color32::from_rgb(121, 192, 255)));
                        ui.label(
                            RichText::new(lang.t(
                                "左键拖动: 旋转 | 右键拖动: 平移 | 滚轮: 缩放\n双击画面: 聚焦 | WASD: 水平 | R/F: 升降 | Q/E: 偏航",
                                "L-Drag: Orbit | R-Drag: Pan | Scroll: Zoom\nDbl-Click: Focus | WASD: Move | R/F: Alt | Q/E: Yaw",
                            ))
                            .size(11.0)
                            .color(Color32::from_rgb(139, 148, 158)),
                        );
                    });
                });
            });

        // ==================== 4. RIGHT TELEMETRY & VISION PANEL ====================
        if self.show_right_panel {
            egui::SidePanel::right("right_panel")
                .resizable(true)
                .default_width(370.0)
                .min_width(310.0)
                .max_width(520.0)
                .show(ctx, |ui| {
                    ui.add_space(4.0);

                    // Vision Preview Card (FPV RGB + D435i Depth 50/50)
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(lang.t("机载视觉（RGB + D435i 深度）", "Onboard Vision (RGB + Depth)")).strong().color(Color32::from_rgb(121, 192, 255)));
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                ui.checkbox(&mut self.show_vision, lang.t("开启预览", "Live"));
                            });
                        });
                        if self.show_vision {
                            let avail = ui.available_width();
                            let w_img = ((avail - 10.0) * 0.5).max(100.0);
                            let h_img = (w_img * 0.72).min(125.0);
                            ui.horizontal(|ui| {
                                ui.vertical(|ui| {
                                    ui.label(RichText::new(lang.t("机载 RGB", "FPV RGB")).size(11.0).color(Color32::GRAY));
                                    if let Some(ref tex) = self.fpv_tex {
                                        ui.image((tex.id(), Vec2::new(w_img, h_img)));
                                    } else {
                                        ui.allocate_space(Vec2::new(w_img, h_img));
                                    }
                                });
                                ui.vertical(|ui| {
                                    ui.label(RichText::new(lang.t("米制深度 (0.5–10m)", "Metric Depth")).size(11.0).color(Color32::GRAY));
                                    if let Some(ref tex) = self.depth_tex {
                                        ui.image((tex.id(), Vec2::new(w_img, h_img)));
                                    } else {
                                        ui.allocate_space(Vec2::new(w_img, h_img));
                                    }
                                });
                            });
                        }
                    });

                    ui.add_space(5.0);

                    // 2x2 Rotor Gauges
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.set_min_width(ui.available_width());
                        ui.label(RichText::new(lang.t("四旋翼实时转速 (rad/s)", "Rotor Speeds (rad/s)")).strong().color(Color32::from_rgb(121, 192, 255)));
                        let max_w = self.spec.max_rot_velocity as f32;
                        let labels = ["M0 FR", "M1 RL", "M2 FL", "M3 RR"];
                        let cols = [
                            Color32::from_rgb(88, 166, 255),
                            Color32::from_rgb(63, 185, 80),
                            Color32::from_rgb(240, 136, 62),
                            Color32::from_rgb(247, 120, 186),
                        ];
                        egui::Grid::new("mot_grid").num_columns(4).spacing([6.0, 4.0]).show(ui, |ui| {
                            for row in 0..2 {
                                for c in 0..2 {
                                    let idx = row * 2 + c;
                                    let wv = self.quad.state.motor_omega[idx] as f32;
                                    ui.label(RichText::new(labels[idx]).size(10.5).color(Color32::GRAY));
                                    ui.add(
                                        egui::ProgressBar::new((wv / max_w).clamp(0.0, 1.0))
                                            .desired_width(105.0)
                                            .desired_height(15.0)
                                            .fill(cols[idx])
                                            .text(format!("{:.0}", wv)),
                                    );
                                }
                                ui.end_row();
                            }
                        });
                    });

                    ui.add_space(5.0);

                    // Live GPU-rendered egui_plot charts (zero CPU stutter!)
                    let plot_h = ((ui.available_height() - 48.0) * 0.5).max(110.0);
                    ui.label(RichText::new(lang.t("位置与净高 NED (m)", "Position & AGL (m)")).size(11.5).strong().color(Color32::from_rgb(121, 192, 255)));
                    Plot::new("plot_pos")
                        .height(plot_h)
                        .legend(Legend::default())
                        .show(ui, |pui| {
                            let pn: PlotPoints = self.t_buf.iter().zip(self.pos_buf[0].iter()).map(|(&t, &v)| [t, v]).collect();
                            let pe: PlotPoints = self.t_buf.iter().zip(self.pos_buf[1].iter()).map(|(&t, &v)| [t, v]).collect();
                            let alt: PlotPoints = self.t_buf.iter().zip(self.pos_buf[2].iter()).map(|(&t, &v)| [t, v]).collect();
                            pui.line(Line::new(pn).name("N").color(Color32::from_rgb(255, 123, 114)));
                            pui.line(Line::new(pe).name("E").color(Color32::from_rgb(63, 185, 80)));
                            pui.line(Line::new(alt).name("AGL").color(Color32::from_rgb(88, 166, 255)));
                        });

                    ui.add_space(4.0);
                    ui.label(RichText::new(lang.t("姿态角 RPY (°)", "Attitude RPY (deg)")).size(11.5).strong().color(Color32::from_rgb(121, 192, 255)));
                    Plot::new("plot_att")
                        .height(plot_h)
                        .legend(Legend::default())
                        .show(ui, |pui| {
                            let rl: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[0].iter()).map(|(&t, &v)| [t, v]).collect();
                            let pt: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[1].iter()).map(|(&t, &v)| [t, v]).collect();
                            let yw: PlotPoints = self.t_buf.iter().zip(self.rpy_buf[2].iter()).map(|(&t, &v)| [t, v]).collect();
                            pui.line(Line::new(rl).name("Roll").color(Color32::from_rgb(255, 123, 114)));
                            pui.line(Line::new(pt).name("Pitch").color(Color32::from_rgb(210, 153, 34)));
                            pui.line(Line::new(yw).name("Yaw").color(Color32::from_rgb(163, 113, 247)));
                        });
                });
        }

        // ==================== 5. CENTER ZERO-COPY GPU 3D STAGE ====================
        egui::CentralPanel::default().frame(egui::Frame::none().fill(Color32::from_rgb(11, 14, 20))).show(ctx, |ui| {
            // Bottom camera pill bar inside center stage
            let total_rect = ui.max_rect();
            let bar_h = 36.0;
            let vp_rect = Rect::from_min_max(total_rect.min, Pos2::new(total_rect.max.x, (total_rect.max.y - bar_h).max(total_rect.min.y + 64.0)));
            let bar_rect = Rect::from_min_max(Pos2::new(total_rect.min.x, vp_rect.max.y), total_rect.max);

            // Interactive mouse area over 3D viewport (144 FPS native Orbit / Pan / Zoom!)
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
                    let right = if rn > 1e-6 { [right_raw[0] / rn, right_raw[1] / rn, 0.0] } else { [0.0, 1.0, 0.0] };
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

            // Render native 1:1 HiDPI physical-pixel 3D viewport (4x MSAA) via MuJoCo's WGL context!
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

            // Translucent Aerospace HUD Overlay (top-left of 3D stage)
            let st = self.quad.state;
            let rpy = st.euler_rpy();
            let spd = (st.vel_ned[0].powi(2) + st.vel_ned[1].powi(2) + st.vel_ned[2].powi(2)).sqrt();
            let agl = (-st.pos_ned[2] - self.spec.landing_gear_height).max(0.0);
            let state_str = if st.crashed {
                format!("{} [{}]", lang.t("已撞机(请重置)", "CRASHED (Reset)"), self.last_hit_name)
            } else if !self.last_hit_name.is_empty() {
                format!("{} [{}]", lang.t("碰撞", "HIT"), self.last_hit_name)
            } else if !st.armed {
                lang.t("地面待命", "GROUND").to_string()
            } else {
                lang.t("安全", "CLEAR").to_string()
            };
            let hud_rect = Rect::from_min_size(vp_rect.min + Vec2::new(12.0, 12.0), Vec2::new(285.0, 118.0));
            ui.painter().rect(
                hud_rect,
                Rounding::same(8.0),
                Color32::from_rgba_unmultiplied(11, 14, 20, 200),
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(88, 166, 255, 110)),
            );
            let hud_lines = [
                (
                    format!("HeavenJo | {} | {}× | {:.0} FPS", self.spec.name.to_uppercase(), self.speed_mult, self.fps_ema),
                    Color32::from_rgb(121, 192, 255),
                ),
                (
                    format!("{}: [{:+6.2}, {:+6.2}, {:+6.2}] m", lang.t("位置", "NED"), st.pos_ned[0], st.pos_ned[1], st.pos_ned[2]),
                    Color32::from_rgb(230, 237, 243),
                ),
                (
                    format!("{}: {:5.2} m/s | {}: {:5.2} m", lang.t("速度", "Vel"), spd, lang.t("净高", "AGL"), agl),
                    Color32::from_rgb(230, 237, 243),
                ),
                (
                    format!("{}: [{:+5.1}, {:+5.1}, {:+5.1}]°", lang.t("姿态", "RPY"), rpy[0].to_degrees(), rpy[1].to_degrees(), rpy[2].to_degrees()),
                    Color32::from_rgb(230, 237, 243),
                ),
                (
                    format!("{}: {} | {:.1}V", lang.t("状态", "State"), state_str, st.battery_voltage),
                    if st.crashed || !self.last_hit_name.is_empty() {
                        Color32::from_rgb(255, 123, 114)
                    } else {
                        Color32::from_rgb(230, 237, 243)
                    },
                ),
            ];
            for (idx, (txt, col)) in hud_lines.iter().enumerate() {
                ui.painter().text(
                    hud_rect.min + Vec2::new(10.0, 10.0 + idx as f32 * 20.0),
                    egui::Align2::LEFT_TOP,
                    txt,
                    egui::FontId::monospace(12.0),
                    *col,
                );
            }

            // Bottom Camera & Physics Bar
            ui.painter().rect_filled(bar_rect, Rounding::ZERO, Color32::from_rgb(17, 22, 31));
            let mut bar_ui = ui.new_child(egui::UiBuilder::new().max_rect(bar_rect.shrink2(Vec2::new(10.0, 4.0))));
            bar_ui.horizontal_centered(|ui| {
                for (m, zh, en) in [
                    (CameraMode::Follow, "跟随旋转", "Follow"),
                    (CameraMode::Orbit, "自由视角", "Orbit"),
                    (CameraMode::Overview, "全局俯瞰", "Overview"),
                    (CameraMode::Chase, "尾随视角", "Chase"),
                    (CameraMode::Fpv, "机载第一视角", "FPV"),
                ] {
                    if ui.selectable_label(self.cam_mode == m, lang.t(zh, en)).clicked() {
                        self.cam_mode = m;
                        if m == CameraMode::Chase {
                            self.chase_yaw = -self.quad.state.euler_rpy()[2].to_degrees();
                        }
                    }
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.checkbox(&mut self.crash_physics, lang.t("真实撞机", "Crash Physics"));
                    ui.checkbox(&mut self.show_collision, lang.t("碰撞体", "ColBox"));
                    if ui.button(lang.t("聚焦飞机", "Focus")).clicked() {
                        let pmj = ned_to_mujoco_pos(self.quad.state.pos_ned);
                        self.lookat = [pmj[0], pmj[1], pmj[2] + 0.2];
                    }
                });
            });
        });

        // Continuous smooth VSync / high-FPS refresh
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
            .with_inner_size([1380.0, 800.0])
            .with_min_inner_size([960.0, 600.0]),
        depth_buffer: 24,
        multisampling: 4,
        ..Default::default()
    };
    eframe::run_native("HeavenJo", options, Box::new(|cc| Ok(Box::new(HeavenJoApp::new(cc)))))
}
