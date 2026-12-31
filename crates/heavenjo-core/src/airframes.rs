//! Official PX4-Autopilot airframe presets (single source of truth):
//! - `x500` (`4001_gz_x500`, 4-rotor 500mm symmetric-X quadrotor)
//! - `iris` (`10015_gazebo-classic_iris`, 4-rotor wide asymmetric-X quadrotor)
//! - `px4vision` (`4006_gz_px4vision`, 4-rotor 284mm compact vision quadrotor)
//! - `typhoon_h480` (`6011_gazebo-classic_typhoon_h480`, 6-rotor hexarotor-X with CGO3 gimbal)
//! - `qav250` (`4052_holybro_qav250`, 4-rotor 250mm agile FPV racing quadrotor)

use crate::frames::{Vec3, GRAVITY};
use crate::thrust_mapper::{HoverCalibration, ThrustMapper, ThrustMapperConfig, DEFAULT_THR_MDL_FAC};
use serde::{Deserialize, Serialize};

/// Maximum supported rotor count for zero-allocation stack storage in RK4 & Rayon hot loops.
pub const MAX_ROTORS: usize = 8;

/// Built-in official PX4 airframe keys in canonical display order.
pub const BUILTIN_AIRFRAME_NAMES: [&str; 5] = [
    "x500",
    "iris",
    "px4vision",
    "typhoon_h480",
    "qav250",
];

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RotorSpec {
    pub pos_frd: Vec3,
    pub spin_dir: f64, // +1.0 CCW (+Z FRD yaw), -1.0 CW (-Z FRD yaw)
    pub ca_km: f64,    // PX4 Control Allocation KM
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BatteryConfig {
    pub enabled: bool,
    pub cells: u8,
    pub full_voltage: f64,
    pub nominal_voltage: f64,
    pub empty_voltage: f64,
    pub capacity_mah: f64,
    pub internal_resistance_ohm: f64,
    pub hover_current_a: f64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct PX4Gains {
    // Position loop
    pub mpc_xy_p: f64,
    pub mpc_z_p: f64,
    pub mpc_xy_vel_max: f64,
    pub mpc_z_vel_max_up: f64,
    pub mpc_z_vel_max_dn: f64,
    // Velocity loop
    pub mpc_xy_vel_p_acc: f64,
    pub mpc_xy_vel_i_acc: f64,
    pub mpc_xy_vel_d_acc: f64,
    pub mpc_z_vel_p_acc: f64,
    pub mpc_z_vel_i_acc: f64,
    pub mpc_z_vel_d_acc: f64,
    pub mpc_tiltmax_air_deg: f64,
    pub mpc_thr_min: f64,
    pub mpc_thr_max: f64,
    // Attitude loop
    pub mc_roll_p: f64,
    pub mc_pitch_p: f64,
    pub mc_yaw_p: f64,
    pub mc_yaw_weight: f64,
    pub mc_rollrate_max_deg: f64,
    pub mc_pitchrate_max_deg: f64,
    pub mc_yawrate_max_deg: f64,
    // Rate loop
    pub mc_rollrate_p: f64,
    pub mc_rollrate_i: f64,
    pub mc_rollrate_d: f64,
    pub mc_rr_int_lim: f64,
    pub mc_pitchrate_p: f64,
    pub mc_pitchrate_i: f64,
    pub mc_pitchrate_d: f64,
    pub mc_pr_int_lim: f64,
    pub mc_yawrate_p: f64,
    pub mc_yawrate_i: f64,
    pub mc_yawrate_d: f64,
    pub mc_yr_int_lim: f64,
    pub dgyro_cutoff_hz: f64,
}

impl Default for PX4Gains {
    fn default() -> Self {
        Self {
            mpc_xy_p: 0.95,
            mpc_z_p: 1.0,
            mpc_xy_vel_max: 12.0,
            mpc_z_vel_max_up: 3.0,
            mpc_z_vel_max_dn: 1.5,
            mpc_xy_vel_p_acc: 1.8,
            mpc_xy_vel_i_acc: 0.4,
            mpc_xy_vel_d_acc: 0.2,
            mpc_z_vel_p_acc: 4.0,
            mpc_z_vel_i_acc: 2.0,
            mpc_z_vel_d_acc: 0.0,
            mpc_tiltmax_air_deg: 45.0,
            mpc_thr_min: 0.12,
            mpc_thr_max: 1.0,
            mc_roll_p: 6.5,
            mc_pitch_p: 6.5,
            mc_yaw_p: 2.8,
            mc_yaw_weight: 0.4,
            mc_rollrate_max_deg: 220.0,
            mc_pitchrate_max_deg: 220.0,
            mc_yawrate_max_deg: 200.0,
            mc_rollrate_p: 0.15,
            mc_rollrate_i: 0.20,
            mc_rollrate_d: 0.003,
            mc_rr_int_lim: 0.30,
            mc_pitchrate_p: 0.15,
            mc_pitchrate_i: 0.20,
            mc_pitchrate_d: 0.003,
            mc_pr_int_lim: 0.30,
            mc_yawrate_p: 0.20,
            mc_yawrate_i: 0.10,
            mc_yawrate_d: 0.0,
            mc_yr_int_lim: 0.30,
            dgyro_cutoff_hz: 30.0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirframeSpec {
    pub name: String,
    pub px4_airframe_id: String,
    pub mass: f64,
    pub inertia_diag: Vec3,
    pub motor_constant: f64,
    pub moment_constant: f64,
    pub max_rot_velocity: f64,
    pub idle_rot_velocity: f64,
    pub time_constant_up: f64,
    pub time_constant_down: f64,
    pub rotor_drag_coeff: f64,
    pub rolling_moment_coeff: f64,
    pub linear_drag_coeff: Vec3,
    pub quad_drag_coeff: Vec3,
    pub collision_radius: f64,
    pub landing_gear_height: f64,
    pub rotors: Vec<RotorSpec>,
    pub thr_mdl_fac: f64,
    pub gains: PX4Gains,
    pub battery: BatteryConfig,
}

impl AirframeSpec {
    pub fn num_rotors(&self) -> usize {
        self.rotors.len().clamp(1, MAX_ROTORS)
    }

    /// MAVLink `MAV_TYPE` matching this rotor topology (2 = Quadrotor, 13 = Hexarotor, 14 = Octorotor).
    pub fn mav_type(&self) -> u8 {
        match self.rotors.len() {
            6 => 13,
            8 => 14,
            _ => 2,
        }
    }

    pub fn list_builtin() -> &'static [&'static str] {
        &BUILTIN_AIRFRAME_NAMES
    }

    pub fn max_specific_thrust(&self) -> f64 {
        (self.num_rotors() as f64) * self.motor_constant * self.max_rot_velocity * self.max_rot_velocity / self.mass
    }

    pub fn hover_rot_velocity(&self) -> f64 {
        ((self.mass * GRAVITY) / ((self.num_rotors() as f64) * self.motor_constant)).max(0.0).sqrt()
    }

    /// Hover motor command `u_hover` in `[0, 1]` at nominal voltage (input to `Quad6DoF`).
    pub fn hover_motor_cmd(&self) -> f64 {
        let span = (self.max_rot_velocity - self.idle_rot_velocity).max(1e-6);
        ((self.hover_rot_velocity() - self.idle_rot_velocity) / span).clamp(0.05, 0.95)
    }

    /// Backward-compatible alias for `hover_motor_cmd()` (`u_hover` in `[0, 1]`).
    pub fn hover_throttle(&self) -> f64 {
        self.hover_motor_cmd()
    }

    /// PX4 normalized hover thrust `T_hover = k * u_hover^2 + (1 - k) * u_hover` (`MPC_THR_HOVER`).
    pub fn hover_thrust_norm(&self) -> f64 {
        crate::thrust_mapper::motor_cmd_to_px4_thrust(self.hover_motor_cmd(), self.thr_mdl_fac)
    }

    /// Unified analytical hover calibration (supports custom airframes & battery sag compensation).
    pub fn hover_calibration(&self, voltage_opt: Option<f64>) -> HoverCalibration {
        let mapper = ThrustMapper::new(self.make_thrust_mapper_config());
        let v = voltage_opt.unwrap_or(if self.battery.enabled {
            self.battery.nominal_voltage
        } else {
            0.0
        });
        mapper.hover_calibration(v)
    }

    pub fn make_thrust_mapper_config(&self) -> ThrustMapperConfig {
        let nom_v = if self.battery.enabled { self.battery.nominal_voltage } else { 0.0 };
        ThrustMapperConfig::from_motor_params_full(
            self.mass,
            self.rotors.len(),
            self.motor_constant,
            self.idle_rot_velocity,
            self.max_rot_velocity,
            self.thr_mdl_fac,
            self.gains.mc_rollrate_max_deg,
            self.gains.mc_pitchrate_max_deg,
            self.gains.mc_yawrate_max_deg,
            nom_v,
            GRAVITY,
        )
    }

    pub fn x500() -> Self {
        let m_base = 2.0_f64;
        let m_rotor = 0.016076923076923075_f64;
        let mass = m_base + 4.0 * m_rotor;
        let ixx = 0.02166666666666667 + 4.0 * m_rotor * (0.174 * 0.174 + 0.06 * 0.06);
        let iyy = ixx;
        let izz = 0.04000000000000001 + 4.0 * m_rotor * (0.174 * 0.174 + 0.174 * 0.174);
        Self {
            name: "x500".to_string(),
            px4_airframe_id: "4001_gz_x500".to_string(),
            mass,
            inertia_diag: [ixx, iyy, izz],
            motor_constant: 8.54858e-6,
            moment_constant: 0.016,
            max_rot_velocity: 1000.0,
            idle_rot_velocity: 150.0,
            time_constant_up: 0.0125,
            time_constant_down: 0.025,
            rotor_drag_coeff: 8.06428e-5,
            rolling_moment_coeff: 1.0e-6,
            linear_drag_coeff: [0.05, 0.05, 0.08],
            quad_drag_coeff: [0.02, 0.02, 0.04],
            collision_radius: 0.34,
            landing_gear_height: 0.08,
            rotors: vec![
                RotorSpec { pos_frd: [0.174, 0.174, -0.06], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: [-0.174, -0.174, -0.06], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: [0.174, -0.174, -0.06], spin_dir: -1.0, ca_km: -0.05 },
                RotorSpec { pos_frd: [-0.174, 0.174, -0.06], spin_dir: -1.0, ca_km: -0.05 },
            ],
            thr_mdl_fac: DEFAULT_THR_MDL_FAC,
            gains: PX4Gains::default(),
            battery: BatteryConfig {
                enabled: false,
                cells: 4,
                full_voltage: 16.8,
                nominal_voltage: 14.8,
                empty_voltage: 14.0,
                capacity_mah: 4300.0,
                internal_resistance_ohm: 0.025,
                hover_current_a: 20.0,
            },
        }
    }

    pub fn iris() -> Self {
        let m_rotor = 0.005_f64;
        let mass = 1.5 + 0.015 + 4.0 * m_rotor;
        let pts = [
            [0.13, 0.22, -0.023],
            [-0.13, -0.20, -0.023],
            [0.13, -0.22, -0.023],
            [-0.13, 0.20, -0.023],
        ];
        let mut ixx = 0.029125;
        let mut iyy = 0.029125;
        let mut izz = 0.055225;
        for p in pts {
            ixx += m_rotor * (p[1] * p[1] + p[2] * p[2]);
            iyy += m_rotor * (p[0] * p[0] + p[2] * p[2]);
            izz += m_rotor * (p[0] * p[0] + p[1] * p[1]);
        }
        Self {
            name: "iris".to_string(),
            px4_airframe_id: "10015_gazebo-classic_iris".to_string(),
            mass,
            inertia_diag: [ixx, iyy, izz],
            motor_constant: 5.84e-6,
            moment_constant: 0.06,
            max_rot_velocity: 1100.0,
            idle_rot_velocity: 100.0,
            time_constant_up: 0.0125,
            time_constant_down: 0.025,
            rotor_drag_coeff: 1.75e-4,
            rolling_moment_coeff: 1.0e-6,
            linear_drag_coeff: [0.04, 0.04, 0.06],
            quad_drag_coeff: [0.015, 0.015, 0.03],
            collision_radius: 0.31,
            landing_gear_height: 0.12,
            rotors: vec![
                RotorSpec { pos_frd: pts[0], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: pts[1], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: pts[2], spin_dir: -1.0, ca_km: -0.05 },
                RotorSpec { pos_frd: pts[3], spin_dir: -1.0, ca_km: -0.05 },
            ],
            thr_mdl_fac: DEFAULT_THR_MDL_FAC,
            gains: PX4Gains::default(),
            battery: BatteryConfig {
                enabled: false,
                cells: 3,
                full_voltage: 12.6,
                nominal_voltage: 11.1,
                empty_voltage: 10.5,
                capacity_mah: 3500.0,
                internal_resistance_ohm: 0.020,
                hover_current_a: 15.0,
            },
        }
    }

    /// Holybro PX4Vision Autonomy Dev Kit (`4006_gz_px4vision` + `Tools/simulation/gz/models/px4vision/model.sdf`).
    pub fn px4vision() -> Self {
        let mut gains = PX4Gains::default();
        gains.mc_rollrate_d = 0.0015;
        gains.mc_pitchrate_d = 0.0015;
        gains.mc_yawrate_p = 0.30;
        gains.mpc_xy_vel_max = 5.0;
        gains.mpc_xy_vel_p_acc = 1.58;
        gains.mpc_z_vel_p_acc = 5.0;
        gains.mpc_z_vel_i_acc = 3.0;

        Self {
            name: "px4vision".to_string(),
            px4_airframe_id: "4006_gz_px4vision".to_string(),
            mass: 1.520,
            inertia_diag: [0.029376, 0.030410, 0.056725],
            motor_constant: 8.54858e-6,
            moment_constant: 0.06,
            max_rot_velocity: 1000.0,
            idle_rot_velocity: 150.0,
            time_constant_up: 0.0125,
            time_constant_down: 0.025,
            rotor_drag_coeff: 8.06428e-4,
            rolling_moment_coeff: 1.0e-6,
            linear_drag_coeff: [0.04, 0.04, 0.06],
            quad_drag_coeff: [0.015, 0.015, 0.03],
            collision_radius: 0.24,
            landing_gear_height: 0.11,
            rotors: vec![
                RotorSpec { pos_frd: [0.0935, 0.107, -0.03], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: [-0.0935, -0.107, -0.03], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: [0.0935, -0.107, -0.03], spin_dir: -1.0, ca_km: -0.05 },
                RotorSpec { pos_frd: [-0.0935, 0.107, -0.03], spin_dir: -1.0, ca_km: -0.05 },
            ],
            thr_mdl_fac: 0.3,
            gains,
            battery: BatteryConfig {
                enabled: false,
                cells: 4,
                full_voltage: 16.8,
                nominal_voltage: 14.8,
                empty_voltage: 14.0,
                capacity_mah: 3300.0,
                internal_resistance_ohm: 0.022,
                hover_current_a: 16.0,
            },
        }
    }

    /// Yuneec Typhoon H480 6-rotor Hexarotor-X (`6011_gazebo-classic_typhoon_h480` + `typhoon_h480.sdf.jinja`).
    pub fn typhoon_h480() -> Self {
        let mut gains = PX4Gains::default();
        gains.mc_roll_p = 9.0;
        gains.mc_pitch_p = 9.0;
        gains.mc_rollrate_p = 0.08;
        gains.mc_rollrate_i = 0.04;
        gains.mc_rollrate_d = 0.001;
        gains.mc_pitchrate_p = 0.08;
        gains.mc_pitchrate_i = 0.04;
        gains.mc_pitchrate_d = 0.001;
        gains.mpc_xy_vel_p_acc = 3.0;
        gains.mpc_xy_vel_i_acc = 4.0;

        Self {
            name: "typhoon_h480".to_string(),
            px4_airframe_id: "6011_gazebo-classic_typhoon_h480".to_string(),
            mass: 2.665,
            inertia_diag: [0.034618, 0.036752, 0.035117],
            motor_constant: 8.54858e-6,
            moment_constant: 0.06,
            max_rot_velocity: 1500.0,
            idle_rot_velocity: 100.0,
            time_constant_up: 0.0125,
            time_constant_down: 0.025,
            rotor_drag_coeff: 8.06428e-4,
            rolling_moment_coeff: 1.0e-6,
            linear_drag_coeff: [0.06, 0.06, 0.09],
            quad_drag_coeff: [0.025, 0.025, 0.045],
            collision_radius: 0.38,
            landing_gear_height: 0.21,
            rotors: vec![
                // Exact PX4 6011 hex-X geometry at typhoon_h480.sdf.jinja arm radius R=0.242705m (CoM-centered FRD)
                RotorSpec { pos_frd: [0.0, 0.242705, -0.082219], spin_dir: -1.0, ca_km: -0.05 },        // M0 Right (CW)
                RotorSpec { pos_frd: [0.0, -0.242705, -0.082219], spin_dir: 1.0, ca_km: 0.05 },         // M1 Left (CCW)
                RotorSpec { pos_frd: [0.210189, -0.121353, -0.082219], spin_dir: -1.0, ca_km: -0.05 },  // M2 Front-Left (CW)
                RotorSpec { pos_frd: [-0.210189, 0.121353, -0.082219], spin_dir: 1.0, ca_km: 0.05 },    // M3 Back-Right (CCW)
                RotorSpec { pos_frd: [0.210189, 0.121353, -0.082219], spin_dir: 1.0, ca_km: 0.05 },     // M4 Front-Right (CCW)
                RotorSpec { pos_frd: [-0.210189, -0.121353, -0.082219], spin_dir: -1.0, ca_km: -0.05 }, // M5 Back-Left (CW)
            ],
            thr_mdl_fac: DEFAULT_THR_MDL_FAC,
            gains,
            battery: BatteryConfig {
                enabled: false,
                cells: 4,
                full_voltage: 16.8,
                nominal_voltage: 14.8,
                empty_voltage: 14.0,
                capacity_mah: 5400.0,
                internal_resistance_ohm: 0.020,
                hover_current_a: 24.0,
            },
        }
    }

    /// Holybro QAV250 250mm Agile FPV Racing Quadrotor (`4052_holybro_qav250`).
    pub fn qav250() -> Self {
        let mut gains = PX4Gains::default();
        gains.mc_roll_p = 8.0;
        gains.mc_pitch_p = 8.0;
        gains.mc_yaw_p = 4.0;
        gains.mc_rollrate_max_deg = 1200.0;
        gains.mc_pitchrate_max_deg = 1200.0;
        gains.mc_yawrate_max_deg = 600.0;
        gains.mc_rollrate_p = 0.076;
        gains.mc_rollrate_i = 0.30;
        gains.mc_rollrate_d = 0.0012;
        gains.mc_pitchrate_p = 0.082;
        gains.mc_pitchrate_i = 0.35;
        gains.mc_pitchrate_d = 0.0012;
        gains.mc_yawrate_p = 0.25;
        gains.mc_yawrate_i = 0.30;
        gains.dgyro_cutoff_hz = 45.0;
        gains.mpc_thr_min = 0.05;
        gains.mpc_z_vel_i_acc = 1.7;

        Self {
            name: "qav250".to_string(),
            px4_airframe_id: "4052_holybro_qav250".to_string(),
            mass: 0.560,
            inertia_diag: [0.0029, 0.0033, 0.0056],
            motor_constant: 1.95e-6,
            moment_constant: 0.014,
            max_rot_velocity: 2000.0,
            idle_rot_velocity: 150.0,
            time_constant_up: 0.009,
            time_constant_down: 0.018,
            rotor_drag_coeff: 3.5e-5,
            rolling_moment_coeff: 1.0e-6,
            linear_drag_coeff: [0.025, 0.025, 0.04],
            quad_drag_coeff: [0.010, 0.010, 0.02],
            collision_radius: 0.19,
            landing_gear_height: 0.055,
            rotors: vec![
                RotorSpec { pos_frd: [0.0884, 0.0884, -0.025], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: [-0.0884, -0.0884, -0.025], spin_dir: 1.0, ca_km: 0.05 },
                RotorSpec { pos_frd: [0.0884, -0.0884, -0.025], spin_dir: -1.0, ca_km: -0.05 },
                RotorSpec { pos_frd: [-0.0884, 0.0884, -0.025], spin_dir: -1.0, ca_km: -0.05 },
            ],
            thr_mdl_fac: 0.3,
            gains,
            battery: BatteryConfig {
                enabled: false,
                cells: 4,
                full_voltage: 16.8,
                nominal_voltage: 14.8,
                empty_voltage: 14.0,
                capacity_mah: 1500.0,
                internal_resistance_ohm: 0.018,
                hover_current_a: 11.0,
            },
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "x500" => Some(Self::x500()),
            "iris" => Some(Self::iris()),
            "px4vision" => Some(Self::px4vision()),
            "typhoon_h480" => Some(Self::typhoon_h480()),
            "qav250" => Some(Self::qav250()),
            _ => None,
        }
    }
}
