//! Official PX4-Autopilot airframe presets (single source of truth):
//! - `x500` (`4001_gz_x500`, 4-rotor 500mm symmetric-X quadrotor)
//! - `iris` (`10015_gazebo-classic_iris`, 4-rotor wide asymmetric-X quadrotor)
//! - `px4vision` (`4006_gz_px4vision`, 4-rotor 284mm compact vision quadrotor)
//! - `typhoon_h480` (`6011_gazebo-classic_typhoon_h480`, 6-rotor hexarotor-X with CGO3 gimbal)
//! - `qav250` (`4052_holybro_qav250`, 4-rotor 250mm agile FPV racing quadrotor)

use crate::frames::{Vec3, GRAVITY};
use crate::thrust_mapper::{HoverCalibration, ThrustMapper, ThrustMapperConfig};
use serde::{Deserialize, Serialize};

/// Maximum supported rotor count for zero-allocation stack storage in RK4 & Rayon hot loops.
pub const MAX_ROTORS: usize = 8;

/// Built-in official PX4 airframe keys in canonical display order.
pub const BUILTIN_AIRFRAME_NAMES: [&str; 5] =
    ["x500", "iris", "px4vision", "typhoon_h480", "qav250"];

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct RotorSpec {
    pub pos_frd: Vec3,
    #[serde(default)]
    pub allocation: Option<[f64; 2]>,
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
    #[serde(default = "default_gyro_cutoff")]
    pub gyro_cutoff_hz: f64,
}

fn default_gyro_cutoff() -> f64 {
    40.0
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
            gyro_cutoff_hz: default_gyro_cutoff(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AirframeSpec {
    pub name: String,
    pub px4_airframe_id: String,
    #[serde(default)]
    pub input_scaling: Option<f64>,
    #[serde(default)]
    pub classic: bool,
    #[serde(default)]
    pub provider: String,
    #[serde(default)]
    pub firmware_hover: Option<f64>,
    #[serde(default)]
    pub provenance: serde_json::Value,
    pub mass: f64,
    pub inertia_diag: Vec3,
    /// Symmetric FRD tensor entries [Ixy, Ixz, Iyz] at the mass center, kg m^2.
    #[serde(default)]
    pub inertia_offdiag: Vec3,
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
        (self.num_rotors() as f64)
            * self.motor_constant
            * self.max_rot_velocity
            * self.max_rot_velocity
            / self.mass
    }

    pub fn hover_rot_velocity(&self) -> f64 {
        ((self.mass * GRAVITY) / ((self.num_rotors() as f64) * self.motor_constant))
            .max(0.0)
            .sqrt()
    }

    /// Hover motor command `u_hover` in `[0, 1]` at nominal voltage (input to `Quad6DoF`).
    pub fn hover_motor_cmd(&self) -> f64 {
        let span = self.span();
        ((self.hover_rot_velocity() - self.idle_rot_velocity) / span).clamp(0., 1.)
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
        let nom_v = if self.battery.enabled {
            self.battery.nominal_voltage
        } else {
            0.0
        };
        let mut cfg = ThrustMapperConfig::from_motor_params_full(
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
        );
        cfg.idle_ratio = self.idle_rot_velocity / self.span();
        cfg.hover_throttle = self.hover_motor_cmd();
        cfg.hover_thrust_norm = self.hover_thrust_norm();
        cfg
    }

    pub fn span(&self) -> f64 {
        self.input_scaling
            .unwrap_or(self.max_rot_velocity - self.idle_rot_velocity)
            .max(1e-6)
    }

    pub fn x500() -> Self {
        Self::from_name("x500").unwrap()
    }
    pub fn iris() -> Self {
        Self::from_name("iris").unwrap()
    }
    pub fn px4vision() -> Self {
        Self::from_name("px4vision").unwrap()
    }
    pub fn typhoon_h480() -> Self {
        Self::from_name("typhoon_h480").unwrap()
    }
    pub fn qav250() -> Self {
        Self::from_name("qav250").unwrap()
    }

    pub fn from_name(name: &str) -> Option<Self> {
        let key = name.trim().to_ascii_lowercase();
        if !valid_key(&key) {
            return None;
        }
        if let Some(model) = catalog().get(&key) {
            let mut spec = model.spec.clone();
            spec.provenance = model.metadata.clone();
            return Some(spec);
        }
        let path = registry_root().join(&key).join("profile.json");
        let s: Self = serde_json::from_slice(&std::fs::read(path).ok()?).ok()?;
        (s.name == key && s.validate().is_ok()).then_some(s)
    }

    pub fn names() -> Vec<String> {
        let mut keys: Vec<_> = Self::list_builtin().iter().map(|s| s.to_string()).collect();
        for key in catalog().keys() {
            if !keys.contains(key) {
                keys.push(key.clone());
            }
        }
        if let Ok(dirs) = std::fs::read_dir(registry_root()) {
            for item in dirs.flatten() {
                let name = item.file_name().to_string_lossy().to_string();
                if !keys.contains(&name)
                    && Self::from_name(&name).is_some()
                    && item.path().join("model.xml").is_file()
                {
                    keys.push(name);
                }
            }
        }
        keys
    }

    pub fn inertia_tensor(&self) -> [Vec3; 3] {
        let [x, y, z] = self.inertia_diag;
        let [xy, xz, yz] = self.inertia_offdiag;
        [[x, xy, xz], [xy, y, yz], [xz, yz, z]]
    }

    pub fn inverse_inertia(&self) -> Option<[Vec3; 3]> {
        use crate::frames::{v3_cross, v3_dot};
        let [a, b, c] = self.inertia_tensor();
        let adj = [v3_cross(b, c), v3_cross(c, a), v3_cross(a, b)];
        let det = v3_dot(a, adj[0]);
        // Sylvester's criterion for a symmetric positive definite matrix.
        if !(a[0] > 0. && adj[2][2] > 0. && det > 0. && det.is_finite()) {
            return None;
        }
        let inverse = adj.map(|row| row.map(|v| v / det));
        inverse
            .iter()
            .flatten()
            .all(|v| v.is_finite())
            .then_some(inverse)
    }

    pub fn validate(&self) -> Result<(), String> {
        let n = self.rotors.len();
        if !valid_key(&self.name)
            || !matches!(n, 4 | 6 | 8)
            || self.mass <= 0.
            || self.inverse_inertia().is_none()
            || self.motor_constant <= 0.
            || self.moment_constant <= 0.
            || self.time_constant_up <= 0.
            || self.time_constant_down <= 0.
            || !(0.0..=1.0).contains(&self.thr_mdl_fac)
            || self.idle_rot_velocity < 0.
            || self.hover_rot_velocity() <= self.idle_rot_velocity
            || self.hover_rot_velocity()
                >= self
                    .max_rot_velocity
                    .min(self.idle_rot_velocity + self.span())
            || self.collision_radius <= 0.
            || self.landing_gear_height <= 0.
            || self
                .rotors
                .iter()
                .any(|r| r.spin_dir.abs() != 1. || r.ca_km * r.spin_dir <= 0.)
        {
            return Err("Invalid ID, rotor layout, inertia or hover envelope".into());
        }
        let g = &self.gains;
        let b = &self.battery;
        if [
            g.mpc_xy_vel_max,
            g.mpc_z_vel_max_up,
            g.mpc_z_vel_max_dn,
            g.mpc_xy_vel_p_acc,
            g.mpc_z_vel_p_acc,
            g.mc_rollrate_max_deg,
            g.mc_pitchrate_max_deg,
            g.mc_yawrate_max_deg,
            g.mc_pr_int_lim,
            g.mc_rr_int_lim,
            g.mc_yr_int_lim,
            g.dgyro_cutoff_hz,
        ]
        .iter()
        .any(|v| *v <= 0.)
            || g.gyro_cutoff_hz < 0.
            || !(0.0..=1.).contains(&g.mc_yaw_weight)
            || !(0.0..90.).contains(&g.mpc_tiltmax_air_deg)
            || g.mpc_thr_min < 0.
            || g.mpc_thr_max > 1.
            || g.mpc_thr_min >= self.hover_thrust_norm()
            || g.mpc_thr_max <= self.hover_thrust_norm()
            || self.rotor_drag_coeff < 0.
            || self.rolling_moment_coeff < 0.
            || self
                .firmware_hover
                .is_some_and(|v| !(0.01..=1.).contains(&v))
            || self
                .linear_drag_coeff
                .iter()
                .chain(&self.quad_drag_coeff)
                .any(|v| *v < 0.)
            || (b.enabled
                && (b.cells == 0
                    || b.capacity_mah <= 0.
                    || b.internal_resistance_ohm < 0.
                    || b.empty_voltage <= 0.
                    || b.empty_voltage >= b.nominal_voltage
                    || b.nominal_voltage >= b.full_voltage))
        {
            return Err("Invalid control limits, drag or battery envelope".into());
        }
        let mut basis = Vec::<[f64; 4]>::new();
        for r in &self.rotors {
            let [x, y] = r.allocation.unwrap_or([r.pos_frd[0], r.pos_frd[1]]);
            let mut row = [x, y, r.ca_km, 1.];
            for v in &basis {
                let dot = (0..4).map(|i| v[i] * row[i]).sum::<f64>();
                for i in 0..4 {
                    row[i] -= dot * v[i];
                }
            }
            let norm = row.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-8 {
                basis.push(row.map(|v| v / norm));
            }
        }
        if basis.len() != 4 {
            return Err("Singular control allocation".into());
        }
        Ok(())
    }

    pub fn register(&self) -> Result<(), String> {
        self.validate()?;
        if catalog().contains_key(&self.name) {
            return Err("Choose a new ID for this profile".into());
        }
        let dir = registry_root().join(&self.name);
        let root = registry_root();
        std::fs::create_dir_all(&root).map_err(|e| e.to_string())?;
        let temp = root.join(format!(".{}-{}", self.name, std::process::id()));
        std::fs::create_dir(&temp).map_err(|e| e.to_string())?;
        let result = (|| -> std::io::Result<()> {
            std::fs::write(temp.join("profile.json"), serde_json::to_vec_pretty(self)?)?;
            std::fs::write(temp.join("model.xml"), self.visual())?;
            std::fs::rename(&temp, dir)
        })();
        if result.is_err() {
            let _ = std::fs::remove_dir_all(temp);
        }
        result.map_err(|e| format!("Profile already exists or cannot be installed: {e}"))
    }

    fn visual(&self) -> String {
        let mut xml = format!(
            r#"<mujoco><worldbody><body name="drone" mocap="true" pos="0 0 1.5">
<geom name="drone_col_sphere" group="3" type="sphere" size="{}" rgba="1 0 0 0.2"/>
<geom type="box" size=".065 .045 .03" group="2" contype="0" conaffinity="0" rgba=".16 .2 .25 1"/>
<camera name="fpv_cam" pos=".09 0 0" xyaxes="0 -1 0 0 0 1" fovy="58"/>
<camera name="track_cam" pos="-1.6 0 .65" xyaxes="0 -1 0 .35 0 .94"/>"#,
            self.collision_radius
        );
        for r in &self.rotors {
            let [x, y, z] = r.pos_frd;
            let pos = format!("{} {} {}", x, -y, -z);
            let color = if r.spin_dir > 0. {
                "0 .7 .65 .8"
            } else {
                "1 .42 .1 .8"
            };
            xml += &format!(
                r#"<geom type="capsule" fromto="0 0 0 {pos}" size=".012" contype="0" conaffinity="0" group="2"/>
<geom type="cylinder" pos="{pos}" size="{} .005" rgba="{color}" contype="0" conaffinity="0" group="2"/>"#,
                0.38 * x.hypot(y)
            );
        }
        xml + "</body></worldbody></mujoco>"
    }
}

#[derive(Deserialize)]
struct CatalogRecord {
    spec: AirframeSpec,
    visual: String,
    metadata: serde_json::Value,
}
fn catalog() -> &'static std::collections::BTreeMap<String, CatalogRecord> {
    static DB: std::sync::OnceLock<std::collections::BTreeMap<String, CatalogRecord>> =
        std::sync::OnceLock::new();
    DB.get_or_init(|| {
        serde_json::from_str(include_str!("../../../assets/airframes.json"))
            .expect("Invalid catalog")
    })
}
fn valid_key(s: &str) -> bool {
    s.len() <= 48
        && s.as_bytes().first().is_some_and(u8::is_ascii_lowercase)
        && s.bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
}
pub fn registry_root() -> std::path::PathBuf {
    if let Some(root) = std::env::var_os("HEAVENJO_REGISTRY") {
        return root.into();
    }
    std::path::PathBuf::from(
        std::env::var_os("USERPROFILE")
            .or_else(|| std::env::var_os("HOME"))
            .unwrap_or_else(|| ".".into()),
    )
    .join(".heavenjo/airframes")
}
pub fn visual_path(key: &str, assets: &std::path::Path) -> Option<std::path::PathBuf> {
    if !valid_key(key) {
        return None;
    }
    if let Some(record) = catalog().get(key) {
        return Some(assets.join(&record.visual));
    }
    Some(registry_root().join(key).join("model.xml")).filter(|p| p.is_file())
}
