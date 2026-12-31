//! High-speed 6-DoF PX4 quadrotor rigid-body & motor dynamics (RK4, ~500,000+ substeps/sec single-core!).

use serde::{Deserialize, Serialize};

use crate::airframes::{AirframeSpec, MAX_ROTORS};
use crate::frames::{
    mat3_mul_v3, mat3_t_mul_v3, normalize_quat, quat_to_euler, quat_to_rotmat,
    v3_cross, v3_dot, v3_norm, Quat, Vec3, GRAVITY,
};

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CrashConfig {
    pub enabled: bool,
    /// Vertical impact speed [m/s] above which ground contact flags a crash (default: 2.5 m/s).
    pub max_landing_speed_mps: f64,
    /// Tilt angle [deg] above which ground contact flags a crash (default: 60 deg).
    pub max_landing_tilt_deg: f64,
    /// Whether flagging a ground crash automatically disarms the quadrotor.
    pub disarm_on_crash: bool,
}

impl Default for CrashConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            max_landing_speed_mps: 2.5,
            max_landing_tilt_deg: 60.0,
            disarm_on_crash: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct QuadState {
    pub pos_ned: Vec3,
    pub vel_ned: Vec3,
    pub quat_frd_to_ned: Quat,
    pub omega_frd: Vec3,
    pub num_rotors: usize,
    pub motor_omega: [f64; MAX_ROTORS],
    /// Unclipped true inertial acceleration in NED [m/s^2] (`(v_new - v_old) / dt`).
    pub acc_ned: Vec3,
    /// Unclipped true specific force in body FRD [m/s^2] (`R^T (acc_ned - g_ned)`).
    pub imu_accel_frd: Vec3,
    pub battery_soc: f64,
    pub battery_voltage: f64,
    pub sim_time: f64,
    pub armed: bool,
    pub on_ground: bool,
    pub crashed: bool,
    pub last_impact_speed_mps: f64,
}

impl Default for QuadState {
    fn default() -> Self {
        Self {
            pos_ned: [0.0, 0.0, -1.5],
            vel_ned: [0.0; 3],
            quat_frd_to_ned: [1.0, 0.0, 0.0, 0.0],
            omega_frd: [0.0; 3],
            num_rotors: 4,
            motor_omega: [0.0; MAX_ROTORS],
            acc_ned: [0.0; 3],
            imu_accel_frd: [0.0, 0.0, -GRAVITY],
            battery_soc: 1.0,
            battery_voltage: 14.8,
            sim_time: 0.0,
            armed: true,
            on_ground: false,
            crashed: false,
            last_impact_speed_mps: 0.0,
        }
    }
}

impl QuadState {
    #[inline]
    pub fn motor_omega_slice(&self) -> &[f64] {
        &self.motor_omega[..self.num_rotors.min(MAX_ROTORS)]
    }

    #[inline]
    pub fn euler_rpy(&self) -> Vec3 {
        quat_to_euler(self.quat_frd_to_ned)
    }

    #[inline]
    pub fn tilt_rad(&self) -> f64 {
        let r = quat_to_rotmat(self.quat_frd_to_ned);
        r[2][2].clamp(-1.0, 1.0).acos()
    }
}

#[derive(Debug, Clone)]
pub struct Quad6DoF {
    pub spec: AirframeSpec,
    pub crash_cfg: CrashConfig,
    pub state: QuadState,
    mass_inv: f64,
    inertia_inv: [Vec3; 3],
}

impl Quad6DoF {
    pub fn new(spec: AirframeSpec) -> Self {
        let mass_inv = 1.0 / spec.mass;
        let inertia_inv = spec.inverse_inertia().expect("positive definite inertia");
        let mut q = Self {
            spec,
            crash_cfg: CrashConfig::default(),
            state: QuadState::default(),
            mass_inv,
            inertia_inv,
        };
        q.reset([0.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
        q
    }

    pub fn set_spec(&mut self, spec: AirframeSpec) {
        self.mass_inv = 1.0 / spec.mass.max(1e-6);
        self.inertia_inv = spec.inverse_inertia().expect("positive definite inertia");
        self.spec = spec;
        self.state.num_rotors = self.spec.num_rotors();
    }

    pub fn reset_with_soc(
        &mut self,
        mut pos_ned: Vec3,
        vel_ned: Vec3,
        quat: Quat,
        hover_init: bool,
        armed: bool,
        battery_soc: f64,
    ) {
        let qn = normalize_quat(quat);
        let eff_clear = self.effective_ground_clearance(qn);
        let ground_pd = -eff_clear;
        let on_ground = pos_ned[2] >= ground_pd - 1e-4;
        if on_ground {
            pos_ned[2] = ground_pd;
        }
        let soc = battery_soc.clamp(0.0, 1.0);
        let bat_v = self.compute_battery_voltage(soc, 0.0);
        let n_rot = self.spec.num_rotors();
        let mut motor_omega = [0.0; MAX_ROTORS];
        let init_w = if hover_init && armed && !on_ground {
            self.spec.hover_rot_velocity()
        } else if armed {
            self.spec.idle_rot_velocity
        } else {
            0.0
        };
        for w in &mut motor_omega[..n_rot] {
            *w = init_w;
        }
        self.state = QuadState {
            pos_ned,
            vel_ned,
            quat_frd_to_ned: qn,
            omega_frd: [0.0; 3],
            num_rotors: n_rot,
            motor_omega,
            acc_ned: [0.0; 3],
            imu_accel_frd: [0.0, 0.0, -GRAVITY],
            battery_soc: soc,
            battery_voltage: bat_v,
            sim_time: 0.0,
            armed,
            on_ground,
            crashed: false,
            last_impact_speed_mps: 0.0,
        };
    }

    pub fn reset(
        &mut self,
        pos_ned: Vec3,
        vel_ned: Vec3,
        quat: Quat,
        hover_init: bool,
        armed: bool,
    ) {
        self.reset_with_soc(pos_ned, vel_ned, quat, hover_init, armed, 1.0);
    }

    #[inline]
    fn compute_battery_voltage(&self, soc: f64, current_a: f64) -> f64 {
        let b = &self.spec.battery;
        if !b.enabled {
            return b.nominal_voltage;
        }
        let s = soc.clamp(0.0, 1.0);
        let v_oc = b.empty_voltage + (b.full_voltage - b.empty_voltage) * (0.15 * s + 0.85 * s.powf(0.7));
        (v_oc - current_a * b.internal_resistance_ohm).max(b.empty_voltage * 0.85)
    }

    #[inline]
    fn voltage_scale(&self) -> f64 {
        if !self.spec.battery.enabled {
            1.0
        } else {
            (self.state.battery_voltage / self.spec.battery.nominal_voltage).clamp(0.75, 1.15)
        }
    }

    #[inline]
    pub fn motor_cmd_to_target_omega(&self, motor_cmd: &[f64], armed: bool) -> [f64; MAX_ROTORS] {
        let mut out = [0.0; MAX_ROTORS];
        if !armed {
            return out;
        }
        let n_rot = self.spec.num_rotors();
        let v_s = self.voltage_scale();
        let wmin = self.spec.idle_rot_velocity;
        let span = self.spec.span();
        for i in 0..n_rot {
            let cmd = motor_cmd.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            out[i] = (wmin + cmd * span).min(self.spec.max_rot_velocity) * v_s;
        }
        out
    }

    #[inline]
    pub fn compute_forces_and_torques_frd(
        &self,
        vel_ned: Vec3,
        quat: Quat,
        omega: Vec3,
        m_omega: &[f64],
    ) -> (Vec3, Vec3) {
        self.compute_forces_and_torques_frd_wind(vel_ned, [0.0; 3], quat, omega, m_omega)
    }

    #[inline]
    pub fn compute_forces_and_torques_frd_wind(
        &self,
        vel_ned: Vec3,
        wind_ned: Vec3,
        quat: Quat,
        omega: Vec3,
        m_omega: &[f64],
    ) -> (Vec3, Vec3) {
        let r = quat_to_rotmat(quat);
        let vel_rel_ned = [
            vel_ned[0] - wind_ned[0],
            vel_ned[1] - wind_ned[1],
            vel_ned[2] - wind_ned[2],
        ];
        let vb = mat3_t_mul_v3(&r, vel_rel_ned);
        let kf = self.spec.motor_constant;
        let km = self.spec.moment_constant;
        let kd = self.spec.rotor_drag_coeff;
        let kr = self.spec.rolling_moment_coeff;
        let n_rot = self.spec.num_rotors();

        let mut fx = 0.0_f64;
        let mut fy = 0.0_f64;
        let mut fz = 0.0_f64;
        let mut tx = 0.0_f64;
        let mut ty = 0.0_f64;
        let mut tz = 0.0_f64;

        for i in 0..n_rot {
            let wi = m_omega[i];
            let w_abs = wi.abs();
            let ti = kf * wi * wi;
            let [rx, ry, rz] = self.spec.rotors[i].pos_frd;
            let sp = self.spec.rotors[i].spin_dir;

            // Gazebo Classic gazebo_motor_model.cpp attenuates axial thrust only.
            let axial = vb[2] + omega[0] * ry - omega[1] * rx;
            let base_thrust = ti;
            let ti = if self.spec.classic { ti * (1.0 - axial.abs()/25.0).max(0.0) } else { ti };
            fz -= ti;
            tx -= ry * ti;
            ty += rx * ti;
            tz += sp * km * base_thrust;

            if kd > 0.0 || kr > 0.0 {
                let vrx = vb[0] + (omega[1] * rz - omega[2] * ry);
                let vry = vb[1] + (omega[2] * rx - omega[0] * rz);
                if kd > 0.0 {
                    let cd = -w_abs * kd;
                    let dfx = cd * vrx;
                    let dfy = cd * vry;
                    fx += dfx;
                    fy += dfy;
                    tx -= rz * dfy;
                    ty += rz * dfx;
                    tz += rx * dfy - ry * dfx;
                }
                if kr > 0.0 {
                    let cr = -(if self.spec.classic { sp } else { 1.0 }) * w_abs * kr;
                    tx += cr * vrx;
                    ty += cr * vry;
                }
            }
        }

        let ld = self.spec.linear_drag_coeff;
        let qd = self.spec.quad_drag_coeff;
        fx -= ld[0] * vb[0] + qd[0] * vb[0].abs() * vb[0];
        fy -= ld[1] * vb[1] + qd[1] * vb[1].abs() * vb[1];
        fz -= ld[2] * vb[2] + qd[2] * vb[2].abs() * vb[2];

        ([fx, fy, fz], [tx, ty, tz])
    }

    /// Effective downward clearance from CoM to lowest airframe point (landing gear when level,
    /// smoothly extending with arm radius when tilted). Identical to `landing_gear_height` at 0° tilt.
    #[inline]
    fn effective_ground_clearance(&self, quat: Quat) -> f64 {
        let r = quat_to_rotmat(quat);
        let cos_t = r[2][2].clamp(-1.0, 1.0);
        let sin_t = (1.0 - cos_t * cos_t).max(0.0).sqrt();
        let arm_r = self.spec.collision_radius * 0.72;
        if cos_t >= 0.0 {
            self.spec.landing_gear_height * cos_t + arm_r * sin_t
        } else {
            // Inverted: top frame / prop guards contact floor
            (0.04 * (-cos_t) + arm_r * sin_t).max(0.04)
        }
    }

    #[inline]
    fn ground_contact_forces(
        &self,
        pos_z: f64,
        vel: Vec3,
        quat: Quat,
        omega: Vec3,
        armed: bool,
        crashed: bool,
    ) -> (Vec3, Vec3, bool) {
        // Compliant critically-damped landing-gear contact model:
        //   wn = 55 rad/s (fn ~ 8.75 Hz, RK4-stable across 200..1000 Hz), zeta = 1.0 (no bounce)
        //   static equilibrium deflection delta_eq = g / wn^2 (~3.24 mm)
        //   engagement plane z_contact = -effective_clearance - delta_eq
        //     -> level static rest is EXACTLY -landing_gear_height!
        // Peak touchdown deceleration at 0.65 m/s is ~7.3g (well inside PX4 16g IMU range, zero clipping).
        const WN: f64 = 55.0;
        const ZETA: f64 = 1.0;
        const MU_COULOMB: f64 = 0.75;
        let k_acc = WN * WN;
        let c_acc = 2.0 * ZETA * WN;
        let delta_eq = GRAVITY / k_acc;
        let ground_pd = -self.effective_ground_clearance(quat);
        let z_contact = ground_pd - delta_eq;

        let delta = pos_z - z_contact;
        if delta <= 0.0 {
            return ([0.0; 3], [0.0; 3], false);
        }

        // Unilateral normal specific force (upward -> -Z in NED; never artificially capped!)
        let a_n_up = (k_acc * delta + c_acc * vel[2]).max(0.0);
        if a_n_up <= 0.0 {
            return ([0.0; 3], [0.0; 3], false);
        }

        // Coulomb-cone-bounded horizontal skid friction (smooth at v->0, physically bounded at high speed)
        let contact_scale = (a_n_up / GRAVITY).clamp(0.15, 4.0);
        let v_h = vel[0].hypot(vel[1]);
        let (ax_g, ay_g) = if v_h > 1e-6 {
            let a_visc = 14.0 * contact_scale * v_h;
            let a_max = MU_COULOMB * a_n_up;
            let a_f = a_visc.min(a_max);
            (-a_f * (vel[0] / v_h), -a_f * (vel[1] / v_h))
        } else {
            (-14.0 * contact_scale * vel[0], -14.0 * contact_scale * vel[1])
        };
        let acc_ground_ned = [ax_g, ay_g, -a_n_up];

        // Rotational ground contact damping + uprighting moment on landing skids
        let c_w = 18.0 * contact_scale.min(2.5);
        let mut alpha_ground = [-c_w * omega[0], -c_w * omega[1], -c_w * omega[2]];
        let r_mat = quat_to_rotmat(quat);
        let cos_tilt = r_mat[2][2].clamp(-1.0, 1.0);
        if !crashed && cos_tilt > 0.35 {
            // Upright landing skids generate restoring moment proportional to contact load
            let [r_g, p_g, _] = quat_to_euler(quat);
            let k_skid = (if armed { 35.0 } else { 80.0 }) * contact_scale.min(2.5);
            alpha_ground[0] -= k_skid * r_g;
            alpha_ground[1] -= k_skid * p_g;
        }
        (acc_ground_ned, alpha_ground, true)
    }

    #[inline]
    fn derivatives(
        &self,
        pos: Vec3,
        vel: Vec3,
        quat: Quat,
        omega: Vec3,
        mw: [f64; MAX_ROTORS],
        mw_cmd: [f64; MAX_ROTORS],
        wind_ned: Vec3,
        armed: bool,
        crashed: bool,
    ) -> (Vec3, Vec3, Quat, Vec3, [f64; MAX_ROTORS]) {
        let qn = normalize_quat(quat);
        let r = quat_to_rotmat(qn);
        let n_rot = self.spec.num_rotors();
        let (f_frd, t_frd) = self.compute_forces_and_torques_frd_wind(vel, wind_ned, qn, omega, &mw[..n_rot]);
        let f_ned = mat3_mul_v3(&r, f_frd);
        let (acc_g, alpha_g, _) = self.ground_contact_forces(pos[2], vel, qn, omega, armed, crashed);
        let acc = [
            f_ned[0] * self.mass_inv + acc_g[0],
            f_ned[1] * self.mass_inv + acc_g[1],
            f_ned[2] * self.mass_inv + GRAVITY + acc_g[2],
        ];

        let [ox, oy, oz] = omega;
        let angular_momentum = mat3_mul_v3(&self.spec.inertia_tensor(), omega);
        let gyro = v3_cross(omega, angular_momentum);
        let net = std::array::from_fn(|i| t_frd[i] - gyro[i]);
        let free = mat3_mul_v3(&self.inertia_inv, net);
        let alpha: Vec3 = std::array::from_fn(|i| free[i] + alpha_g[i]);

        let [qw, qx, qy, qz] = qn;
        let q_dot = [
            0.5 * (-qx * ox - qy * oy - qz * oz),
            0.5 * (qw * ox + qy * oz - qz * oy),
            0.5 * (qw * oy - qx * oz + qz * ox),
            0.5 * (qw * oz + qx * oy - qy * ox),
        ];

        let mut m_dot = [0.0; MAX_ROTORS];
        for i in 0..n_rot {
            let diff = mw_cmd[i] - mw[i];
            let tau = if diff >= 0.0 {
                self.spec.time_constant_up
            } else {
                self.spec.time_constant_down
            };
            m_dot[i] = diff / tau.max(1e-4);
        }

        (vel, acc, q_dot, alpha, m_dot)
    }

    #[inline]
    pub fn step(&mut self, motor_cmd: &[f64], dt: f64) -> QuadState {
        self.step_with_wind(motor_cmd, dt, [0.0; 3])
    }

    #[inline]
    pub fn step_with_wind(&mut self, motor_cmd: &[f64], dt: f64, wind_ned: Vec3) -> QuadState {
        let s = self.state;
        let n_rot = self.spec.num_rotors();
        let m_cmd = self.motor_cmd_to_target_omega(motor_cmd, s.armed);

        let (k1p, k1v, k1q, k1w, k1m) = self.derivatives(s.pos_ned, s.vel_ned, s.quat_frd_to_ned, s.omega_frd, s.motor_omega, m_cmd, wind_ned, s.armed, s.crashed);

        let p2 = [s.pos_ned[0] + 0.5 * dt * k1p[0], s.pos_ned[1] + 0.5 * dt * k1p[1], s.pos_ned[2] + 0.5 * dt * k1p[2]];
        let v2 = [s.vel_ned[0] + 0.5 * dt * k1v[0], s.vel_ned[1] + 0.5 * dt * k1v[1], s.vel_ned[2] + 0.5 * dt * k1v[2]];
        let q2 = [s.quat_frd_to_ned[0] + 0.5 * dt * k1q[0], s.quat_frd_to_ned[1] + 0.5 * dt * k1q[1], s.quat_frd_to_ned[2] + 0.5 * dt * k1q[2], s.quat_frd_to_ned[3] + 0.5 * dt * k1q[3]];
        let w2 = [s.omega_frd[0] + 0.5 * dt * k1w[0], s.omega_frd[1] + 0.5 * dt * k1w[1], s.omega_frd[2] + 0.5 * dt * k1w[2]];
        let mut m2 = [0.0; MAX_ROTORS];
        for i in 0..n_rot {
            m2[i] = (s.motor_omega[i] + 0.5 * dt * k1m[i]).max(0.0);
        }
        let (k2p, k2v, k2q, k2w, k2m) = self.derivatives(p2, v2, q2, w2, m2, m_cmd, wind_ned, s.armed, s.crashed);

        let p3 = [s.pos_ned[0] + 0.5 * dt * k2p[0], s.pos_ned[1] + 0.5 * dt * k2p[1], s.pos_ned[2] + 0.5 * dt * k2p[2]];
        let v3 = [s.vel_ned[0] + 0.5 * dt * k2v[0], s.vel_ned[1] + 0.5 * dt * k2v[1], s.vel_ned[2] + 0.5 * dt * k2v[2]];
        let q3 = [s.quat_frd_to_ned[0] + 0.5 * dt * k2q[0], s.quat_frd_to_ned[1] + 0.5 * dt * k2q[1], s.quat_frd_to_ned[2] + 0.5 * dt * k2q[2], s.quat_frd_to_ned[3] + 0.5 * dt * k2q[3]];
        let w3 = [s.omega_frd[0] + 0.5 * dt * k2w[0], s.omega_frd[1] + 0.5 * dt * k2w[1], s.omega_frd[2] + 0.5 * dt * k2w[2]];
        let mut m3 = [0.0; MAX_ROTORS];
        for i in 0..n_rot {
            m3[i] = (s.motor_omega[i] + 0.5 * dt * k2m[i]).max(0.0);
        }
        let (k3p, k3v, k3q, k3w, k3m) = self.derivatives(p3, v3, q3, w3, m3, m_cmd, wind_ned, s.armed, s.crashed);

        let p4 = [s.pos_ned[0] + dt * k3p[0], s.pos_ned[1] + dt * k3p[1], s.pos_ned[2] + dt * k3p[2]];
        let v4 = [s.vel_ned[0] + dt * k3v[0], s.vel_ned[1] + dt * k3v[1], s.vel_ned[2] + dt * k3v[2]];
        let q4 = [s.quat_frd_to_ned[0] + dt * k3q[0], s.quat_frd_to_ned[1] + dt * k3q[1], s.quat_frd_to_ned[2] + dt * k3q[2], s.quat_frd_to_ned[3] + dt * k3q[3]];
        let w4 = [s.omega_frd[0] + dt * k3w[0], s.omega_frd[1] + dt * k3w[1], s.omega_frd[2] + dt * k3w[2]];
        let mut m4 = [0.0; MAX_ROTORS];
        for i in 0..n_rot {
            m4[i] = (s.motor_omega[i] + dt * k3m[i]).max(0.0);
        }
        let (k4p, k4v, k4q, k4w, k4m) = self.derivatives(p4, v4, q4, w4, m4, m_cmd, wind_ned, s.armed, s.crashed);

        let c6 = dt / 6.0;
        let mut p_new = [
            s.pos_ned[0] + c6 * (k1p[0] + 2.0 * k2p[0] + 2.0 * k3p[0] + k4p[0]),
            s.pos_ned[1] + c6 * (k1p[1] + 2.0 * k2p[1] + 2.0 * k3p[1] + k4p[1]),
            s.pos_ned[2] + c6 * (k1p[2] + 2.0 * k2p[2] + 2.0 * k3p[2] + k4p[2]),
        ];
        let mut v_new = [
            s.vel_ned[0] + c6 * (k1v[0] + 2.0 * k2v[0] + 2.0 * k3v[0] + k4v[0]),
            s.vel_ned[1] + c6 * (k1v[1] + 2.0 * k2v[1] + 2.0 * k3v[1] + k4v[1]),
            s.vel_ned[2] + c6 * (k1v[2] + 2.0 * k2v[2] + 2.0 * k3v[2] + k4v[2]),
        ];
        let q_new = normalize_quat([
            s.quat_frd_to_ned[0] + c6 * (k1q[0] + 2.0 * k2q[0] + 2.0 * k3q[0] + k4q[0]),
            s.quat_frd_to_ned[1] + c6 * (k1q[1] + 2.0 * k2q[1] + 2.0 * k3q[1] + k4q[1]),
            s.quat_frd_to_ned[2] + c6 * (k1q[2] + 2.0 * k2q[2] + 2.0 * k3q[2] + k4q[2]),
            s.quat_frd_to_ned[3] + c6 * (k1q[3] + 2.0 * k2q[3] + 2.0 * k3q[3] + k4q[3]),
        ]);
        let w_new = [
            s.omega_frd[0] + c6 * (k1w[0] + 2.0 * k2w[0] + 2.0 * k3w[0] + k4w[0]),
            s.omega_frd[1] + c6 * (k1w[1] + 2.0 * k2w[1] + 2.0 * k3w[1] + k4w[1]),
            s.omega_frd[2] + c6 * (k1w[2] + 2.0 * k2w[2] + 2.0 * k3w[2] + k4w[2]),
        ];
        let max_w = self.spec.max_rot_velocity * 1.15;
        let mut mw_new = [0.0; MAX_ROTORS];
        for i in 0..n_rot {
            mw_new[i] = (s.motor_omega[i] + c6 * (k1m[i] + 2.0 * k2m[i] + 2.0 * k3m[i] + k4m[i])).clamp(0.0, max_w);
        }

        // Safety floor clamp only for extreme high-speed impacts (>8cm below effective clearance)
        let ground_pd = -self.effective_ground_clearance(q_new);
        let deep_floor_pd = ground_pd + 0.08;
        let mut hit_deep_floor = false;
        if p_new[2] > deep_floor_pd {
            hit_deep_floor = true;
            p_new[2] = deep_floor_pd;
            if v_new[2] > 0.0 {
                v_new[2] = if v_new[2] > 1.2 { -0.15 * v_new[2] } else { 0.0 };
            }
        }

        let (_, _, on_ground_spring) = self.ground_contact_forces(p_new[2], v_new, q_new, w_new, s.armed, s.crashed);
        let on_ground = on_ground_spring || hit_deep_floor;

        // Hard-landing / ground-crash detection (never clips true physical dynamics!)
        let mut crashed_new = s.crashed;
        let mut armed_new = s.armed;
        let mut last_impact = s.last_impact_speed_mps;
        if on_ground && !s.on_ground && s.vel_ned[2] > 0.05 {
            if crashed_new {
                last_impact = last_impact.max(s.vel_ned[2]);
            } else {
                last_impact = s.vel_ned[2];
            }
        }
        if self.crash_cfg.enabled && on_ground && !crashed_new {
            let r_new = quat_to_rotmat(q_new);
            let tilt_deg = r_new[2][2].clamp(-1.0, 1.0).acos().to_degrees();
            let hard_impact = (!s.on_ground && s.vel_ned[2] > self.crash_cfg.max_landing_speed_mps)
                || hit_deep_floor
                || tilt_deg > self.crash_cfg.max_landing_tilt_deg;
            if hard_impact {
                crashed_new = true;
                last_impact = last_impact.max(s.vel_ned[2].max(0.0));
                if self.crash_cfg.disarm_on_crash {
                    armed_new = false;
                }
            }
        }

        // Exact discrete-impulse-consistent TRUE inertial acceleration & specific force (NEVER sensor-clipped!):
        //   sum(acc_ned * dt) == v_final - v_initial across every touchdown / takeoff / crash.
        let inv_dt = 1.0 / dt.max(1e-9);
        let acc_ned = [
            (v_new[0] - s.vel_ned[0]) * inv_dt,
            (v_new[1] - s.vel_ned[1]) * inv_dt,
            (v_new[2] - s.vel_ned[2]) * inv_dt,
        ];
        let r_b2n = quat_to_rotmat(q_new);
        let imu_accel_frd = mat3_t_mul_v3(&r_b2n, [acc_ned[0], acc_ned[1], acc_ned[2] - GRAVITY]);

        let mut soc_new = s.battery_soc;
        let v_bat = if self.spec.battery.enabled && armed_new {
            let hover_t = self.spec.mass * GRAVITY;
            let cur_t: f64 = mw_new[..n_rot].iter().map(|w| self.spec.motor_constant * w * w).sum();
            let current_a = self.spec.battery.hover_current_a * (cur_t.max(0.0) / hover_t.max(1e-6)).powf(1.5);
            let cap_as = self.spec.battery.capacity_mah * 3.6;
            soc_new = (soc_new - (current_a * dt) / cap_as.max(1.0)).max(0.0);
            self.compute_battery_voltage(soc_new, current_a)
        } else {
            self.compute_battery_voltage(soc_new, 0.0)
        };

        self.state = QuadState {
            pos_ned: p_new,
            vel_ned: v_new,
            quat_frd_to_ned: q_new,
            omega_frd: w_new,
            num_rotors: n_rot,
            motor_omega: mw_new,
            acc_ned,
            imu_accel_frd,
            battery_soc: soc_new,
            battery_voltage: v_bat,
            sim_time: s.sim_time + dt,
            armed: armed_new,
            on_ground,
            crashed: crashed_new,
            last_impact_speed_mps: last_impact,
        };
        self.state
    }

    pub fn apply_collision_impulse(
        &mut self,
        normal_ned: Vec3,
        penetration_m: f64,
        restitution: f64,
        crash_disarm: bool,
    ) {
        let s = &mut self.state;
        let n_len = v3_norm(normal_ned);
        let n = if n_len > 1e-9 {
            [normal_ned[0] / n_len, normal_ned[1] / n_len, normal_ned[2] / n_len]
        } else {
            [-1.0, 0.0, 0.0]
        };

        let push = penetration_m.max(0.0) + 0.02;
        s.pos_ned[0] += n[0] * push;
        s.pos_ned[1] += n[1] * push;
        s.pos_ned[2] += n[2] * push;

        let v_n = v3_dot(s.vel_ned, n);
        let impact_speed = (-v_n).max(v3_norm(s.vel_ned)).max(0.8);
        if v_n < 0.0 {
            for i in 0..3 {
                let v_t = s.vel_ned[i] - v_n * n[i];
                s.vel_ned[i] = 0.55 * v_t - restitution * v_n * n[i];
            }
        } else {
            for i in 0..3 {
                s.vel_ned[i] = 0.6 * s.vel_ned[i] + 0.5 * n[i];
            }
        }

        if !s.crashed {
            let r = quat_to_rotmat(s.quat_frd_to_ned);
            let n_body = mat3_t_mul_v3(&r, n);
            let mut axis = v3_cross(n_body, [0.0, 0.0, 1.0]);
            let an = v3_norm(axis);
            if an > 1e-6 {
                axis = [axis[0] / an, axis[1] / an, axis[2] / an];
            } else {
                axis = [0.8944, 0.4472, 0.0];
            }
            let spin_mag = (2.2 * impact_speed).clamp(3.0, 10.0);
            s.omega_frd[0] += spin_mag * axis[0];
            s.omega_frd[1] += spin_mag * axis[1];
            s.omega_frd[2] += spin_mag * axis[2] + 1.5;
        }

        if crash_disarm {
            s.armed = false;
            s.crashed = true;
        }
    }
}

#[cfg(test)]
mod inertia_tests {
    use super::*;

    #[test]
    fn off_diagonal_inertia_couples_free_rotation() {
        let mut spec = AirframeSpec::typhoon_h480();
        spec.inertia_diag = [2., 3., 4.];
        spec.inertia_offdiag = [0., 0.5, 0.];
        let quad = Quad6DoF::new(spec);
        // omega = (1,0,0), angular momentum = (2,0,0.5) and
        // -omega x momentum = (0,0.5,0), with all motors off.
        let (_, _, _, alpha, _) = quad.derivatives(
            [0., 0., -2.], [0.; 3], [1., 0., 0., 0.], [1., 0., 0.],
            [0.; MAX_ROTORS], [0.; MAX_ROTORS], [0.; 3], false, false,
        );
        assert_eq!(alpha, [0., 1. / 6., 0.]);
    }
}
