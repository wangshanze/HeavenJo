//! High-speed 6-DoF PX4 quadrotor rigid-body & motor dynamics (RK4, ~500,000+ substeps/sec single-core!).

use crate::airframes::AirframeSpec;
use crate::frames::{
    mat3_mul_v3, mat3_t_mul_v3, normalize_quat, quat_to_euler, quat_to_rotmat,
    v3_cross, v3_dot, v3_norm, Quat, Vec3, GRAVITY,
};

#[derive(Debug, Clone, Copy)]
pub struct QuadState {
    pub pos_ned: Vec3,
    pub vel_ned: Vec3,
    pub quat_frd_to_ned: Quat,
    pub omega_frd: Vec3,
    pub motor_omega: [f64; 4],
    pub acc_ned: Vec3,
    pub imu_accel_frd: Vec3,
    pub battery_soc: f64,
    pub battery_voltage: f64,
    pub sim_time: f64,
    pub armed: bool,
    pub on_ground: bool,
    pub crashed: bool,
}

impl Default for QuadState {
    fn default() -> Self {
        Self {
            pos_ned: [0.0, 0.0, -1.5],
            vel_ned: [0.0; 3],
            quat_frd_to_ned: [1.0, 0.0, 0.0, 0.0],
            omega_frd: [0.0; 3],
            motor_omega: [0.0; 4],
            acc_ned: [0.0; 3],
            imu_accel_frd: [0.0, 0.0, -GRAVITY],
            battery_soc: 1.0,
            battery_voltage: 14.8,
            sim_time: 0.0,
            armed: true,
            on_ground: false,
            crashed: false,
        }
    }
}

impl QuadState {
    #[inline]
    pub fn euler_rpy(&self) -> Vec3 {
        quat_to_euler(self.quat_frd_to_ned)
    }
}

#[derive(Debug, Clone)]
pub struct Quad6DoF {
    pub spec: AirframeSpec,
    pub state: QuadState,
    mass_inv: f64,
    inertia_inv: Vec3,
}

impl Quad6DoF {
    pub fn new(spec: AirframeSpec) -> Self {
        let mass_inv = 1.0 / spec.mass;
        let inertia_inv = [
            1.0 / spec.inertia_diag[0],
            1.0 / spec.inertia_diag[1],
            1.0 / spec.inertia_diag[2],
        ];
        let mut q = Self {
            spec,
            state: QuadState::default(),
            mass_inv,
            inertia_inv,
        };
        q.reset([0.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
        q
    }

    pub fn reset(
        &mut self,
        mut pos_ned: Vec3,
        vel_ned: Vec3,
        quat: Quat,
        hover_init: bool,
        armed: bool,
    ) {
        let ground_pd = -self.spec.landing_gear_height;
        let on_ground = pos_ned[2] >= ground_pd - 1e-4;
        if on_ground {
            pos_ned[2] = ground_pd;
        }
        let motor_omega = if hover_init && armed && !on_ground {
            [self.spec.hover_rot_velocity(); 4]
        } else if armed {
            [self.spec.idle_rot_velocity; 4]
        } else {
            [0.0; 4]
        };
        let bat_v = self.compute_battery_voltage(1.0, 0.0);
        self.state = QuadState {
            pos_ned,
            vel_ned,
            quat_frd_to_ned: normalize_quat(quat),
            omega_frd: [0.0; 3],
            motor_omega,
            acc_ned: [0.0; 3],
            imu_accel_frd: [0.0, 0.0, -GRAVITY],
            battery_soc: 1.0,
            battery_voltage: bat_v,
            sim_time: 0.0,
            armed,
            on_ground,
            crashed: false,
        };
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
    pub fn motor_cmd_to_target_omega(&self, motor_cmd: [f64; 4], armed: bool) -> [f64; 4] {
        if !armed {
            return [0.0; 4];
        }
        let v_s = self.voltage_scale();
        let wmin = self.spec.idle_rot_velocity;
        let span = self.spec.max_rot_velocity - wmin;
        [
            (wmin + motor_cmd[0].clamp(0.0, 1.0) * span) * v_s,
            (wmin + motor_cmd[1].clamp(0.0, 1.0) * span) * v_s,
            (wmin + motor_cmd[2].clamp(0.0, 1.0) * span) * v_s,
            (wmin + motor_cmd[3].clamp(0.0, 1.0) * span) * v_s,
        ]
    }

    #[inline]
    pub fn compute_forces_and_torques_frd(
        &self,
        vel_ned: Vec3,
        quat: Quat,
        omega: Vec3,
        m_omega: [f64; 4],
    ) -> (Vec3, Vec3) {
        let r = quat_to_rotmat(quat);
        let vb = mat3_t_mul_v3(&r, vel_ned);
        let kf = self.spec.motor_constant;
        let km = self.spec.moment_constant;
        let kd = self.spec.rotor_drag_coeff;
        let kr = self.spec.rolling_moment_coeff;

        let mut fx = 0.0_f64;
        let mut fy = 0.0_f64;
        let mut fz = 0.0_f64;
        let mut tx = 0.0_f64;
        let mut ty = 0.0_f64;
        let mut tz = 0.0_f64;

        for i in 0..4 {
            let wi = m_omega[i];
            let w_abs = wi.abs();
            let ti = kf * wi * wi;
            let [rx, ry, rz] = self.spec.rotors[i].pos_frd;
            let sp = self.spec.rotors[i].spin_dir;

            fz -= ti;
            tx -= ry * ti;
            ty += rx * ti;
            tz += sp * km * ti;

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
                    let cr = -sp * w_abs * kr;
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
        //   wn = 55 rad/s (fn ~ 8.75 Hz, RK4-stable at 250 Hz), zeta = 1.0 (no bounce)
        //   static equilibrium deflection delta_eq = g / wn^2 (~3.24 mm)
        //   engagement plane z_contact = ground_pd - delta_eq -> static rest is EXACTLY ground_pd!
        // Peak touchdown deceleration at 0.7 m/s is ~7.8g (well inside PX4 16g IMU range, zero clipping).
        const WN: f64 = 55.0;
        const ZETA: f64 = 1.0;
        let k_acc = WN * WN;
        let c_acc = 2.0 * ZETA * WN;
        let delta_eq = GRAVITY / k_acc;
        let ground_pd = -self.spec.landing_gear_height;
        let z_contact = ground_pd - delta_eq;

        let delta = pos_z - z_contact;
        if delta <= 0.0 {
            return ([0.0; 3], [0.0; 3], false);
        }

        // Unilateral normal specific force (upward -> -Z in NED)
        let a_n_up = (k_acc * delta + c_acc * vel[2]).max(0.0);
        if a_n_up <= 0.0 {
            return ([0.0; 3], [0.0; 3], false);
        }

        // Weight-proportional horizontal friction & rotational skid damping
        let contact_scale = (a_n_up / GRAVITY).clamp(0.15, 2.5);
        let c_xy = 14.0 * contact_scale;
        let acc_ground_ned = [-c_xy * vel[0], -c_xy * vel[1], -a_n_up];

        let c_w = 18.0 * contact_scale;
        let mut alpha_ground = [-c_w * omega[0], -c_w * omega[1], -c_w * omega[2]];
        if !crashed && !armed {
            let [r_g, p_g, _] = quat_to_euler(quat);
            let k_skid = 80.0 * contact_scale;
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
        mw: [f64; 4],
        mw_cmd: [f64; 4],
        armed: bool,
        crashed: bool,
    ) -> (Vec3, Vec3, Quat, Vec3, [f64; 4]) {
        let qn = normalize_quat(quat);
        let r = quat_to_rotmat(qn);
        let (f_frd, t_frd) = self.compute_forces_and_torques_frd(vel, qn, omega, mw);
        let f_ned = mat3_mul_v3(&r, f_frd);
        let (acc_g, alpha_g, _) = self.ground_contact_forces(pos[2], vel, qn, omega, armed, crashed);
        let acc = [
            f_ned[0] * self.mass_inv + acc_g[0],
            f_ned[1] * self.mass_inv + acc_g[1],
            f_ned[2] * self.mass_inv + GRAVITY + acc_g[2],
        ];

        let [ix, iy, iz] = self.spec.inertia_diag;
        let [ox, oy, oz] = omega;
        let alpha = [
            (t_frd[0] - (oy * iz * oz - oz * iy * oy)) * self.inertia_inv[0] + alpha_g[0],
            (t_frd[1] - (oz * ix * ox - ox * iz * oz)) * self.inertia_inv[1] + alpha_g[1],
            (t_frd[2] - (ox * iy * oy - oy * ix * ox)) * self.inertia_inv[2] + alpha_g[2],
        ];

        let [qw, qx, qy, qz] = qn;
        let q_dot = [
            0.5 * (-qx * ox - qy * oy - qz * oz),
            0.5 * (qw * ox + qy * oz - qz * oy),
            0.5 * (qw * oy - qx * oz + qz * ox),
            0.5 * (qw * oz + qx * oy - qy * ox),
        ];

        let mut m_dot = [0.0; 4];
        for i in 0..4 {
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
    pub fn step(&mut self, motor_cmd: [f64; 4], dt: f64) -> QuadState {
        let s = self.state;
        let m_cmd = self.motor_cmd_to_target_omega(motor_cmd, s.armed);

        let (k1p, k1v, k1q, k1w, k1m) = self.derivatives(s.pos_ned, s.vel_ned, s.quat_frd_to_ned, s.omega_frd, s.motor_omega, m_cmd, s.armed, s.crashed);

        let p2 = [s.pos_ned[0] + 0.5 * dt * k1p[0], s.pos_ned[1] + 0.5 * dt * k1p[1], s.pos_ned[2] + 0.5 * dt * k1p[2]];
        let v2 = [s.vel_ned[0] + 0.5 * dt * k1v[0], s.vel_ned[1] + 0.5 * dt * k1v[1], s.vel_ned[2] + 0.5 * dt * k1v[2]];
        let q2 = [s.quat_frd_to_ned[0] + 0.5 * dt * k1q[0], s.quat_frd_to_ned[1] + 0.5 * dt * k1q[1], s.quat_frd_to_ned[2] + 0.5 * dt * k1q[2], s.quat_frd_to_ned[3] + 0.5 * dt * k1q[3]];
        let w2 = [s.omega_frd[0] + 0.5 * dt * k1w[0], s.omega_frd[1] + 0.5 * dt * k1w[1], s.omega_frd[2] + 0.5 * dt * k1w[2]];
        let m2 = [(s.motor_omega[0] + 0.5 * dt * k1m[0]).max(0.0), (s.motor_omega[1] + 0.5 * dt * k1m[1]).max(0.0), (s.motor_omega[2] + 0.5 * dt * k1m[2]).max(0.0), (s.motor_omega[3] + 0.5 * dt * k1m[3]).max(0.0)];
        let (k2p, k2v, k2q, k2w, k2m) = self.derivatives(p2, v2, q2, w2, m2, m_cmd, s.armed, s.crashed);

        let p3 = [s.pos_ned[0] + 0.5 * dt * k2p[0], s.pos_ned[1] + 0.5 * dt * k2p[1], s.pos_ned[2] + 0.5 * dt * k2p[2]];
        let v3 = [s.vel_ned[0] + 0.5 * dt * k2v[0], s.vel_ned[1] + 0.5 * dt * k2v[1], s.vel_ned[2] + 0.5 * dt * k2v[2]];
        let q3 = [s.quat_frd_to_ned[0] + 0.5 * dt * k2q[0], s.quat_frd_to_ned[1] + 0.5 * dt * k2q[1], s.quat_frd_to_ned[2] + 0.5 * dt * k2q[2], s.quat_frd_to_ned[3] + 0.5 * dt * k2q[3]];
        let w3 = [s.omega_frd[0] + 0.5 * dt * k2w[0], s.omega_frd[1] + 0.5 * dt * k2w[1], s.omega_frd[2] + 0.5 * dt * k2w[2]];
        let m3 = [(s.motor_omega[0] + 0.5 * dt * k2m[0]).max(0.0), (s.motor_omega[1] + 0.5 * dt * k2m[1]).max(0.0), (s.motor_omega[2] + 0.5 * dt * k2m[2]).max(0.0), (s.motor_omega[3] + 0.5 * dt * k2m[3]).max(0.0)];
        let (k3p, k3v, k3q, k3w, k3m) = self.derivatives(p3, v3, q3, w3, m3, m_cmd, s.armed, s.crashed);

        let p4 = [s.pos_ned[0] + dt * k3p[0], s.pos_ned[1] + dt * k3p[1], s.pos_ned[2] + dt * k3p[2]];
        let v4 = [s.vel_ned[0] + dt * k3v[0], s.vel_ned[1] + dt * k3v[1], s.vel_ned[2] + dt * k3v[2]];
        let q4 = [s.quat_frd_to_ned[0] + dt * k3q[0], s.quat_frd_to_ned[1] + dt * k3q[1], s.quat_frd_to_ned[2] + dt * k3q[2], s.quat_frd_to_ned[3] + dt * k3q[3]];
        let w4 = [s.omega_frd[0] + dt * k3w[0], s.omega_frd[1] + dt * k3w[1], s.omega_frd[2] + dt * k3w[2]];
        let m4 = [(s.motor_omega[0] + dt * k3m[0]).max(0.0), (s.motor_omega[1] + dt * k3m[1]).max(0.0), (s.motor_omega[2] + dt * k3m[2]).max(0.0), (s.motor_omega[3] + dt * k3m[3]).max(0.0)];
        let (k4p, k4v, k4q, k4w, k4m) = self.derivatives(p4, v4, q4, w4, m4, m_cmd, s.armed, s.crashed);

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
        let mw_new = [
            (s.motor_omega[0] + c6 * (k1m[0] + 2.0 * k2m[0] + 2.0 * k3m[0] + k4m[0])).clamp(0.0, max_w),
            (s.motor_omega[1] + c6 * (k1m[1] + 2.0 * k2m[1] + 2.0 * k3m[1] + k4m[1])).clamp(0.0, max_w),
            (s.motor_omega[2] + c6 * (k1m[2] + 2.0 * k2m[2] + 2.0 * k3m[2] + k4m[2])).clamp(0.0, max_w),
            (s.motor_omega[3] + c6 * (k1m[3] + 2.0 * k2m[3] + 2.0 * k3m[3] + k4m[3])).clamp(0.0, max_w),
        ];

        // Safety floor clamp only for extreme high-speed crashes (>8cm below landing gear)
        let ground_pd = -self.spec.landing_gear_height;
        let deep_floor_pd = ground_pd + 0.08;
        if p_new[2] > deep_floor_pd {
            p_new[2] = deep_floor_pd;
            if v_new[2] > 0.0 {
                v_new[2] = if s.crashed && v_new[2] > 1.2 { -0.18 * v_new[2] } else { 0.0 };
            }
        }

        let (_, _, on_ground) = self.ground_contact_forces(p_new[2], v_new, q_new, w_new, s.armed, s.crashed);

        // Exact discrete-impulse-consistent acceleration & IMU specific force:
        //   sum(acc_ned * dt) == v_final - v_initial across every touchdown / takeoff / maneuver,
        //   so PX4 EKF2 integrates the full ground-reaction impulse with ZERO velocity drift!
        let inv_dt = 1.0 / dt.max(1e-9);
        let acc_ned = [
            (v_new[0] - s.vel_ned[0]) * inv_dt,
            (v_new[1] - s.vel_ned[1]) * inv_dt,
            (v_new[2] - s.vel_ned[2]) * inv_dt,
        ];
        let r_b2n = quat_to_rotmat(q_new);
        let imu_accel_frd = mat3_t_mul_v3(&r_b2n, [acc_ned[0], acc_ned[1], acc_ned[2] - GRAVITY]);

        let mut soc_new = s.battery_soc;
        let v_bat = if self.spec.battery.enabled && s.armed {
            let hover_t = self.spec.mass * GRAVITY;
            let cur_t: f64 = mw_new.iter().map(|w| self.spec.motor_constant * w * w).sum();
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
            motor_omega: mw_new,
            acc_ned,
            imu_accel_frd,
            battery_soc: soc_new,
            battery_voltage: v_bat,
            sim_time: s.sim_time + dt,
            armed: s.armed,
            on_ground,
            crashed: s.crashed,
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
