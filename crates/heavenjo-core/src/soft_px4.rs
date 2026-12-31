//! 1:1 PX4-style cascaded multicopter controller & pseudo-inverse control allocator in pure Rust.

use std::f64::consts::PI;

use crate::airframes::{AirframeSpec, PX4Gains, MAX_ROTORS};
use crate::frames::{
    euler_to_quat, mat3_t_mul_v3, normalize_quat, quat_conjugate, quat_multiply, quat_to_rotmat,
    rotmat_to_quat, v3_cross, v3_dot, v3_norm, wrap_pi, Quat, Vec3, GRAVITY,
};
use crate::quad_6dof::QuadState;
use crate::thrust_mapper::ThrustMapper;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlMode {
    Position,
    Velocity,
    Attitude,
    Ctbr,
    CtbrNorm,
    Motor,
}

#[derive(Debug, Clone, Copy)]
pub struct PX4ControlAllocator {
    pub num_rotors: usize,
    mix: [[f64; 4]; MAX_ROTORS], // mix[rotor_i][axis: roll, pitch, yaw, thrust]
}

impl PX4ControlAllocator {
    pub fn new(spec: &AirframeSpec) -> Self {
        // Exact 4xN geometric effectiveness matrix B: [roll, pitch, yaw, thrust] x N rotors
        // Moore-Penrose pseudo-inverse: B^+ = B^T (B B^T)^-1 (exact inverse for N=4, min-norm for N=6,8)
        let n = spec.num_rotors();
        let mut b = [[0.0_f64; MAX_ROTORS]; 4];
        for i in 0..n {
            let [px, py, _] = spec.rotors[i].pos_frd;
            b[0][i] = -py;
            b[1][i] = px;
            b[2][i] = spec.rotors[i].ca_km;
            b[3][i] = 1.0;
        }
        // Compute 4x4 Gram matrix G = B * B^T
        let mut g = [[0.0_f64; 4]; 4];
        for r in 0..4 {
            for c in 0..4 {
                let mut sum = 0.0;
                for i in 0..n {
                    sum += b[r][i] * b[c][i];
                }
                g[r][c] = sum;
            }
        }
        let g_inv = invert_4x4(g);

        // Compute mix = B^T * G^-1 (N x 4)
        let mut mix = [[0.0_f64; 4]; MAX_ROTORS];
        for i in 0..n {
            for c in 0..4 {
                let mut sum = 0.0;
                for k in 0..4 {
                    sum += b[k][i] * g_inv[k][c];
                }
                mix[i][c] = sum;
            }
        }

        // PX4 normalizeControlAllocationMatrix:
        // roll, pitch, yaw columns -> max|delta| = 0.5; thrust column -> mean = 1.0
        for col in 0..3 {
            let max_abs = (0..n).map(|r| mix[r][col].abs()).fold(0.0_f64, f64::max);
            if max_abs > 1e-9 {
                let s = 0.5 / max_abs;
                for r in 0..n {
                    mix[r][col] *= s;
                }
            }
        }
        let mean_t = (0..n).map(|r| mix[r][3]).sum::<f64>() / (n.max(1) as f64);
        if mean_t.abs() > 1e-9 {
            for r in 0..n {
                mix[r][3] /= mean_t;
            }
        }
        Self { num_rotors: n, mix }
    }

    #[inline]
    pub fn allocate(&self, torque_norm: Vec3, thrust_norm: f64) -> [f64; MAX_ROTORS] {
        let n = self.num_rotors;
        let thr = thrust_norm.clamp(0.0, 1.0);
        let mut u_base = [0.0_f64; MAX_ROTORS];
        let mut t_yaw = [0.0_f64; MAX_ROTORS];
        for i in 0..n {
            u_base[i] = self.mix[i][3] * thr + self.mix[i][0] * torque_norm[0] + self.mix[i][1] * torque_norm[1];
            t_yaw[i] = self.mix[i][2] * torque_norm[2];
        }

        // Priority desaturation preserving roll/pitch authority across active rotors 0..n
        let u_max = u_base[..n].iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let u_min = u_base[..n].iter().copied().fold(f64::INFINITY, f64::min);
        if u_max > 1.0 {
            for v in &mut u_base[..n] {
                *v -= u_max - 1.0;
            }
        } else if u_min < 0.0 {
            for v in &mut u_base[..n] {
                *v -= u_min;
            }
        }
        for v in &mut u_base[..n] {
            *v = v.clamp(0.0, 1.0);
        }

        let mut alpha = 1.0_f64;
        for i in 0..n {
            let full = u_base[i] + t_yaw[i];
            if full > 1.0 && t_yaw[i] > 1e-9 {
                alpha = alpha.min((1.0 - u_base[i]) / t_yaw[i]);
            } else if full < 0.0 && t_yaw[i] < -1e-9 {
                alpha = alpha.min(-u_base[i] / t_yaw[i]);
            }
        }
        alpha = alpha.clamp(0.0, 1.0);

        let mut out = [0.0_f64; MAX_ROTORS];
        for i in 0..n {
            out[i] = (u_base[i] + alpha * t_yaw[i]).clamp(0.0, 1.0);
        }
        out
    }
}

fn invert_4x4(mut a: [[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut inv = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for col in 0..4 {
        let mut pivot = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..4 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                pivot = r;
            }
        }
        a.swap(col, pivot);
        inv.swap(col, pivot);
        let diag = a[col][col];
        if diag.abs() < 1e-12 {
            continue;
        }
        let inv_d = 1.0 / diag;
        for c in 0..4 {
            a[col][c] *= inv_d;
            inv[col][c] *= inv_d;
        }
        for r in 0..4 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for c in 0..4 {
                a[r][c] -= f * a[col][c];
                inv[r][c] -= f * inv[col][c];
            }
        }
    }
    inv
}

#[derive(Debug, Clone)]
pub struct SoftPX4Controller {
    pub gains: PX4Gains,
    pub max_specific_thrust: f64,
    pub allocator: PX4ControlAllocator,
    pub thrust_mapper: ThrustMapper,
    vel_int: Vec3,
    vel_prev: Option<Vec3>,
    vel_d_filt: Vec3,
    rate_int: Vec3,
    rate_prev: Option<Vec3>,
    rate_d_filt: Vec3,
    yaw_sp: f64,
}

impl SoftPX4Controller {
    pub fn new(spec: &AirframeSpec) -> Self {
        Self {
            gains: spec.gains,
            max_specific_thrust: spec.max_specific_thrust(),
            allocator: PX4ControlAllocator::new(spec),
            thrust_mapper: ThrustMapper::new(spec.make_thrust_mapper_config()),
            vel_int: [0.0; 3],
            vel_prev: None,
            vel_d_filt: [0.0; 3],
            rate_int: [0.0; 3],
            rate_prev: None,
            rate_d_filt: [0.0; 3],
            yaw_sp: 0.0,
        }
    }

    pub fn reset(&mut self, yaw_init: f64) {
        self.vel_int = [0.0; 3];
        self.vel_prev = None;
        self.vel_d_filt = [0.0; 3];
        self.rate_int = [0.0; 3];
        self.rate_prev = None;
        self.rate_d_filt = [0.0; 3];
        self.yaw_sp = yaw_init;
    }

    pub fn position_control(&self, pos_ned: Vec3, pos_sp: Vec3) -> Vec3 {
        let g = &self.gains;
        let mut vx = g.mpc_xy_p * (pos_sp[0] - pos_ned[0]);
        let mut vy = g.mpc_xy_p * (pos_sp[1] - pos_ned[1]);
        let vxy = vx.hypot(vy);
        if vxy > g.mpc_xy_vel_max {
            let s = g.mpc_xy_vel_max / vxy;
            vx *= s;
            vy *= s;
        }
        let vz = (g.mpc_z_p * (pos_sp[2] - pos_ned[2])).clamp(-g.mpc_z_vel_max_up, g.mpc_z_vel_max_dn);
        [vx, vy, vz]
    }

    pub fn velocity_control(&mut self, vel_ned: Vec3, vel_sp: Vec3, yaw_sp: f64, dt: f64, voltage: f64) -> (Quat, f64) {
        let g = &self.gains;
        let err = [vel_sp[0] - vel_ned[0], vel_sp[1] - vel_ned[1], vel_sp[2] - vel_ned[2]];

        let vel_dot = if let Some(vp) = self.vel_prev {
            if dt > 1e-6 {
                let alpha = dt / (dt + 1.0 / (2.0 * PI * 15.0));
                for i in 0..3 {
                    let raw_d = (vel_ned[i] - vp[i]) / dt;
                    self.vel_d_filt[i] += alpha * (raw_d - self.vel_d_filt[i]);
                }
                self.vel_d_filt
            } else {
                [0.0; 3]
            }
        } else {
            [0.0; 3]
        };
        self.vel_prev = Some(vel_ned);

        let kp = [g.mpc_xy_vel_p_acc, g.mpc_xy_vel_p_acc, g.mpc_z_vel_p_acc];
        let ki = [g.mpc_xy_vel_i_acc, g.mpc_xy_vel_i_acc, g.mpc_z_vel_i_acc];
        let kd = [g.mpc_xy_vel_d_acc, g.mpc_xy_vel_d_acc, g.mpc_z_vel_d_acc];

        let acc_sp = [
            kp[0] * err[0] + self.vel_int[0] - kd[0] * vel_dot[0],
            kp[1] * err[1] + self.vel_int[1] - kd[1] * vel_dot[1],
            kp[2] * err[2] + self.vel_int[2] - kd[2] * vel_dot[2],
        ];
        let mut f_sp = [acc_sp[0], acc_sp[1], acc_sp[2] - GRAVITY];

        let c_min_z = self
            .thrust_mapper
            .px4_thrust_to_specific_thrust(g.mpc_thr_min, voltage)
            .max(0.5);
        let c_max = self.max_specific_thrust * 0.98;
        let f_z = f_sp[2].clamp(-c_max, -c_min_z);
        let sat_z = (f_sp[2] - f_z).abs() > 1e-9;

        let tilt_max = g.mpc_tiltmax_air_deg.to_radians();
        let f_xy_max = (f_z.abs() * tilt_max.tan()).min((c_max * c_max - f_z * f_z).max(0.0).sqrt());
        let f_xy = f_sp[0].hypot(f_sp[1]);
        let sat_xy = f_xy > f_xy_max && f_xy > 1e-6;
        if sat_xy {
            let s = f_xy_max / f_xy;
            f_sp[0] *= s;
            f_sp[1] *= s;
        }
        f_sp[2] = f_z;

        if !sat_xy {
            self.vel_int[0] = (self.vel_int[0] + ki[0] * err[0] * dt).clamp(-4.0, 4.0);
            self.vel_int[1] = (self.vel_int[1] + ki[1] * err[1] * dt).clamp(-4.0, 4.0);
        }
        if !sat_z {
            self.vel_int[2] = (self.vel_int[2] + ki[2] * err[2] * dt).clamp(-4.0, 4.0);
        }

        let c_des = v3_norm(f_sp);
        let inv_c = 1.0 / c_des.max(1e-6);
        let body_z = [-f_sp[0] * inv_c, -f_sp[1] * inv_c, -f_sp[2] * inv_c];
        let q_sp = bodyz_to_attitude(body_z, yaw_sp);
        let thr_norm = self
            .thrust_mapper
            .specific_thrust_to_px4_thrust(c_des, voltage)
            .clamp(g.mpc_thr_min, g.mpc_thr_max);
        (q_sp, thr_norm)
    }

    pub fn attitude_control(&self, quat: Quat, quat_sp: Quat, yaw_rate_ff: f64) -> Vec3 {
        let g = &self.gains;
        let q = normalize_quat(quat);
        let qd = normalize_quat(quat_sp);
        let r = quat_to_rotmat(q);
        let rd = quat_to_rotmat(qd);
        let ez = [r[0][2], r[1][2], r[2][2]];
        let ezd = [rd[0][2], rd[1][2], rd[2][2]];

        let dot_z = v3_dot(ez, ezd).clamp(-1.0, 1.0);
        let cross_z = v3_cross(ez, ezd);
        let qd_red = if dot_z < -0.99999 {
            [0.0, r[0][0], r[1][0], r[2][0]]
        } else {
            normalize_quat([1.0 + dot_z, cross_z[0], cross_z[1], cross_z[2]])
        };
        let q_red = normalize_quat(quat_multiply(qd_red, q));
        let mut q_mix = quat_multiply(quat_conjugate(q_red), qd);
        if q_mix[0] < 0.0 {
            q_mix = [-q_mix[0], -q_mix[1], -q_mix[2], -q_mix[3]];
        }
        let half_yaw = q_mix[3].clamp(-1.0, 1.0).atan2(q_mix[0].clamp(-1.0, 1.0));
        let yw = g.mc_yaw_weight.clamp(0.0, 1.0);
        let q_yaw = [(yw * half_yaw).cos(), 0.0, 0.0, (yw * half_yaw).sin()];
        let qd_eff = normalize_quat(quat_multiply(q_red, q_yaw));

        let mut qe = quat_multiply(quat_conjugate(q), qd_eff);
        if qe[0] < 0.0 {
            qe = [-qe[0], -qe[1], -qe[2], -qe[3]];
        }

        let mut rate_sp = [
            2.0 * g.mc_roll_p * qe[1],
            2.0 * g.mc_pitch_p * qe[2],
            2.0 * g.mc_yaw_p * qe[3],
        ];
        if yaw_rate_ff.abs() > 1e-9 {
            let ff_b = mat3_t_mul_v3(&r, [0.0, 0.0, yaw_rate_ff]);
            rate_sp[0] += ff_b[0];
            rate_sp[1] += ff_b[1];
            rate_sp[2] += ff_b[2];
        }
        let lim = [
            g.mc_rollrate_max_deg.to_radians(),
            g.mc_pitchrate_max_deg.to_radians(),
            g.mc_yawrate_max_deg.to_radians(),
        ];
        [
            rate_sp[0].clamp(-lim[0], lim[0]),
            rate_sp[1].clamp(-lim[1], lim[1]),
            rate_sp[2].clamp(-lim[2], lim[2]),
        ]
    }

    pub fn rate_control(&mut self, omega_frd: Vec3, rate_sp: Vec3, dt: f64) -> Vec3 {
        let g = &self.gains;
        let err = [rate_sp[0] - omega_frd[0], rate_sp[1] - omega_frd[1], rate_sp[2] - omega_frd[2]];

        let rate_dot = if let Some(rp) = self.rate_prev {
            if dt > 1e-6 {
                let rc = 1.0 / (2.0 * PI * g.dgyro_cutoff_hz.max(1.0));
                let alpha = dt / (dt + rc);
                for i in 0..3 {
                    let raw = (omega_frd[i] - rp[i]) / dt;
                    self.rate_d_filt[i] += alpha * (raw - self.rate_d_filt[i]);
                }
                self.rate_d_filt
            } else {
                [0.0; 3]
            }
        } else {
            [0.0; 3]
        };
        self.rate_prev = Some(omega_frd);

        let kp = [g.mc_rollrate_p, g.mc_pitchrate_p, g.mc_yawrate_p];
        let ki = [g.mc_rollrate_i, g.mc_pitchrate_i, g.mc_yawrate_i];
        let kd = [g.mc_rollrate_d, g.mc_pitchrate_d, g.mc_yawrate_d];
        let ilim = [g.mc_rr_int_lim, g.mc_pr_int_lim, g.mc_yr_int_lim];

        let mut torque = [0.0; 3];
        for i in 0..3 {
            let t = kp[i] * err[i] + self.rate_int[i] - kd[i] * rate_dot[i];
            if !((t >= 1.0 && err[i] > 0.0) || (t <= -1.0 && err[i] < 0.0)) {
                self.rate_int[i] = (self.rate_int[i] + ki[i] * err[i] * dt).clamp(-ilim[i], ilim[i]);
            }
            torque[i] = t.clamp(-1.0, 1.0);
        }
        torque
    }

    /// Allocate normalized torque + normalized collective thrust `T_norm` in `[0, 1]`
    /// and apply PX4's `FunctionMotors` (`THR_MDL_FAC`) thrust-to-motor inverse ONCE per rotor.
    #[inline]
    pub fn allocate_to_motor_commands(&self, torque_norm: Vec3, thrust_norm: f64) -> [f64; MAX_ROTORS] {
        let rotor_thrusts = self.allocator.allocate(torque_norm, thrust_norm);
        let mut out = [0.0; MAX_ROTORS];
        for i in 0..self.allocator.num_rotors {
            out[i] = self.thrust_mapper.px4_thrust_to_motor_cmd(rotor_thrusts[i]);
        }
        out
    }

    pub fn compute_motor_commands(&mut self, state: &QuadState, action: &[f64], mode: ControlMode, dt: f64) -> [f64; MAX_ROTORS] {
        let a0 = action.first().copied().unwrap_or(0.0);
        let a1 = action.get(1).copied().unwrap_or(0.0);
        let a2 = action.get(2).copied().unwrap_or(0.0);
        let a3 = action.get(3).copied().unwrap_or(0.0);
        let a4 = action.get(4).copied().unwrap_or(f64::NAN);
        match mode {
            ControlMode::Motor => {
                let mut out = [0.0; MAX_ROTORS];
                for i in 0..self.allocator.num_rotors {
                    out[i] = action.get(i).copied().unwrap_or(0.0).clamp(0.0, 1.0);
                }
                out
            }
            ControlMode::Position => {
                self.yaw_sp = a3;
                let v_sp = self.position_control(state.pos_ned, [a0, a1, a2]);
                let (q_sp, thr_norm) = self.velocity_control(state.vel_ned, v_sp, self.yaw_sp, dt, state.battery_voltage);
                let r_sp = self.attitude_control(state.quat_frd_to_ned, q_sp, 0.0);
                let tq = self.rate_control(state.omega_frd, r_sp, dt);
                self.allocate_to_motor_commands(tq, thr_norm)
            }
            ControlMode::Velocity => {
                let yaw_rate = a3;
                self.yaw_sp = wrap_pi(self.yaw_sp + yaw_rate * dt);
                let (q_sp, thr_norm) = self.velocity_control(
                    state.vel_ned,
                    [a0, a1, a2],
                    self.yaw_sp,
                    dt,
                    state.battery_voltage,
                );
                let r_sp = self.attitude_control(state.quat_frd_to_ned, q_sp, yaw_rate);
                let tq = self.rate_control(state.omega_frd, r_sp, dt);
                self.allocate_to_motor_commands(tq, thr_norm)
            }
            ControlMode::Attitude => {
                // `action[0]` is PX4 normalized collective thrust T_norm in [0, 1]
                let thr_norm = a0.clamp(0.0, 1.0);
                // If action[4] is finite & unit-norm with action[1..5], treat as quat; else Euler [r, p, y]
                let q_sp = if a4.is_finite()
                    && (a1 * a1 + a2 * a2 + a3 * a3 + a4 * a4 - 1.0).abs() < 0.05
                {
                    normalize_quat([a1, a2, a3, a4])
                } else {
                    euler_to_quat(a1, a2, a3)
                };
                let r_sp = self.attitude_control(state.quat_frd_to_ned, q_sp, 0.0);
                let tq = self.rate_control(state.omega_frd, r_sp, dt);
                self.allocate_to_motor_commands(tq, thr_norm)
            }
            ControlMode::Ctbr => {
                // Physical CTBR: [c_mps2, wx, wy, wz] -> normalized [-T_norm, wx, wy, wz]
                let m = self
                    .thrust_mapper
                    .map_ctbr_to_px4(a0, a1, a2, a3, state.battery_voltage);
                let tq = self.rate_control(state.omega_frd, [m[1], m[2], m[3]], dt);
                self.allocate_to_motor_commands(tq, -m[0])
            }
            ControlMode::CtbrNorm => {
                // PX4 normalized CTBR: [T_norm in 0..1, wx, wy, wz] (identical to SET_ATTITUDE_TARGET)
                let thr_norm = a0.clamp(0.0, 1.0);
                let lim = [
                    self.gains.mc_rollrate_max_deg.to_radians(),
                    self.gains.mc_pitchrate_max_deg.to_radians(),
                    self.gains.mc_yawrate_max_deg.to_radians(),
                ];
                let r_sp = [
                    a1.clamp(-lim[0], lim[0]),
                    a2.clamp(-lim[1], lim[1]),
                    a3.clamp(-lim[2], lim[2]),
                ];
                let tq = self.rate_control(state.omega_frd, r_sp, dt);
                self.allocate_to_motor_commands(tq, thr_norm)
            }
        }
    }
}

fn bodyz_to_attitude(body_z: Vec3, yaw_sp: f64) -> Quat {
    let zn = v3_norm(body_z).max(1e-9);
    let bz = [body_z[0] / zn, body_z[1] / zn, body_z[2] / zn];
    let yc = [-yaw_sp.sin(), yaw_sp.cos(), 0.0];
    let mut bx = v3_cross(yc, bz);
    let bn = v3_norm(bx);
    if bn < 1e-6 {
        let h = [yaw_sp.cos(), yaw_sp.sin(), 0.0];
        let d = v3_dot(h, bz);
        bx = [h[0] - d * bz[0], h[1] - d * bz[1], h[2] - d * bz[2]];
        let bn2 = v3_norm(bx).max(1e-9);
        bx = [bx[0] / bn2, bx[1] / bn2, bx[2] / bn2];
    } else {
        bx = [bx[0] / bn, bx[1] / bn, bx[2] / bn];
    }
    let by = v3_cross(bz, bx);
    rotmat_to_quat(&[
        [bx[0], by[0], bz[0]],
        [bx[1], by[1], bz[1]],
        [bx[2], by[2], bz[2]],
    ])
}
