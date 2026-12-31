//! PX4-style cascaded multicopter controller & pseudo-inverse control allocator in pure Rust.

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
            let r = &spec.rotors[i];
            let [px, py] = r.allocation.unwrap_or([r.pos_frd[0], r.pos_frd[1]]);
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

        // PX4 ControlAllocationPseudoInverse scales both tilt axes together.
        let tilt_scale = |j: usize| {
            let count = mix[..n].iter().filter(|r| r[j].abs() > 1e-3).count().max(1);
            (2.0 * mix[..n].iter().map(|r| r[j] * r[j]).sum::<f64>() / count as f64).sqrt()
        };
        let tilt = tilt_scale(0).max(tilt_scale(1)).max(1e-9);
        let yaw = mix[..n].iter().map(|r| r[2]).fold(1e-9, f64::max);
        for r in &mut mix[..n] {
            r[0] /= tilt;
            r[1] /= tilt;
            r[2] /= yaw;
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
            u_base[i] = self.mix[i][3] * thr
                + self.mix[i][0] * torque_norm[0]
                + self.mix[i][1] * torque_norm[1];
            t_yaw[i] = self.mix[i][2] * torque_norm[2];
        }

        // Priority desaturation preserving roll/pitch authority across active rotors 0..n
        let u_max = u_base[..n]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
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
    reference: Option<Quat>,
    correction: Vec3,
    yaw_torque: f64,
    takeoff_elapsed: Option<f64>,
    firmware_hover: f64,
    airborne_s: f64,
    landed: bool,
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
            reference: None,
            correction: [0.; 3],
            yaw_torque: 0.,
            takeoff_elapsed: None,
            firmware_hover: spec.firmware_hover.unwrap_or(spec.hover_thrust_norm()),
            landed: false,
            airborne_s: 0.,
        }
    }

    pub fn reset(&mut self, yaw_init: f64) {
        self.airborne_s = 0.;
        self.vel_int = [0.0; 3];
        self.vel_prev = None;
        self.vel_d_filt = [0.0; 3];
        self.rate_int = [0.0; 3];
        self.rate_prev = None;
        self.rate_d_filt = [0.0; 3];
        self.yaw_sp = yaw_init;
        self.reference = None;
        self.correction = [0.; 3];
        self.yaw_torque = 0.;
        self.takeoff_elapsed = None;
        self.landed = false;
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
        let vz =
            (g.mpc_z_p * (pos_sp[2] - pos_ned[2])).clamp(-g.mpc_z_vel_max_up, g.mpc_z_vel_max_dn);
        [vx, vy, vz]
    }

    pub fn velocity_control(
        &mut self,
        vel_ned: Vec3,
        vel_sp: Vec3,
        yaw_sp: f64,
        dt: f64,
        voltage: f64,
    ) -> (Quat, f64) {
        let g = &self.gains;
        let err = [
            vel_sp[0] - vel_ned[0],
            vel_sp[1] - vel_ned[1],
            vel_sp[2] - vel_ned[2],
        ];

        let vel_dot = if let Some(vp) = self.vel_prev {
            if dt > 1e-6 {
                let alpha = dt / (dt + 1.0 / (2.0 * PI * 5.0));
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
        // PX4 PositionControl.cpp (MPC_ACC_DECOUPLE=1). Keep the firmware
        // hover setting during ramp-up, then transfer to measured plant trim
        // without a jump in thrust, like updateHoverThrust.
        let nominal = self
            .thrust_mapper
            .specific_thrust_to_px4_thrust(GRAVITY, voltage);
        let elapsed = self.takeoff_elapsed.unwrap_or(100.);
        let ramp = elapsed < 4.;
        let hover = if ramp { self.firmware_hover } else { nominal };
        let min = if ramp { 0.001 } else { g.mpc_thr_min };
        let tilt = (12_f64.to_radians() + 0.2 * (elapsed - 4.).max(0.))
            .min(g.mpc_tiltmax_air_deg.to_radians());
        let xy = acc_sp[0].hypot(acc_sp[1]);
        let ratio = (xy / GRAVITY).min(tilt.tan());
        let requested = hover * (1. - acc_sp[2] / GRAVITY);
        let vertical = requested.max(min / (1. + ratio * ratio).sqrt());
        let horizontal = vertical * ratio;
        let max_z = (g.mpc_thr_max.powi(2) - horizontal.min(0.3).powi(2))
            .max(0.)
            .sqrt();
        let z = vertical.min(max_z);
        let h = horizontal.min((g.mpc_thr_max.powi(2) - z * z).max(0.).sqrt());
        let scale = h / xy.max(1e-9);
        let thrust = z.hypot(h).max(1e-9);
        let body_z = [
            -acc_sp[0] * scale / thrust,
            -acc_sp[1] * scale / thrust,
            z / thrust,
        ];
        for i in 0..2 {
            // Debounce contact during liftoff. A single unloaded spring
            // sample cannot establish free flight for the XY integral.
            if self.landed || (ramp && self.airborne_s < 0.2) {
                self.vel_int[i] = 0.;
                continue;
            }
            let deficit = acc_sp[i] * (1. - scale * GRAVITY / hover).max(0.);
            self.vel_int[i] += ki[i] * (err[i] - 2. * deficit / kp[i].max(1e-4)) * dt;
        }
        if !((vertical <= min && err[2] >= 0.) || (vertical >= g.mpc_thr_max && err[2] <= 0.)) {
            self.vel_int[2] = (self.vel_int[2] + ki[2] * err[2] * dt).clamp(-GRAVITY, GRAVITY);
        }
        if ramp && elapsed + dt >= 4. {
            self.vel_int[2] += (acc_sp[2] - GRAVITY) * (hover / nominal - 1.);
        }
        (bodyz_to_attitude(body_z, yaw_sp), thrust)
    }

    // Critically damped quaternion reference, PX4 MC_REF_W_N=50, MC_REF_FF=0.
    fn reference_rates(&mut self, q: Quat, target: Quat, yaw: f64, dt: f64) -> Vec3 {
        let r = self.reference.unwrap_or(target);
        let err = quat_multiply(quat_conjugate(r), target);
        let axis = mat3_t_mul_v3(&quat_to_rotmat(r), [0., 0., 1.]);
        let w = 50.;
        let decay = (-w * dt).exp();
        let mut phi = [0.; 3];
        for i in 0..3 {
            let e = 2. * err[0].signum() * err[i + 1];
            phi[i] = (1. - (1. + w * dt) * decay) * e
                + dt * decay * self.correction[i]
                + axis[i] * yaw * dt;
            self.correction[i] = decay * (w * w * dt * e + (1. - w * dt) * self.correction[i]);
        }
        if yaw.abs() > 1e-7 {
            let projection = v3_dot(self.correction, axis);
            for i in 0..3 {
                self.correction[i] -= projection * axis[i];
            }
        }
        let half = v3_norm(phi) * 0.5;
        let scale = if half > 1e-10 {
            half.sin() / (2. * half)
        } else {
            0.5
        };
        let next = normalize_quat(quat_multiply(
            r,
            [half.cos(), scale * phi[0], scale * phi[1], scale * phi[2]],
        ));
        self.reference = Some(next);
        self.attitude_control(q, next, yaw)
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
            2.0 * g.mc_yaw_p * qe[3] / if yw > 1e-4 { yw } else { 1. },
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
        let err = [
            rate_sp[0] - omega_frd[0],
            rate_sp[1] - omega_frd[1],
            rate_sp[2] - omega_frd[2],
        ];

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
            if !self.landed && !((t >= 1.0 && err[i] > 0.0) || (t <= -1.0 && err[i] < 0.0)) {
                self.rate_int[i] = (self.rate_int[i]
                    + (1. - (err[i] / 400_f64.to_radians()).powi(2)).max(0.) * ki[i] * err[i] * dt)
                    .clamp(-ilim[i], ilim[i]);
            }
            torque[i] = t.clamp(-1.0, 1.0);
        }
        let alpha = dt / (dt + 1. / (2. * PI * 2.));
        self.yaw_torque += alpha * (torque[2] - self.yaw_torque);
        torque[2] = self.yaw_torque;
        torque
    }

    /// Allocate normalized torque + normalized collective thrust `T_norm` in `[0, 1]`
    /// and apply PX4's `FunctionMotors` (`THR_MDL_FAC`) thrust-to-motor inverse ONCE per rotor.
    #[inline]
    pub fn allocate_to_motor_commands(
        &self,
        torque_norm: Vec3,
        thrust_norm: f64,
    ) -> [f64; MAX_ROTORS] {
        let rotor_thrusts = self.allocator.allocate(torque_norm, thrust_norm);
        let mut out = [0.0; MAX_ROTORS];
        for i in 0..self.allocator.num_rotors {
            out[i] = self.thrust_mapper.px4_thrust_to_motor_cmd(rotor_thrusts[i]);
        }
        out
    }

    pub fn compute_motor_commands(
        &mut self,
        state: &QuadState,
        action: &[f64],
        mode: ControlMode,
        dt: f64,
    ) -> [f64; MAX_ROTORS] {
        self.landed = state.on_ground;
        self.airborne_s = if self.landed {
            0.
        } else {
            self.airborne_s + dt
        };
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
                let mut v_sp = self.position_control(state.pos_ned, [a0, a1, a2]);
                if self.takeoff_elapsed.is_none() && state.on_ground && a2 < state.pos_ned[2] {
                    self.takeoff_elapsed = Some(0.);
                }
                if let Some(t) = self.takeoff_elapsed {
                    self.takeoff_elapsed = Some(t + dt);
                    if t < 1. {
                        return [0.; MAX_ROTORS];
                    }
                    if t < 4. {
                        let initial = -GRAVITY / self.gains.mpc_z_vel_p_acc.max(0.01);
                        let up = initial + (self.gains.mpc_z_vel_max_up - initial) * (t - 1.) / 3.;
                        v_sp[2] = v_sp[2].max(-up).min(self.gains.mpc_z_vel_max_dn);
                    }
                }
                let (q_sp, thr_norm) = self.velocity_control(
                    state.vel_ned,
                    v_sp,
                    self.yaw_sp,
                    dt,
                    state.battery_voltage,
                );
                let r_sp = self.reference_rates(state.quat_frd_to_ned, q_sp, 0.0, dt);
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
                let r_sp = self.reference_rates(state.quat_frd_to_ned, q_sp, yaw_rate, dt);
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
                let r_sp = self.reference_rates(state.quat_frd_to_ned, q_sp, 0.0, dt);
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
