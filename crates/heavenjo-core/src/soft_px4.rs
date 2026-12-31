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

/// Scalar thrust estimator. Equations and defaults from the pinned PX4
/// mc_hover_thrust_estimator and zero_order_hover_thrust_ekf. Uses the
/// previous collective request and plant velocity in place of uORB data.
#[derive(Debug, Clone)]
struct HoverEstimate {
    initial: f64,
    estimate: f64,
    variance: f64,
    noise: f64,
    residual: f64,
    signed_ratio: f64,
    valid_s: f64,
    in_air: bool,
    applied: f64,
    previous: Option<(f64, f64)>,
}

impl HoverEstimate {
    fn new(initial: f64) -> Self {
        let initial = initial.clamp(0.1, 0.9);
        Self {
            initial,
            estimate: initial,
            variance: 0.01,
            noise: 5.,
            residual: 0.,
            signed_ratio: 0.,
            valid_s: 0.,
            in_air: false,
            applied: initial,
            previous: None,
        }
    }

    fn fuse(&mut self, up_acc: f64, thrust: f64, velocity: Vec3, dt: f64) {
        let q = (0.0036 * dt).powi(2);
        self.variance += q;
        let scale = (velocity[0].hypot(velocity[1]) - 10.)
            .max(velocity[2].abs() - 2.)
            .max(0.)
            + 1.;
        let h = -GRAVITY * thrust / self.estimate.powi(2);
        let s = h * h * self.variance + self.noise * scale * scale;
        let innovation = |hover| up_acc + GRAVITY - GRAVITY * thrust / hover;
        let error: f64 = innovation(self.estimate);
        let ratio = error * error / (9. * s);
        if ratio < 1. {
            let k = self.variance * h / s;
            self.estimate = (self.estimate + k * error).clamp(
                (self.initial - 0.2).clamp(0., 0.8).max(1e-6),
                (self.initial + 0.2).clamp(0.2, 0.9),
            );
            self.variance = ((1. - k * h) * self.variance).clamp(1e-10, 1.);
        } else if self.signed_ratio.abs() > 0.2 {
            self.variance += 1000. * q;
        }
        let residual = innovation(self.estimate);
        let alpha = dt / (1. + dt);
        self.residual += alpha * (residual - self.residual);
        self.signed_ratio += alpha * (error.signum() * ratio.min(1.) - self.signed_ratio);
        let noise = (residual - self.residual).powi(2) + h * h * self.variance;
        self.noise = (self.noise + dt / (2. + dt) * (noise - self.noise)).clamp(1., 400.);
        if self.variance < 0.001 && (self.valid_s >= 2. || ratio < 1.) {
            self.valid_s += dt;
        } else {
            self.valid_s = 0.;
        }
    }

    fn update(&mut self, state: &QuadState, previous_v: Option<Vec3>, dt: f64) -> f64 {
        if state.on_ground {
            self.in_air = false;
            self.valid_s = 0.;
        } else if -state.pos_ned[2] > 1. {
            self.in_air = true;
        }
        if let (Some((thrust, acc_sp)), Some(v)) = (self.previous.take(), previous_v) {
            if self.in_air && dt > 0.001 && dt < 1. {
                let up = (v[2] - state.vel_ned[2]) / dt;
                let vertical = thrust * quat_to_rotmat(state.quat_frd_to_ned)[2][2];
                self.fuse(up, vertical, state.vel_ned, dt);
                if self.valid_s >= 2. {
                    let next = self.estimate.clamp(0.1, 0.9);
                    // PositionControl::updateHoverThrust preserves commanded thrust.
                    let transfer = (acc_sp - GRAVITY) * (self.applied / next - 1.);
                    self.applied = next;
                    return transfer;
                }
            }
        }
        0.
    }
}

/// Reduced-order error observer for the simulated PX4 navigation feedback.
/// Only the controller sees this correction. The plant, commands, timestamps
/// and logged ground truth are unchanged. See docs/PX4_PARITY.md.
#[derive(Debug, Default, Clone)]
struct HorizontalPrediction {
    last_velocity: Option<Vec3>,
    history: [[f64; 4]; 2],
    bucket: [f64; 4],
    elapsed: f64,
    filter: [[f64; 3]; 2],
    offset: [f64; 4],
    integral: [f64; 4],
}

// Steady-state 1D position, velocity and acceleration-error gains for the
// pinned SITL sensor noise defaults. Recomputed in tests/test_airframe_import.py.
const GPS_GAIN: [[f64; 2]; 3] = [
    [0.05273781, 0.05615562],
    [0.02021602, 0.05207052],
    [0.00354082, 0.01367918],
];

impl HorizontalPrediction {
    fn observe(&mut self, mut pos: Vec3, mut vel: Vec3, dt: f64) -> (Vec3, Vec3) {
        const PERIOD: f64 = 0.1; // HIL_GPS at 10 Hz
        const LEAD: f64 = 0.010 + 0.010 / 2.; // SENS_GPS0_DELAY + half EKF2_PREDICT_US
        if !(dt > 0. && dt <= PERIOD) {
            *self = Self::default();
            return (pos, vel);
        }
        let prev = self.last_velocity.replace(vel).unwrap_or(vel);
        let mut remaining = dt;
        while remaining > 1e-12 {
            let h = remaining.min(PERIOD - self.elapsed);
            for i in 0..2 {
                // HIL GPS samples are current but tagged as earlier by the
                // firmware. Integrate the first-order timing residual per fix.
                self.bucket[i] += h * LEAD * vel[i] / PERIOD;
                self.bucket[i + 2] += h * LEAD * (vel[i] - prev[i]) / (dt * PERIOD);
                let x = &mut self.filter[i];
                x[0] += h * (x[1] + 0.5 * h * x[2]);
                x[1] += h * x[2];
                self.offset[i] += h * self.offset[i + 2];
            }
            self.elapsed += h;
            remaining -= h;
            if self.elapsed >= PERIOD - 1e-12 {
                // Two GPS periods approximate the 200 ms EKF2 fusion horizon.
                let delayed = self.history[0];
                self.history = [self.history[1], std::mem::take(&mut self.bucket)];
                self.elapsed = 0.;
                for i in 0..2 {
                    let x = &mut self.filter[i];
                    let dp = delayed[i] - x[0];
                    let dv = delayed[i + 2] - x[1];
                    for (state, gain) in x.iter_mut().zip(GPS_GAIN) {
                        *state += gain[0] * dp + gain[1] * dv;
                    }
                }
            }
            // PX4 output predictor complementary correction, tau = 0.25 s.
            let gain = h / 0.25;
            for i in 0..4 {
                let err = self.filter[i % 2][i / 2] - self.offset[i];
                self.integral[i] += err * gain;
                self.offset[i] += gain * (err + 0.1 * self.integral[i]);
            }
        }
        for i in 0..2 {
            pos[i] += self.offset[i];
            vel[i] += self.offset[i + 2];
        }
        (pos, vel)
    }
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
    prediction: HorizontalPrediction,
    gyro_delays: Option<(f64, [Vec3; 2])>,
    rate_int: Vec3,
    rate_prev: Option<Vec3>,
    rate_d_filt: Vec3,
    yaw_sp: f64,
    reference: Option<Quat>,
    correction: Vec3,
    yaw_torque: f64,
    takeoff_elapsed: Option<f64>,
    hover: HoverEstimate,
    rotor_damping: f64,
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
            prediction: HorizontalPrediction::default(),
            gyro_delays: None,
            rate_int: [0.0; 3],
            rate_prev: None,
            rate_d_filt: [0.0; 3],
            yaw_sp: 0.0,
            reference: None,
            correction: [0.; 3],
            yaw_torque: 0.,
            takeoff_elapsed: None,
            hover: HoverEstimate::new(spec.firmware_hover.unwrap_or(spec.hover_thrust_norm())),
            landed: false,
            rotor_damping: spec.rotor_drag_coeff
                * spec.num_rotors() as f64
                * spec.hover_rot_velocity()
                / spec.mass,
        }
    }

    pub fn reset(&mut self, yaw_init: f64) {
        self.hover = HoverEstimate::new(self.hover.initial);
        self.prediction = HorizontalPrediction::default();
        self.vel_int = [0.0; 3];
        self.vel_prev = None;
        self.vel_d_filt = [0.0; 3];
        self.gyro_delays = None;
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
        // Ground starts follow the firmware estimate. Airborne resets already
        // initialize the plant at trim, so initialize control at that trim too.
        let nominal = self
            .thrust_mapper
            .specific_thrust_to_px4_thrust(GRAVITY, voltage);
        let elapsed = self.takeoff_elapsed.unwrap_or(100.);
        let ramp = elapsed < 4.;
        let hover = if self.takeoff_elapsed.is_some() {
            self.hover.applied
        } else {
            nominal
        };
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
        // SoftPX4 contact approximation. During ramp-up reset the XY
        // integral until the tilt budget covers the acceleration request
        // plus estimated rotor drag at hover RPM (see PX4_PARITY.md).
        let ramp_saturated = ramp
            && (acc_sp[0] + self.rotor_damping * vel_ned[0])
                .hypot(acc_sp[1] + self.rotor_damping * vel_ned[1])
                > GRAVITY * tilt.tan();
        for i in 0..2 {
            if self.landed || ramp_saturated {
                self.vel_int[i] = 0.;
                continue;
            }
            let deficit = acc_sp[i] * (1. - scale * GRAVITY / hover).max(0.);
            self.vel_int[i] += ki[i] * (err[i] - 2. * deficit / kp[i].max(1e-4)) * dt;
        }
        if !((vertical <= min && err[2] >= 0.) || (vertical >= g.mpc_thr_max && err[2] <= 0.)) {
            self.vel_int[2] = (self.vel_int[2] + ki[2] * err[2] * dt).clamp(-GRAVITY, GRAVITY);
        }
        self.hover.previous = Some((thrust, acc_sp[2]));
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
        // PX4 VehicleAngularVelocity filters rates before differentiating.
        // Use the two-pole Butterworth transfer function with unity DC gain.
        let fc = g.gyro_cutoff_hz * dt;
        let omega_frd = if fc > 0. && fc < 0.5 {
            let k = (PI * fc.max(0.001)).tan();
            let c = 1. + std::f64::consts::SQRT_2 * k + k * k;
            let b = k * k / c;
            let a1 = 2. * (k * k - 1.) / c;
            let a2 = (1. - std::f64::consts::SQRT_2 * k + k * k) / c;
            // Direct-form delay states are scaled by the filter coefficients.
            // Reinitialize at DC if the sample rate or cutoff changes.
            let (previous_fc, [d1, d2]) = self.gyro_delays.get_or_insert((0., [[0.; 3]; 2]));
            if fc != *previous_fc {
                *previous_fc = fc;
                *d1 = omega_frd.map(|v| v / (4. * b));
                *d2 = *d1;
            }
            std::array::from_fn(|i| {
                let d0 = omega_frd[i] - a1 * d1[i] - a2 * d2[i];
                let y = b * (d0 + 2. * d1[i] + d2[i]);
                d2[i] = d1[i];
                d1[i] = d0;
                y
            })
        } else {
            self.gyro_delays = None;
            omega_frd
        };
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
        if self.takeoff_elapsed.is_some()
            && matches!(mode, ControlMode::Position | ControlMode::Velocity)
        {
            self.vel_int[2] += self.hover.update(state, self.vel_prev, dt);
        } else {
            self.hover.previous = None;
        }
        let (position, velocity) = if matches!(mode, ControlMode::Position | ControlMode::Velocity)
        {
            self.prediction.observe(state.pos_ned, state.vel_ned, dt)
        } else {
            self.prediction = HorizontalPrediction::default();
            (state.pos_ned, state.vel_ned)
        };
        self.landed = state.on_ground;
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
                let mut v_sp = self.position_control(position, [a0, a1, a2]);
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
                        // math::constrain tests the lower bound first, even when
                        // the initial ramp exceeds the ordinary descent limit.
                        v_sp[2] = v_sp[2].max(-up);
                    }
                }
                let (q_sp, thr_norm) =
                    self.velocity_control(velocity, v_sp, self.yaw_sp, dt, state.battery_voltage);
                let r_sp = self.reference_rates(state.quat_frd_to_ned, q_sp, 0.0, dt);
                let tq = self.rate_control(state.omega_frd, r_sp, dt);
                self.allocate_to_motor_commands(tq, thr_norm)
            }
            ControlMode::Velocity => {
                let yaw_rate = a3;
                self.yaw_sp = wrap_pi(self.yaw_sp + yaw_rate * dt);
                let (q_sp, thr_norm) = self.velocity_control(
                    velocity,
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

#[cfg(test)]
mod feedback_tests {
    use super::*;

    #[test]
    fn hover_estimate_waits_for_valid_data_and_preserves_collective() {
        let mut h = HoverEstimate::new(0.5);
        let mut s = QuadState::default();
        s.pos_ned[2] = -1.5;
        s.on_ground = false;
        let mut acc_sp = 0.;
        for k in 0..1250 {
            h.previous = Some((0.6, acc_sp));
            acc_sp += h.update(&s, Some([0.; 3]), 0.004);
            if k < 499 {
                assert_eq!(h.applied, 0.5);
            }
            assert!(((GRAVITY - acc_sp) * h.applied - GRAVITY * 0.5).abs() < 1e-10);
        }
        assert!((h.applied - 0.6).abs() < 0.001);
        s.on_ground = true;
        h.update(&s, None, 0.004);
        assert!(!h.in_air);
        assert_eq!(h.valid_s, 0.);
    }

    #[test]
    fn prediction_delays_only_horizontal_feedback() {
        for dt in [0.002, 0.004, 0.005, 0.01] {
            let mut prediction = HorizontalPrediction::default();
            let v = [1., -1., 2.];
            for k in 1..=(3.0_f64 / dt).round() as usize {
                let t = k as f64 * dt;
                let p = [t, -t, -2.];
                let (pos, vel) = prediction.observe(p, v, dt);
                if t < 0.3 {
                    assert_eq!((pos, vel), (p, v));
                }
                assert_eq!((pos[2], vel[2]), (p[2], v[2]));
                assert_eq!(pos[0], -pos[1]);
                if t > 2.9 {
                    assert!((0.005..0.03).contains(&(pos[0] - p[0])));
                }
            }
        }
    }

    #[test]
    fn gyro_filter_preserves_dc_across_sample_rates() {
        let mut ctrl = SoftPX4Controller::new(&AirframeSpec::x500());
        for dt in [0.002, 0.004, 0.005, 0.01, 0.02, 0.004] {
            let v = [0.2, -0.3, 0.4];
            let torque = ctrl.rate_control(v, v, dt);
            assert!(torque.iter().all(|x| x.abs() < 1e-12));
        }
    }
}
