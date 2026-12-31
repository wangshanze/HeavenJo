//! Multi-threaded CPU Rayon vectorized quadrotor simulation (`BatchQuadSim`) for large-scale RL & World Models.
//!
//! Features:
//! - Independent per-environment `Quad6DoF`, `SoftPX4Controller`, deterministic `SimRng`, `SensorConfig`,
//!   `DomainRandConfig` sampled parameters, wind disturbance, and fixed-size zero-allocation action/observation
//!   delay ring buffers.
//! - Strictly separated **ground-truth physics state** and **noisy/saturated/delayed sensor observations**.
//! - Flat contiguous slice read/write API (`step_batch_flat` / `write_states_flat`) enabling zero-copy
//!   NumPy array exchange and GIL-free Rayon multi-core execution across CPU cores.

use rayon::prelude::*;

use crate::airframes::{AirframeSpec, MAX_ROTORS};
use crate::domain_rand::{DomainRandConfig, SampledDomainParams};
use crate::frames::{euler_to_quat, normalize_quat, Quat, Vec3, GRAVITY};
use crate::quad_6dof::{CrashConfig, Quad6DoF, QuadState};
use crate::sensors::{sample_sensors, SensorConfig, SensorMeasurement, SimRng};
use crate::soft_px4::{ControlMode, SoftPX4Controller};

pub fn cpu_parallel_threads() -> usize {
    rayon::current_num_threads()
}

pub const FLAG_ARMED: u8 = 1 << 0;
pub const FLAG_ON_GROUND: u8 = 1 << 1;
pub const FLAG_CRASHED: u8 = 1 << 2;
pub const FLAG_ACCEL_SAT: u8 = 1 << 3;
pub const FLAG_GYRO_SAT: u8 = 1 << 4;

#[inline]
pub fn pack_state_13(s: &QuadState, out: &mut [f64]) {
    out[0] = s.pos_ned[0];
    out[1] = s.pos_ned[1];
    out[2] = s.pos_ned[2];
    out[3] = s.quat_frd_to_ned[0];
    out[4] = s.quat_frd_to_ned[1];
    out[5] = s.quat_frd_to_ned[2];
    out[6] = s.quat_frd_to_ned[3];
    out[7] = s.vel_ned[0];
    out[8] = s.vel_ned[1];
    out[9] = s.vel_ned[2];
    out[10] = s.omega_frd[0];
    out[11] = s.omega_frd[1];
    out[12] = s.omega_frd[2];
}

#[inline]
pub fn pack_meas_13(m: &SensorMeasurement, out: &mut [f64]) {
    out[0] = m.pos_ned[0];
    out[1] = m.pos_ned[1];
    out[2] = m.pos_ned[2];
    out[3] = m.quat_frd_to_ned[0];
    out[4] = m.quat_frd_to_ned[1];
    out[5] = m.quat_frd_to_ned[2];
    out[6] = m.quat_frd_to_ned[3];
    out[7] = m.vel_ned[0];
    out[8] = m.vel_ned[1];
    out[9] = m.vel_ned[2];
    out[10] = m.gyro_frd[0];
    out[11] = m.gyro_frd[1];
    out[12] = m.gyro_frd[2];
}

#[inline]
pub fn pack_flags(s: &QuadState, m: &SensorMeasurement) -> u8 {
    let mut f = 0u8;
    if s.armed {
        f |= FLAG_ARMED;
    }
    if s.on_ground {
        f |= FLAG_ON_GROUND;
    }
    if s.crashed {
        f |= FLAG_CRASHED;
    }
    if m.accel_saturated {
        f |= FLAG_ACCEL_SAT;
    }
    if m.gyro_saturated {
        f |= FLAG_GYRO_SAT;
    }
    f
}

/// Mode-tagged action entry stored inside the action delay ring buffer.
#[derive(Debug, Clone, Copy)]
enum QueuedAction {
    /// Pre-filled after reset until the first caller command exits the delay queue.
    Neutral,
    /// Caller command paired with the ControlMode under which it was submitted.
    Command { mode: ControlMode, action: [f64; MAX_ROTORS] },
}

/// Dynamic-capacity ring-buffer delay line allocated only on `new`/`reset` (zero allocation in step loop).
#[derive(Debug, Clone)]
struct DelayQueue<T: Copy> {
    buf: Vec<T>,
    delay: usize,
    head: usize,
}

impl<T: Copy> DelayQueue<T> {
    fn new(delay: usize, init_val: T) -> Self {
        Self {
            buf: vec![init_val; delay + 1],
            delay,
            head: 0,
        }
    }

    fn reset(&mut self, delay: usize, init_val: T) {
        self.delay = delay;
        self.head = 0;
        let cap = delay + 1;
        self.buf.clear();
        self.buf.resize(cap, init_val);
    }

    #[inline]
    fn push_and_read(&mut self, value: T) -> T {
        if self.delay == 0 {
            self.buf[0] = value;
            return value;
        }
        let cap = self.buf.len(); // always == self.delay + 1
        self.buf[self.head] = value;
        let next_head = (self.head + 1) % cap;
        let out = self.buf[next_head];
        self.head = next_head;
        out
    }

    #[inline]
    fn peek_delayed(&self) -> T {
        self.buf[self.head]
    }
}

/// Independent per-environment simulation slot.
#[derive(Debug, Clone)]
pub struct EnvSlot {
    pub quad: Quad6DoF,
    pub ctrl: SoftPX4Controller,
    pub rng: SimRng,
    pub sensor_cfg: SensorConfig,
    pub wind_ned: Vec3,
    pub step_count: usize,
    pub last_motor_cmd: [f64; MAX_ROTORS],
    pub last_meas: SensorMeasurement,
    pub sampled: SampledDomainParams,
    init_pos_ned: Vec3,
    init_quat: Quat,
    init_yaw: f64,
    init_hover: bool,
    action_q: DelayQueue<QueuedAction>,
    obs_q: DelayQueue<SensorMeasurement>,
}

impl EnvSlot {
    fn new(
        nominal_spec: &AirframeSpec,
        base_sensor_cfg: &SensorConfig,
        crash_cfg: CrashConfig,
        seed: u64,
    ) -> Self {
        let mut rng = SimRng::from_seed(seed);
        let sampled = DomainRandConfig::default().sample(nominal_spec, base_sensor_cfg, &mut rng);
        let mut quad = Quad6DoF::new(sampled.plant_spec.clone());
        quad.crash_cfg = crash_cfg;
        let ctrl = SoftPX4Controller::new(&sampled.controller_spec);
        let last_meas = sample_sensors(&quad.state, &sampled.sensor_cfg, &mut rng);
        let init_pos_ned = quad.state.pos_ned;
        let init_quat = quad.state.quat_frd_to_ned;
        let init_yaw = quad.state.euler_rpy()[2];
        let init_hover = quad.state.armed && !quad.state.on_ground;
        Self {
            quad,
            ctrl,
            rng,
            sensor_cfg: sampled.sensor_cfg,
            wind_ned: [0.0; 3],
            step_count: 0,
            last_motor_cmd: [0.0; MAX_ROTORS],
            last_meas,
            sampled,
            init_pos_ned,
            init_quat,
            init_yaw,
            init_hover,
            action_q: DelayQueue::new(0, QueuedAction::Neutral),
            obs_q: DelayQueue::new(0, last_meas),
        }
    }

    #[inline]
    fn neutral_command(&self, mode: ControlMode) -> (ControlMode, [f64; MAX_ROTORS]) {
        let mut out = [0.0; MAX_ROTORS];
        if !self.quad.state.armed {
            out[4] = f64::NAN;
            return (ControlMode::Motor, out);
        }
        if self.init_hover {
            match mode {
                ControlMode::Position => {
                    out[0] = self.init_pos_ned[0];
                    out[1] = self.init_pos_ned[1];
                    out[2] = self.init_pos_ned[2];
                    out[3] = self.init_yaw;
                    out[4] = f64::NAN;
                    (ControlMode::Position, out)
                }
                ControlMode::Velocity => {
                    out[4] = f64::NAN;
                    (ControlMode::Velocity, out)
                }
                ControlMode::Attitude => {
                    let thr = self
                        .ctrl
                        .thrust_mapper
                        .specific_thrust_to_px4_thrust(GRAVITY, self.quad.state.battery_voltage);
                    out[0] = thr;
                    out[1] = self.init_quat[0];
                    out[2] = self.init_quat[1];
                    out[3] = self.init_quat[2];
                    out[4] = self.init_quat[3];
                    (ControlMode::Attitude, out)
                }
                ControlMode::Ctbr => {
                    out[0] = GRAVITY;
                    out[4] = f64::NAN;
                    (ControlMode::Ctbr, out)
                }
                ControlMode::CtbrNorm => {
                    let thr = self
                        .ctrl
                        .thrust_mapper
                        .specific_thrust_to_px4_thrust(GRAVITY, self.quad.state.battery_voltage);
                    out[0] = thr;
                    out[4] = f64::NAN;
                    (ControlMode::CtbrNorm, out)
                }
                ControlMode::Motor => {
                    let u = self
                        .ctrl
                        .thrust_mapper
                        .specific_thrust_to_motor_cmd(GRAVITY, self.quad.state.battery_voltage);
                    for v in &mut out[..self.quad.spec.num_rotors()] {
                        *v = u;
                    }
                    (ControlMode::Motor, out)
                }
            }
        } else {
            match mode {
                ControlMode::Position => {
                    out[0] = self.init_pos_ned[0];
                    out[1] = self.init_pos_ned[1];
                    out[2] = self.init_pos_ned[2];
                    out[3] = self.init_yaw;
                    out[4] = f64::NAN;
                    (ControlMode::Position, out)
                }
                ControlMode::Velocity => {
                    out[4] = f64::NAN;
                    (ControlMode::Velocity, out)
                }
                ControlMode::Attitude => {
                    out[0] = 0.0;
                    out[1] = self.init_quat[0];
                    out[2] = self.init_quat[1];
                    out[3] = self.init_quat[2];
                    out[4] = self.init_quat[3];
                    (ControlMode::Attitude, out)
                }
                ControlMode::Ctbr | ControlMode::CtbrNorm | ControlMode::Motor => {
                    out[4] = f64::NAN;
                    (mode, out)
                }
            }
        }
    }

    pub fn reset_env(
        &mut self,
        nominal_spec: &AirframeSpec,
        base_sensor_cfg: &SensorConfig,
        domain_rand: &DomainRandConfig,
        crash_cfg: CrashConfig,
        pos_ned: Vec3,
        vel_ned: Vec3,
        quat: Quat,
        hover_init: bool,
        armed: bool,
        randomize: bool,
    ) {
        if randomize && domain_rand.enabled {
            let sampled = domain_rand.sample(nominal_spec, base_sensor_cfg, &mut self.rng);
            self.quad.set_spec(sampled.plant_spec.clone());
            self.ctrl = SoftPX4Controller::new(&sampled.controller_spec);
            self.sensor_cfg = sampled.sensor_cfg;
            self.wind_ned = sampled.wind_ned;
            self.sampled = sampled;
        } else {
            self.quad.set_spec(nominal_spec.clone());
            self.ctrl = SoftPX4Controller::new(nominal_spec);
            self.sensor_cfg = *base_sensor_cfg;
            self.wind_ned = [0.0; 3];
            self.sampled = DomainRandConfig::default().sample(nominal_spec, base_sensor_cfg, &mut self.rng);
        }

        self.quad.crash_cfg = crash_cfg;
        self.quad.reset_with_soc(
            pos_ned,
            vel_ned,
            normalize_quat(quat),
            hover_init,
            armed,
            self.sampled.initial_battery_soc,
        );
        let yaw0 = self.quad.state.euler_rpy()[2];
        self.ctrl.reset(yaw0);
        self.step_count = 0;
        self.init_pos_ned = self.quad.state.pos_ned;
        self.init_quat = self.quad.state.quat_frd_to_ned;
        self.init_yaw = yaw0;
        self.init_hover = hover_init && armed && !self.quad.state.on_ground;
        self.last_motor_cmd = [0.0; MAX_ROTORS];
        if self.init_hover {
            let u_hov = self.quad.spec.hover_motor_cmd();
            for v in &mut self.last_motor_cmd[..self.quad.spec.num_rotors()] {
                *v = u_hov;
            }
        }
        self.last_meas = sample_sensors(&self.quad.state, &self.sensor_cfg, &mut self.rng);
        self.action_q
            .reset(self.sampled.action_delay_steps, QueuedAction::Neutral);
        self.obs_q.reset(self.sampled.obs_delay_steps, self.last_meas);
    }

    #[inline]
    pub fn step_control(
        &mut self,
        raw_action: &[f64],
        mode: ControlMode,
        dt_phys: f64,
        substeps: usize,
    ) -> SensorMeasurement {
        let mut padded = [0.0_f64; MAX_ROTORS];
        let copy_n = raw_action.len().min(MAX_ROTORS);
        padded[..copy_n].copy_from_slice(&raw_action[..copy_n]);
        if copy_n < 5 && mode != ControlMode::Motor {
            padded[4] = f64::NAN;
        }
        let queued = self.action_q.push_and_read(QueuedAction::Command {
            mode,
            action: padded,
        });
        let (exec_mode, act) = match queued {
            QueuedAction::Neutral => self.neutral_command(mode),
            QueuedAction::Command { mode: m, action: a } => (m, a),
        };
        let n_rot = self.quad.spec.num_rotors();
        let mut u = [0.0; MAX_ROTORS];
        for _ in 0..substeps.max(1) {
            u = if self.quad.state.armed {
                self.ctrl.compute_motor_commands(&self.quad.state, &act, exec_mode, dt_phys)
            } else {
                [0.0; MAX_ROTORS]
            };
            self.quad.step_with_wind(&u[..n_rot], dt_phys, self.wind_ned);
        }
        self.last_motor_cmd = u;
        self.step_count += 1;
        self.last_meas = sample_sensors(&self.quad.state, &self.sensor_cfg, &mut self.rng);
        self.obs_q.push_and_read(self.last_meas)
    }

    #[inline]
    pub fn current_delayed_meas(&self) -> SensorMeasurement {
        self.obs_q.peek_delayed()
    }

    #[inline]
    pub fn current_delayed_obs_13(&self) -> [f64; 13] {
        self.obs_q.peek_delayed().state_13d()
    }
}

/// Multi-threaded CPU Rayon parallel batch quadrotor simulator.
pub struct BatchQuadSim {
    pub nominal_spec: AirframeSpec,
    pub base_sensor_cfg: SensorConfig,
    pub domain_rand: DomainRandConfig,
    pub crash_cfg: CrashConfig,
    pub base_seed: u64,
    pub envs: Vec<EnvSlot>,
}

impl BatchQuadSim {
    pub fn new(spec: AirframeSpec, num_envs: usize) -> Self {
        Self::new_with_config(
            spec,
            num_envs,
            0,
            SensorConfig::default(),
            DomainRandConfig::default(),
            CrashConfig::default(),
        )
    }

    pub fn new_with_config(
        spec: AirframeSpec,
        num_envs: usize,
        base_seed: u64,
        sensor_cfg: SensorConfig,
        domain_rand: DomainRandConfig,
        crash_cfg: CrashConfig,
    ) -> Self {
        let envs = (0..num_envs)
            .map(|i| {
                let env_seed = base_seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                EnvSlot::new(&spec, &sensor_cfg, crash_cfg, env_seed)
            })
            .collect();
        Self {
            nominal_spec: spec,
            base_sensor_cfg: sensor_cfg,
            domain_rand,
            crash_cfg,
            base_seed,
            envs,
        }
    }

    pub fn len(&self) -> usize {
        self.envs.len()
    }

    pub fn num_rotors(&self) -> usize {
        self.nominal_spec.num_rotors()
    }

    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    pub fn reseed(&mut self, base_seed: u64) {
        self.base_seed = base_seed;
        for (i, env) in self.envs.iter_mut().enumerate() {
            env.rng = SimRng::from_seed(
                base_seed.wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
        }
    }

    pub fn reset_all(&mut self, pos_ned: [f64; 3], hover_init: bool) {
        self.reset_all_full(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, true, self.domain_rand.enabled);
    }

    pub fn reset_all_full(
        &mut self,
        pos_ned: Vec3,
        vel_ned: Vec3,
        quat: Quat,
        hover_init: bool,
        armed: bool,
        randomize: bool,
    ) {
        let spec = &self.nominal_spec;
        let scfg = &self.base_sensor_cfg;
        let dr = &self.domain_rand;
        let ccfg = self.crash_cfg;
        if self.envs.len() <= 16 {
            for e in &mut self.envs {
                e.reset_env(spec, scfg, dr, ccfg, pos_ned, vel_ned, quat, hover_init, armed, randomize);
            }
        } else {
            self.envs.par_iter_mut().for_each(|e| {
                e.reset_env(spec, scfg, dr, ccfg, pos_ned, vel_ned, quat, hover_init, armed, randomize);
            });
        }
    }

    /// Reset a specific subset of environments without disturbing any other environment!
    /// Validates ALL indices upfront; if any index is out of bounds, returns `Err` without
    /// mutating any environment state or RNG.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_indices(
        &mut self,
        indices: &[usize],
        positions_flat: Option<&[f64]>,
        velocities_flat: Option<&[f64]>,
        yaws: Option<&[f64]>,
        hover_init: bool,
        armed: bool,
        randomize: bool,
    ) -> Result<(), String> {
        let n = self.envs.len();
        for &idx in indices {
            if idx >= n {
                return Err(format!(
                    "reset_indices index {idx} is out of bounds for num_envs={n}"
                ));
            }
        }

        let spec = self.nominal_spec.clone();
        let scfg = self.base_sensor_cfg;
        let dr = self.domain_rand.clone();
        let ccfg = self.crash_cfg;

        for (k, &idx) in indices.iter().enumerate() {
            let pos = if let Some(pf) = positions_flat {
                let off = k * 3;
                if off + 2 < pf.len() {
                    [pf[off], pf[off + 1], pf[off + 2]]
                } else {
                    [0.0, 0.0, -1.5]
                }
            } else {
                [0.0, 0.0, -1.5]
            };
            let vel = if let Some(vf) = velocities_flat {
                let off = k * 3;
                if off + 2 < vf.len() {
                    [vf[off], vf[off + 1], vf[off + 2]]
                } else {
                    [0.0; 3]
                }
            } else {
                [0.0; 3]
            };
            let q = if let Some(ys) = yaws {
                let yaw = ys.get(k).copied().unwrap_or(0.0);
                euler_to_quat(0.0, 0.0, yaw)
            } else {
                [1.0, 0.0, 0.0, 0.0]
            };
            self.envs[idx].reset_env(&spec, &scfg, &dr, ccfg, pos, vel, q, hover_init, armed, randomize);
        }
        Ok(())
    }

    pub fn set_wind_all(&mut self, wind_ned: Vec3) {
        for e in &mut self.envs {
            e.wind_ned = wind_ned;
        }
    }

    pub fn set_wind_batch(&mut self, winds_flat: &[f64]) {
        for (i, e) in self.envs.iter_mut().enumerate() {
            let off = i * 3;
            if off + 2 < winds_flat.len() {
                e.wind_ned = [winds_flat[off], winds_flat[off + 1], winds_flat[off + 2]];
            }
        }
    }

    /// High-throughput zero-allocation batch step into flat contiguous output slices.
    ///
    /// - `actions_flat`: length `N * action_dim` (`action_dim` is 4 or 5)
    /// - `out_gt_13`: length `N * 13` (ground-truth `[pos(3), quat(4), vel(3), omega(3)]`)
    /// - `out_obs_13`: length `N * 13` (sensor-measured + delayed `[pos(3), quat(4), vel(3), gyro(3)]`)
    /// - `out_imu_6`: length `N * 6` (sensor-measured `[ax, ay, az, gx, gy, gz]`, clipped if configured)
    /// - `out_motor`: length `N * num_rotors` (`motor_omega`)
    /// - `out_flags`: length `N` (bitmask `FLAG_*`)
    #[allow(clippy::too_many_arguments)]
    pub fn step_batch_flat(
        &mut self,
        actions_flat: &[f64],
        action_dim: usize,
        mode: ControlMode,
        dt_phys: f64,
        substeps: usize,
        out_gt_13: &mut [f64],
        out_obs_13: &mut [f64],
        out_imu_6: &mut [f64],
        out_motor: &mut [f64],
        out_flags: &mut [u8],
    ) {
        let n = self.envs.len();
        let n_rot = self.num_rotors();
        let sub = substeps.max(1);

        let step_one = |env: &mut EnvSlot,
                        act_slice: &[f64],
                        gt_s: &mut [f64],
                        obs_s: &mut [f64],
                        imu_s: &mut [f64],
                        mot_s: &mut [f64],
                        flag_s: &mut u8| {
            let delayed_meas = env.step_control(act_slice, mode, dt_phys, sub);
            pack_state_13(&env.quad.state, gt_s);
            pack_meas_13(&delayed_meas, obs_s);
            imu_s[0] = delayed_meas.accel_frd[0];
            imu_s[1] = delayed_meas.accel_frd[1];
            imu_s[2] = delayed_meas.accel_frd[2];
            imu_s[3] = delayed_meas.gyro_frd[0];
            imu_s[4] = delayed_meas.gyro_frd[1];
            imu_s[5] = delayed_meas.gyro_frd[2];
            mot_s.copy_from_slice(&env.quad.state.motor_omega[..n_rot]);
            *flag_s = pack_flags(&env.quad.state, &delayed_meas);
        };

        if n <= 16 {
            for i in 0..n {
                step_one(
                    &mut self.envs[i],
                    &actions_flat[(i * action_dim)..((i + 1) * action_dim)],
                    &mut out_gt_13[(i * 13)..((i + 1) * 13)],
                    &mut out_obs_13[(i * 13)..((i + 1) * 13)],
                    &mut out_imu_6[(i * 6)..((i + 1) * 6)],
                    &mut out_motor[(i * n_rot)..((i + 1) * n_rot)],
                    &mut out_flags[i],
                );
            }
        } else {
            self.envs
                .par_iter_mut()
                .zip(actions_flat.par_chunks_exact(action_dim))
                .zip(out_gt_13.par_chunks_exact_mut(13))
                .zip(out_obs_13.par_chunks_exact_mut(13))
                .zip(out_imu_6.par_chunks_exact_mut(6))
                .zip(out_motor.par_chunks_exact_mut(n_rot))
                .zip(out_flags.par_iter_mut())
                .for_each(|((((((env, act_s), gt_s), obs_s), imu_s), mot_s), flag_s)| {
                    step_one(env, act_s, gt_s, obs_s, imu_s, mot_s, flag_s);
                });
        }
    }

    pub fn write_states_flat(
        &self,
        out_gt_13: &mut [f64],
        out_obs_13: &mut [f64],
        out_imu_6: &mut [f64],
        out_motor: &mut [f64],
        out_flags: &mut [u8],
    ) {
        let n_rot = self.num_rotors();
        for (i, env) in self.envs.iter().enumerate() {
            let delayed_meas = env.current_delayed_meas();
            pack_state_13(&env.quad.state, &mut out_gt_13[(i * 13)..((i + 1) * 13)]);
            pack_meas_13(&delayed_meas, &mut out_obs_13[(i * 13)..((i + 1) * 13)]);
            let imu_s = &mut out_imu_6[(i * 6)..((i + 1) * 6)];
            imu_s[0] = delayed_meas.accel_frd[0];
            imu_s[1] = delayed_meas.accel_frd[1];
            imu_s[2] = delayed_meas.accel_frd[2];
            imu_s[3] = delayed_meas.gyro_frd[0];
            imu_s[4] = delayed_meas.gyro_frd[1];
            imu_s[5] = delayed_meas.gyro_frd[2];
            out_motor[(i * n_rot)..((i + 1) * n_rot)].copy_from_slice(&env.quad.state.motor_omega[..n_rot]);
            out_flags[i] = pack_flags(&env.quad.state, &delayed_meas);
        }
    }

    /// Convenience Rust-native batch step.
    pub fn step_batch(&mut self, actions: &[[f64; 5]], mode: ControlMode, dt_phys: f64, substeps: usize) {
        let sub = substeps.max(1);
        if self.envs.len() <= 16 {
            for (env, act) in self.envs.iter_mut().zip(actions.iter()) {
                env.step_control(act, mode, dt_phys, sub);
            }
        } else {
            self.envs
                .par_iter_mut()
                .zip(actions.par_iter())
                .for_each(|(env, act)| {
                    env.step_control(act, mode, dt_phys, sub);
                });
        }
    }

    pub fn states(&self) -> Vec<QuadState> {
        self.envs.iter().map(|e| e.quad.state).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frames::GRAVITY;

    #[test]
    fn test_batch_isolation_partial_reset_and_single_vs_batch_equivalence() {
        let spec = AirframeSpec::x500();
        let mut batch = BatchQuadSim::new(spec.clone(), 8);
        batch.reset_all([0.0, 0.0, -1.5], true);

        let mut single_q = Quad6DoF::new(spec.clone());
        let mut single_c = SoftPX4Controller::new(&spec);
        single_q.reset([0.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
        single_c.reset(0.0);

        let act_hover = [GRAVITY, 0.0, 0.0, 0.0, f64::NAN];
        let act_roll = [GRAVITY, 0.4, -0.2, 0.1, f64::NAN];
        let mut acts = vec![act_hover; 8];
        acts[3] = act_roll;

        for _ in 0..20 {
            batch.step_batch(&acts, ControlMode::Ctbr, 0.004, 5);
            for _ in 0..5 {
                let u = single_c.compute_motor_commands(&single_q.state, &act_roll, ControlMode::Ctbr, 0.004);
                single_q.step(&u, 0.004);
            }
        }

        // Exact bitwise/machine-precision match between single Rust sim and BatchQuadSim slot 3!
        for k in 0..3 {
            assert!((batch.envs[3].quad.state.pos_ned[k] - single_q.state.pos_ned[k]).abs() < 1e-12);
            assert!((batch.envs[3].quad.state.vel_ned[k] - single_q.state.vel_ned[k]).abs() < 1e-12);
            assert!((batch.envs[3].quad.state.omega_frd[k] - single_q.state.omega_frd[k]).abs() < 1e-12);
        }

        // Reset ONLY env 3 and verify env 0 and env 5 are 100% untouched
        let env0_before = batch.envs[0].quad.state.pos_ned;
        let env5_before = batch.envs[5].quad.state.pos_ned;
        let pos_override = [2.0, -1.0, -2.5];
        batch
            .reset_indices(&[3], Some(&pos_override), None, None, true, true, false)
            .unwrap();
        assert!((batch.envs[3].quad.state.pos_ned[0] - 2.0).abs() < 1e-12);
        assert!((batch.envs[3].quad.state.pos_ned[2] - (-2.5)).abs() < 1e-12);
        assert_eq!(batch.envs[0].quad.state.pos_ned, env0_before);
        assert_eq!(batch.envs[5].quad.state.pos_ned, env5_before);
    }

    #[test]
    fn test_p0_action_delay_reset_and_mode_switch_serial_and_rayon() {
        let spec = AirframeSpec::x500();
        let cal = spec.hover_calibration(None);

        for num_envs in [2usize, 32usize] {
            // 1. Constant hover with delay=2 across reset_all and reset_indices must match zero-delay
            let mut dr = DomainRandConfig::default();
            dr.enabled = true;
            dr.action_delay_steps_range = [2, 2];

            for (label, mode, act) in [
                ("ctbr", ControlMode::Ctbr, [GRAVITY, 0.0, 0.0, 0.0, f64::NAN]),
                ("ctbr_norm", ControlMode::CtbrNorm, [cal.hover_thrust_norm, 0.0, 0.0, 0.0, f64::NAN]),
                ("position", ControlMode::Position, [0.0, 0.0, -1.5, 0.0, f64::NAN]),
                ("velocity", ControlMode::Velocity, [0.0, 0.0, 0.0, 0.0, f64::NAN]),
                ("attitude", ControlMode::Attitude, [cal.hover_thrust_norm, 1.0, 0.0, 0.0, 0.0]),
                ("motor", ControlMode::Motor, [cal.hover_motor_cmd, cal.hover_motor_cmd, cal.hover_motor_cmd, cal.hover_motor_cmd, f64::NAN]),
            ] {
                let mut sim = BatchQuadSim::new_with_config(
                    spec.clone(),
                    num_envs,
                    7,
                    SensorConfig::default(),
                    dr.clone(),
                    CrashConfig::default(),
                );
                sim.reset_all([0.0, 0.0, -1.5], true);

                let actions_flat: Vec<f64> = (0..num_envs).flat_map(|_| act).collect();
                let mut gt = vec![0.0; num_envs * 13];
                let mut obs = vec![0.0; num_envs * 13];
                let mut imu = vec![0.0; num_envs * 6];
                let mut mot = vec![0.0; num_envs * 4];
                let mut flg = vec![0u8; num_envs];

                for step in 0..5 {
                    if step == 2 {
                        sim.reset_indices(&[0], None, None, None, true, true, true)
                            .unwrap();
                    }
                    sim.step_batch_flat(
                        &actions_flat,
                        5,
                        mode,
                        0.004,
                        5,
                        &mut gt,
                        &mut obs,
                        &mut imu,
                        &mut mot,
                        &mut flg,
                    );
                    for i in 0..num_envs {
                        let vz = gt[i * 13 + 9];
                        let wy = gt[i * 13 + 11];
                        assert!(
                            vz.abs() < 1e-6 && wy.abs() < 1e-6,
                            "N={num_envs} {label} step={step} env={i}: unexpected impulse vz={vz}, wy={wy}"
                        );
                    }
                }
            }

            // 2. POS -> CTBR mode switch under delay=2 must produce zero mode-mixing impulse
            let mut sim_sw = BatchQuadSim::new_with_config(
                spec.clone(),
                num_envs,
                11,
                SensorConfig::default(),
                dr.clone(),
                CrashConfig::default(),
            );
            sim_sw.reset_all([0.0, 0.0, -1.5], true);
            let pos_flat: Vec<f64> = (0..num_envs).flat_map(|_| [0.0, 0.0, -1.5, 0.0]).collect();
            let ctbr_hover_flat: Vec<f64> = (0..num_envs).flat_map(|_| [GRAVITY, 0.0, 0.0, 0.0]).collect();
            let ctbr_roll_flat: Vec<f64> = (0..num_envs).flat_map(|_| [GRAVITY, 0.5, 0.0, 0.0]).collect();
            let mut gt = vec![0.0; num_envs * 13];
            let mut obs = vec![0.0; num_envs * 13];
            let mut imu = vec![0.0; num_envs * 6];
            let mut mot = vec![0.0; num_envs * 4];
            let mut flg = vec![0u8; num_envs];

            for _ in 0..4 {
                sim_sw.step_batch_flat(&pos_flat, 4, ControlMode::Position, 0.004, 5, &mut gt, &mut obs, &mut imu, &mut mot, &mut flg);
            }
            // Switch to CTBR hover: queued POS [0, 0, -1.5, 0] must execute as POS, not CTBR!
            for s in 0..4 {
                sim_sw.step_batch_flat(&ctbr_hover_flat, 4, ControlMode::Ctbr, 0.004, 5, &mut gt, &mut obs, &mut imu, &mut mot, &mut flg);
                for i in 0..num_envs {
                    assert!(
                        gt[i * 13 + 9].abs() < 1e-6 && gt[i * 13 + 11].abs() < 1e-6,
                        "N={num_envs} POS->CTBR switch step={s} env={i}: vz={}, wy={}",
                        gt[i * 13 + 9],
                        gt[i * 13 + 11]
                    );
                }
            }
            // Non-zero roll-rate command must take effect only after exact 2-step delay (on 3rd step)
            for s in 1..=4 {
                sim_sw.step_batch_flat(&ctbr_roll_flat, 4, ControlMode::Ctbr, 0.004, 5, &mut gt, &mut obs, &mut imu, &mut mot, &mut flg);
                let wx = gt[(num_envs - 1) * 13 + 10];
                if s <= 2 {
                    assert!(wx.abs() < 1e-6, "N={num_envs} step={s}: command took effect early wx={wx}");
                } else {
                    assert!(wx > 0.05, "N={num_envs} step={s}: delayed roll command did not activate wx={wx}");
                }
            }
        }
    }

    #[test]
    fn test_p0_exact_20_step_delay_and_imu_alignment_serial_and_rayon() {
        let spec = AirframeSpec::x500();

        for num_envs in [2usize, 32usize] {
            // Exact 20-step action delay (no silent truncation at 16!)
            let mut dr_act = DomainRandConfig::default();
            dr_act.enabled = true;
            dr_act.action_delay_steps_range = [20, 20];
            let mut sim_act = BatchQuadSim::new_with_config(
                spec.clone(),
                num_envs,
                21,
                SensorConfig::default(),
                dr_act,
                CrashConfig::default(),
            );
            sim_act.reset_all([0.0, 0.0, -1.5], true);
            assert_eq!(sim_act.envs[num_envs - 1].sampled.action_delay_steps, 20);

            let act_step: Vec<f64> = (0..num_envs).flat_map(|_| [GRAVITY, 0.6, 0.0, 0.0]).collect();
            let mut gt = vec![0.0; num_envs * 13];
            let mut obs = vec![0.0; num_envs * 13];
            let mut imu = vec![0.0; num_envs * 6];
            let mut mot = vec![0.0; num_envs * 4];
            let mut flg = vec![0u8; num_envs];
            let mut first_gt_wx_step = None;
            for step in 1..=25 {
                sim_act.step_batch_flat(&act_step, 4, ControlMode::Ctbr, 0.004, 5, &mut gt, &mut obs, &mut imu, &mut mot, &mut flg);
                let wx = gt[(num_envs - 1) * 13 + 10];
                if first_gt_wx_step.is_none() && wx.abs() > 1e-6 {
                    first_gt_wx_step = Some(step);
                }
            }
            assert_eq!(first_gt_wx_step, Some(21), "N={num_envs}: 20-step action delay must activate at step 21");

            // Exact 20-step obs delay + IMU/obs gyro & saturation alignment
            let mut dr_obs = DomainRandConfig::default();
            dr_obs.enabled = true;
            dr_obs.obs_delay_steps_range = [20, 20];
            let mut sim_obs = BatchQuadSim::new_with_config(
                spec.clone(),
                num_envs,
                23,
                SensorConfig::default(),
                dr_obs,
                CrashConfig::default(),
            );
            sim_obs.reset_all([0.0, 0.0, -1.5], true);
            assert_eq!(sim_obs.envs[num_envs - 1].sampled.obs_delay_steps, 20);

            let mut first_obs_wx_step = None;
            let mut first_imu_wx_step = None;
            for step in 1..=25 {
                sim_obs.step_batch_flat(&act_step, 4, ControlMode::Ctbr, 0.004, 5, &mut gt, &mut obs, &mut imu, &mut mot, &mut flg);
                for i in 0..num_envs {
                    for axis in 0..3 {
                        assert!(
                            (obs[i * 13 + 10 + axis] - imu[i * 6 + 3 + axis]).abs() < 1e-12,
                            "N={num_envs} step={step} env={i} axis={axis}: obs gyro != imu gyro"
                        );
                    }
                }
                let owx = obs[(num_envs - 1) * 13 + 10];
                let iwx = imu[(num_envs - 1) * 6 + 3];
                if first_obs_wx_step.is_none() && owx.abs() > 1e-6 {
                    first_obs_wx_step = Some(step);
                }
                if first_imu_wx_step.is_none() && iwx.abs() > 1e-6 {
                    first_imu_wx_step = Some(step);
                }
            }
            assert_eq!(first_obs_wx_step, Some(21), "N={num_envs}: 20-step obs delay must appear at step 21");
            assert_eq!(first_imu_wx_step, Some(21), "N={num_envs}: 20-step IMU delay must match obs at step 21");

            // Also verify write_states_flat (get_states) preserves IMU/obs alignment
            sim_obs.write_states_flat(&mut gt, &mut obs, &mut imu, &mut mot, &mut flg);
            for i in 0..num_envs {
                for axis in 0..3 {
                    assert!((obs[i * 13 + 10 + axis] - imu[i * 6 + 3 + axis]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_reset_indices_rejects_out_of_bounds_atomically() {
        let spec = AirframeSpec::x500();
        let scfg = SensorConfig {
            enabled: true,
            ..SensorConfig::default()
        };
        let mut dr = DomainRandConfig::default();
        dr.enabled = true;
        dr.mass_scale_range = [0.85, 1.15];

        let mut sim = BatchQuadSim::new_with_config(spec.clone(), 2, 123, scfg, dr.clone(), CrashConfig::default());
        let mut ctrl_sim = BatchQuadSim::new_with_config(spec, 2, 123, scfg, dr, CrashConfig::default());
        sim.reset_all([0.0, 0.0, -1.5], true);
        ctrl_sim.reset_all([0.0, 0.0, -1.5], true);

        let acts = [[GRAVITY, 0.4, -0.2, 0.1, f64::NAN]; 2];
        sim.step_batch(&acts, ControlMode::Ctbr, 0.004, 5);
        ctrl_sim.step_batch(&acts, ControlMode::Ctbr, 0.004, 5);

        let pos0_before = sim.envs[0].quad.state.pos_ned;
        let mass0_before = sim.envs[0].quad.spec.mass;
        let err = sim.reset_indices(&[0, 9], None, None, None, true, true, true);
        assert!(err.is_err(), "Expected out-of-bounds reset_indices([0, 9]) to fail");

        // Neither state nor RNG of env 0 may have changed!
        assert_eq!(sim.envs[0].quad.state.pos_ned, pos0_before);
        assert_eq!(sim.envs[0].quad.spec.mass, mass0_before);
        let m_sim = sim.envs[0].step_control(&acts[0], ControlMode::Ctbr, 0.004, 5);
        let m_ctrl = ctrl_sim.envs[0].step_control(&acts[0], ControlMode::Ctbr, 0.004, 5);
        assert_eq!(m_sim.accel_frd, m_ctrl.accel_frd);
        assert_eq!(m_sim.gyro_frd, m_ctrl.gyro_frd);
    }
}
