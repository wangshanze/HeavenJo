//! Unified 3-layer thrust & CTBR conversion model aligned 1:1 with official PX4-Autopilot.
//!
//! Three strictly distinct physical quantities are maintained across the entire stack:
//!   1. **Physical specific thrust** `c` [m/s^2] (`ControlMode::Ctbr`: `[c, wx, wy, wz]`):
//!        Hover equilibrium is always `c = g = 9.80665 m/s^2`.
//!        Required rotor angular speed: `omega_req = sqrt(m * c / (N * k_f))`.
//!   2. **Motor command (throttle)** `u` in `[0, 1]` (`ControlMode::Motor` / `HIL_ACTUATOR_CONTROLS`):
//!        Input to `Quad6DoF` motor dynamics:
//!          `omega_cmd(u, V) = (omega_idle + u * (omega_max - omega_idle)) * s_V`
//!        Exact inverse:
//!          `u(c, V) = clamp((omega_req(c) / s_V - omega_idle) / (omega_max - omega_idle), 0, 1)`
//!   3. **PX4 normalized collective thrust** `T_norm` in `[0, 1]` (`ControlMode::CtbrNorm`,
//!      `ControlMode::Attitude`, `SET_ATTITUDE_TARGET.thrust`, `MPC_THR_HOVER`):
//!        Matches `PX4-Autopilot/src/lib/mixer_module/functions/FunctionMotors.hpp` (`THR_MDL_FAC = k`):
//!          Forward:  `T_norm(u; k) = k * u^2 + (1 - k) * u`
//!          Inverse:  `u(T_norm; k) = T_norm` if `k == 0`, else
//!                    `(-(1 - k) + sqrt((1 - k)^2 + 4 * k * T_norm)) / (2 * k)`
//!
//! At `k = THR_MDL_FAC = 1.0` (standard across HeavenJo SoftPX4 & WSL2 PX4 SITL):
//!   - X500: `omega_hover = 769.4324 rad/s`, `u_hover = 0.728744`, `T_hover = 0.531068`
//!   - Iris: `omega_hover = 802.7460 rad/s`, `u_hover = 0.702746`, `T_hover = 0.493852`

use crate::frames::GRAVITY;
use serde::{Deserialize, Serialize};

/// Default PX4 `THR_MDL_FAC` shared across SoftPX4 and WSL2 PX4 SITL.
pub const DEFAULT_THR_MDL_FAC: f64 = 1.0;

/// Exact PX4 `FunctionMotors` forward thrust curve: motor command `u` in `[0, 1]` -> normalized thrust `T_norm` in `[0, 1]`.
#[inline]
pub fn motor_cmd_to_px4_thrust(u: f64, thr_mdl_fac: f64) -> f64 {
    let u_c = u.clamp(0.0, 1.0);
    let k = thr_mdl_fac.clamp(0.0, 1.0);
    (k * u_c * u_c + (1.0 - k) * u_c).clamp(0.0, 1.0)
}

/// Exact PX4 `FunctionMotors::updateValues` inverse: normalized thrust `T_norm` in `[0, 1]` -> motor command `u` in `[0, 1]`.
#[inline]
pub fn px4_thrust_to_motor_cmd(thrust_norm: f64, thr_mdl_fac: f64) -> f64 {
    let t = thrust_norm.clamp(0.0, 1.0);
    let k = thr_mdl_fac.clamp(0.0, 1.0);
    if k <= 1e-6 {
        return t;
    }
    let b = 1.0 - k;
    let tmp1 = b / (2.0 * k);
    let tmp2 = (b * b) / (4.0 * k * k);
    (-tmp1 + (tmp2 + t / k).max(0.0).sqrt()).clamp(0.0, 1.0)
}

/// Analytical hover calibration result for any quadrotor/multirotor airframe.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct HoverCalibration {
    pub mass: f64,
    pub gravity: f64,
    pub num_rotors: usize,
    pub motor_constant: f64,
    pub idle_rot_velocity: f64,
    pub max_rot_velocity: f64,
    pub thr_mdl_fac: f64,
    pub voltage: f64,
    pub voltage_scale: f64,
    pub hover_rot_velocity: f64,
    pub hover_motor_cmd: f64,
    pub hover_thrust_norm: f64,
    pub max_specific_thrust: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThrustCurveMode {
    Quadratic,
    Blended,
    Linear,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ThrustMapperConfig {
    pub mass: f64,
    pub num_rotors: usize,
    pub motor_constant: f64,
    pub idle_rot_velocity: f64,
    pub max_rot_velocity: f64,
    pub gravity: f64,
    /// Motor throttle `u_hover` in `[0, 1]` at nominal voltage (alias for `hover_motor_cmd`).
    pub hover_throttle: f64,
    /// PX4 normalized hover thrust `T_hover = k * u_hover^2 + (1 - k) * u_hover` in `[0, 1]`.
    pub hover_thrust_norm: f64,
    pub curve_mode: ThrustCurveMode,
    pub idle_ratio: f64,
    pub thr_mdl_fac: f64,
    pub min_throttle: f64,
    pub max_throttle: f64,
    pub max_roll_rate_rad: f64,
    pub max_pitch_rate_rad: f64,
    pub max_yaw_rate_rad: f64,
    /// Nominal battery voltage for sag compensation (`<= 0.0` disables voltage compensation).
    pub nominal_voltage: f64,
}

impl ThrustMapperConfig {
    #[allow(clippy::too_many_arguments)]
    pub fn from_motor_params(
        mass: f64,
        motor_constant: f64,
        idle_rot_velocity: f64,
        max_rot_velocity: f64,
        max_roll_rate_deg: f64,
        max_pitch_rate_deg: f64,
        max_yaw_rate_deg: f64,
        nominal_voltage: f64,
    ) -> Self {
        Self::from_motor_params_full(
            mass,
            4,
            motor_constant,
            idle_rot_velocity,
            max_rot_velocity,
            DEFAULT_THR_MDL_FAC,
            max_roll_rate_deg,
            max_pitch_rate_deg,
            max_yaw_rate_deg,
            nominal_voltage,
            GRAVITY,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_motor_params_full(
        mass: f64,
        num_rotors: usize,
        motor_constant: f64,
        idle_rot_velocity: f64,
        max_rot_velocity: f64,
        thr_mdl_fac: f64,
        max_roll_rate_deg: f64,
        max_pitch_rate_deg: f64,
        max_yaw_rate_deg: f64,
        nominal_voltage: f64,
        gravity: f64,
    ) -> Self {
        let n = num_rotors.max(1);
        let hover_force_per_rotor = (mass * gravity) / (n as f64);
        let omega_hover = (hover_force_per_rotor / motor_constant.max(1e-12)).max(0.0).sqrt();
        let span = (max_rot_velocity - idle_rot_velocity).max(1e-6);
        let u_hover = ((omega_hover - idle_rot_velocity) / span).clamp(0.0, 1.0);
        let k = thr_mdl_fac.clamp(0.0, 1.0);
        let t_hover = motor_cmd_to_px4_thrust(u_hover, k);
        Self {
            mass,
            num_rotors: n,
            motor_constant,
            idle_rot_velocity,
            max_rot_velocity,
            gravity,
            hover_throttle: u_hover,
            hover_thrust_norm: t_hover,
            curve_mode: ThrustCurveMode::Quadratic,
            idle_ratio: idle_rot_velocity / span,
            thr_mdl_fac: k,
            min_throttle: 0.0,
            max_throttle: 1.0,
            max_roll_rate_rad: max_roll_rate_deg.to_radians(),
            max_pitch_rate_rad: max_pitch_rate_deg.to_radians(),
            max_yaw_rate_rad: max_yaw_rate_deg.to_radians(),
            nominal_voltage,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ThrustMapper {
    pub cfg: ThrustMapperConfig,
}

impl ThrustMapper {
    pub fn new(cfg: ThrustMapperConfig) -> Self {
        Self { cfg }
    }

    /// Voltage scale matching `Quad6DoF::voltage_scale()` (`1.0` when battery compensation is disabled).
    #[inline]
    pub fn voltage_scale(&self, voltage: f64) -> f64 {
        if self.cfg.nominal_voltage > 1.0 && voltage > 1.0 {
            (voltage / self.cfg.nominal_voltage).clamp(0.75, 1.15)
        } else {
            1.0
        }
    }

    /// Compute full analytical hover calibration at the given battery voltage (or nominal if `<= 0`).
    pub fn hover_calibration(&self, voltage: f64) -> HoverCalibration {
        let s_v = self.voltage_scale(voltage);
        let omega_hover = ((self.cfg.mass * self.cfg.gravity)
            / ((self.cfg.num_rotors as f64) * self.cfg.motor_constant.max(1e-12)))
            .max(0.0)
            .sqrt();
        let u_hover = self.specific_thrust_to_motor_cmd(self.cfg.gravity, voltage);
        let t_hover = self.motor_cmd_to_px4_thrust(u_hover);
        let max_omega = self.cfg.max_rot_velocity * s_v;
        let max_c = (self.cfg.num_rotors as f64) * self.cfg.motor_constant * max_omega * max_omega
            / self.cfg.mass.max(1e-9);
        HoverCalibration {
            mass: self.cfg.mass,
            gravity: self.cfg.gravity,
            num_rotors: self.cfg.num_rotors,
            motor_constant: self.cfg.motor_constant,
            idle_rot_velocity: self.cfg.idle_rot_velocity,
            max_rot_velocity: self.cfg.max_rot_velocity,
            thr_mdl_fac: self.cfg.thr_mdl_fac,
            voltage: if voltage > 1.0 { voltage } else { self.cfg.nominal_voltage },
            voltage_scale: s_v,
            hover_rot_velocity: omega_hover,
            hover_motor_cmd: u_hover,
            hover_thrust_norm: t_hover,
            max_specific_thrust: max_c,
        }
    }

    /// Layer 1 (c -> u): physical specific thrust `c` [m/s^2] -> motor command `u` in `[0, 1]`.
    #[inline]
    pub fn specific_thrust_to_motor_cmd(&self, c_mps2: f64, voltage: f64) -> f64 {
        let ratio = (c_mps2 / self.cfg.gravity).max(0.0);
        let h = self.cfg.hover_throttle;
        let s_v = self.voltage_scale(voltage);
        let u = match self.cfg.curve_mode {
            ThrustCurveMode::Linear => (h * ratio) / s_v,
            ThrustCurveMode::Blended => {
                let fac = self.cfg.thr_mdl_fac.clamp(0.0, 1.0);
                let hover_f = fac * h * h + (1.0 - fac) * h;
                let target_f = hover_f * ratio;
                let u_nom = if fac < 1e-6 {
                    target_f
                } else {
                    let disc = (1.0 - fac) * (1.0 - fac) + 4.0 * fac * target_f;
                    (-(1.0 - fac) + disc.max(0.0).sqrt()) / (2.0 * fac)
                };
                u_nom / s_v
            }
            ThrustCurveMode::Quadratic => {
                // Exact physical inverse of Quad6DoF:
                // omega_req = sqrt(m*c / (N*k_f)) = (omega_idle + u*(omega_max - omega_idle)) * s_V
                let alpha = self.cfg.idle_ratio.max(0.0);
                ((h + alpha) * ratio.sqrt()) / s_v - alpha
            }
        };
        u.clamp(self.cfg.min_throttle, self.cfg.max_throttle)
    }

    /// Layer 1 inverse (u -> c): motor command `u` in `[0, 1]` -> physical specific thrust `c` [m/s^2].
    #[inline]
    pub fn motor_cmd_to_specific_thrust(&self, motor_cmd: f64, voltage: f64) -> f64 {
        let u = motor_cmd.clamp(0.0, 1.0);
        let h = self.cfg.hover_throttle;
        let s_v = self.voltage_scale(voltage);
        let ratio = match self.cfg.curve_mode {
            ThrustCurveMode::Linear => (u * s_v) / h.max(1e-6),
            ThrustCurveMode::Blended => {
                let fac = self.cfg.thr_mdl_fac.clamp(0.0, 1.0);
                let ue = u * s_v;
                let hover_f = fac * h * h + (1.0 - fac) * h;
                let cur_f = fac * ue * ue + (1.0 - fac) * ue;
                cur_f / hover_f.max(1e-6)
            }
            ThrustCurveMode::Quadratic => {
                let alpha = self.cfg.idle_ratio.max(0.0);
                let base = ((u + alpha) * s_v) / (h + alpha).max(1e-6);
                base * base
            }
        };
        ratio.max(0.0) * self.cfg.gravity
    }

    /// Layer 2 (u -> T_norm): motor command `u` in `[0, 1]` -> PX4 normalized thrust `T_norm` in `[0, 1]`.
    #[inline]
    pub fn motor_cmd_to_px4_thrust(&self, motor_cmd: f64) -> f64 {
        motor_cmd_to_px4_thrust(motor_cmd, self.cfg.thr_mdl_fac)
    }

    /// Layer 2 inverse (T_norm -> u): PX4 normalized thrust `T_norm` in `[0, 1]` -> motor command `u` in `[0, 1]`.
    #[inline]
    pub fn px4_thrust_to_motor_cmd(&self, thrust_norm: f64) -> f64 {
        px4_thrust_to_motor_cmd(thrust_norm, self.cfg.thr_mdl_fac)
    }

    /// Composite (c -> T_norm): physical specific thrust `c` [m/s^2] -> PX4 MAVLink normalized thrust `T_norm` in `[0, 1]`.
    #[inline]
    pub fn specific_thrust_to_px4_thrust(&self, c_mps2: f64, voltage: f64) -> f64 {
        let u = self.specific_thrust_to_motor_cmd(c_mps2, voltage);
        self.motor_cmd_to_px4_thrust(u)
    }

    /// Composite inverse (T_norm -> c): PX4 MAVLink normalized thrust `T_norm` in `[0, 1]` -> physical specific thrust `c` [m/s^2].
    #[inline]
    pub fn px4_thrust_to_specific_thrust(&self, thrust_norm: f64, voltage: f64) -> f64 {
        let u = self.px4_thrust_to_motor_cmd(thrust_norm);
        self.motor_cmd_to_specific_thrust(u, voltage)
    }

    /// Backward-compatible alias for `specific_thrust_to_motor_cmd` (returns motor command `u` in `[0, 1]`).
    #[inline]
    pub fn specific_thrust_to_throttle(&self, c_mps2: f64, voltage: f64) -> f64 {
        self.specific_thrust_to_motor_cmd(c_mps2, voltage)
    }

    /// Backward-compatible alias for `motor_cmd_to_specific_thrust` (takes motor command `u` in `[0, 1]`).
    #[inline]
    pub fn throttle_to_specific_thrust(&self, throttle: f64, voltage: f64) -> f64 {
        self.motor_cmd_to_specific_thrust(throttle, voltage)
    }

    /// Map physical CTBR `[c (m/s^2), wx, wy, wz (rad/s)]` -> PX4 normalized `[-T_norm, wx, wy, wz]`.
    ///
    /// Note: FRD +Z points down, so upward collective thrust is `-T_norm` in `[-1, 0]`.
    /// To send over MAVLink `SET_ATTITUDE_TARGET.thrust`, negate the first element (`+T_norm`).
    pub fn map_ctbr_to_px4(&self, c_mps2: f64, wx: f64, wy: f64, wz: f64, voltage: f64) -> [f64; 4] {
        let t_norm = self.specific_thrust_to_px4_thrust(c_mps2, voltage);
        [
            -t_norm,
            wx.clamp(-self.cfg.max_roll_rate_rad, self.cfg.max_roll_rate_rad),
            wy.clamp(-self.cfg.max_pitch_rate_rad, self.cfg.max_pitch_rate_rad),
            wz.clamp(-self.cfg.max_yaw_rate_rad, self.cfg.max_yaw_rate_rad),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::airframes::AirframeSpec;

    #[test]
    fn test_x500_and_iris_exact_hover_calibration() {
        let x500 = AirframeSpec::x500();
        let cal_x = x500.hover_calibration(None);
        assert!((cal_x.hover_rot_velocity - 769.4324).abs() < 1e-3);
        assert!((cal_x.hover_motor_cmd - 0.728744).abs() < 1e-5);
        assert!((cal_x.hover_thrust_norm - 0.531068).abs() < 1e-5);

        let iris = AirframeSpec::iris();
        let cal_i = iris.hover_calibration(None);
        assert!((cal_i.hover_rot_velocity - 802.7460).abs() < 1e-3);
        assert!((cal_i.hover_motor_cmd - 0.702746).abs() < 1e-5);
        assert!((cal_i.hover_thrust_norm - 0.493852).abs() < 1e-5);
    }

    #[test]
    fn test_three_layer_invertibility_and_voltage_compensation() {
        let mut x500 = AirframeSpec::x500();
        x500.battery.enabled = true;
        for k in [0.0, 0.5, 1.0] {
            x500.thr_mdl_fac = k;
            let mapper = ThrustMapper::new(x500.make_thrust_mapper_config());
            for v in [14.8, 14.0, 16.0] {
                for c in [4.0, GRAVITY, 13.5] {
                    let t_norm = mapper.specific_thrust_to_px4_thrust(c, v);
                    let u = mapper.px4_thrust_to_motor_cmd(t_norm);
                    let c_back = mapper.px4_thrust_to_specific_thrust(t_norm, v);
                    assert!((c_back - c).abs() < 1e-6, "k={k} v={v} c={c} -> {c_back}");
                    let u_direct = mapper.specific_thrust_to_motor_cmd(c, v);
                    assert!((u - u_direct).abs() < 1e-9);
                }
            }
        }
    }
}
