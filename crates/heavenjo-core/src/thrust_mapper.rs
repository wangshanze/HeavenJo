//! Bidirectional specific-thrust <-> PX4 normalized throttle mapper with battery sag compensation.

use crate::frames::GRAVITY;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThrustCurveMode {
    Quadratic,
    Blended,
    Linear,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ThrustMapperConfig {
    pub hover_throttle: f64,
    pub curve_mode: ThrustCurveMode,
    pub idle_ratio: f64,
    pub thr_mdl_fac: f64,
    pub min_throttle: f64,
    pub max_throttle: f64,
    pub max_roll_rate_rad: f64,
    pub max_pitch_rate_rad: f64,
    pub max_yaw_rate_rad: f64,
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
        let hover_force_per_rotor = (mass * GRAVITY) / 4.0;
        let omega_hover = (hover_force_per_rotor / motor_constant).max(0.0).sqrt();
        let span = (max_rot_velocity - idle_rot_velocity).max(1e-6);
        let u_hover = ((omega_hover - idle_rot_velocity) / span).clamp(0.05, 0.95);
        Self {
            hover_throttle: u_hover,
            curve_mode: ThrustCurveMode::Quadratic,
            idle_ratio: idle_rot_velocity / span,
            thr_mdl_fac: 0.0,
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

    pub fn specific_thrust_to_throttle(&self, c_mps2: f64, voltage: f64) -> f64 {
        let ratio = (c_mps2 / GRAVITY).max(0.0);
        let h = self.cfg.hover_throttle;
        let mut thr = match self.cfg.curve_mode {
            ThrustCurveMode::Linear => h * ratio,
            ThrustCurveMode::Blended => {
                let fac = self.cfg.thr_mdl_fac.clamp(0.0, 1.0);
                let hover_f = fac * h * h + (1.0 - fac) * h;
                let target_f = hover_f * ratio;
                if fac < 1e-6 {
                    target_f
                } else {
                    let disc = (1.0 - fac) * (1.0 - fac) + 4.0 * fac * target_f;
                    (-(1.0 - fac) + disc.max(0.0).sqrt()) / (2.0 * fac)
                }
            }
            ThrustCurveMode::Quadratic => {
                let alpha = self.cfg.idle_ratio.max(0.0);
                (h + alpha) * ratio.sqrt() - alpha
            }
        };

        if self.cfg.nominal_voltage > 1.0 && voltage > 1.0 {
            let v_scale = (self.cfg.nominal_voltage / voltage).clamp(0.85, 1.25);
            if self.cfg.curve_mode == ThrustCurveMode::Quadratic {
                let alpha = self.cfg.idle_ratio.max(0.0);
                thr = (thr + alpha) * v_scale - alpha;
            } else {
                thr *= v_scale;
            }
        }
        thr.clamp(self.cfg.min_throttle, self.cfg.max_throttle)
    }

    pub fn throttle_to_specific_thrust(&self, throttle: f64, voltage: f64) -> f64 {
        let u = throttle.clamp(0.0, 1.0);
        let h = self.cfg.hover_throttle;
        let v_factor = if self.cfg.nominal_voltage > 1.0 && voltage > 1.0 {
            (voltage / self.cfg.nominal_voltage).clamp(0.80, 1.18)
        } else {
            1.0
        };

        let ratio = match self.cfg.curve_mode {
            ThrustCurveMode::Linear => (u * v_factor) / h.max(1e-6),
            ThrustCurveMode::Blended => {
                let fac = self.cfg.thr_mdl_fac.clamp(0.0, 1.0);
                let ue = u * v_factor;
                let hover_f = fac * h * h + (1.0 - fac) * h;
                let cur_f = fac * ue * ue + (1.0 - fac) * ue;
                cur_f / hover_f.max(1e-6)
            }
            ThrustCurveMode::Quadratic => {
                let alpha = self.cfg.idle_ratio.max(0.0);
                let base = ((u + alpha) * v_factor) / (h + alpha).max(1e-6);
                base * base
            }
        };
        ratio.max(0.0) * GRAVITY
    }

    pub fn map_ctbr_to_px4(&self, c_mps2: f64, wx: f64, wy: f64, wz: f64, voltage: f64) -> [f64; 4] {
        let thr = self.specific_thrust_to_throttle(c_mps2, voltage);
        [
            -thr,
            wx.clamp(-self.cfg.max_roll_rate_rad, self.cfg.max_roll_rate_rad),
            wy.clamp(-self.cfg.max_pitch_rate_rad, self.cfg.max_pitch_rate_rad),
            wz.clamp(-self.cfg.max_yaw_rate_rad, self.cfg.max_yaw_rate_rad),
        ]
    }
}
