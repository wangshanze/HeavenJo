//! Unified Domain Randomization for Sim-to-Real RL & World Models.
//!
//! Randomizes physical plant parameters per environment using deterministic per-env RNGs,
//! recomputes all derived physical/calibration quantities cleanly, and lets callers choose
//! whether randomized true parameters are exposed to the flight controller (oracle) or
//! hidden from it (realistic Sim-to-Real mismatch).

use serde::{Deserialize, Serialize};

use crate::airframes::AirframeSpec;
use crate::frames::Vec3;
use crate::sensors::{SensorConfig, SimRng};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainRandConfig {
    pub enabled: bool,
    pub mass_scale_range: [f64; 2],
    pub inertia_scale_range: [f64; 2],
    pub motor_constant_scale_range: [f64; 2],
    pub motor_tau_scale_range: [f64; 2],
    pub drag_scale_range: [f64; 2],
    pub wind_ned_min: Vec3,
    pub wind_ned_max: Vec3,
    pub battery_soc_range: [f64; 2],
    pub enable_battery_sag: Option<bool>,
    pub sensor_noise_scale_range: [f64; 2],
    pub action_delay_steps_range: [usize; 2],
    pub obs_delay_steps_range: [usize; 2],
    /// If `false` (default), SoftPX4 keeps nominal airframe parameters while the physical plant uses
    /// randomized parameters (realistic Sim-to-Real mismatch). If `true`, controller updates too.
    pub expose_randomized_params_to_controller: bool,
}

impl Default for DomainRandConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            mass_scale_range: [1.0, 1.0],
            inertia_scale_range: [1.0, 1.0],
            motor_constant_scale_range: [1.0, 1.0],
            motor_tau_scale_range: [1.0, 1.0],
            drag_scale_range: [1.0, 1.0],
            wind_ned_min: [0.0, 0.0, 0.0],
            wind_ned_max: [0.0, 0.0, 0.0],
            battery_soc_range: [1.0, 1.0],
            enable_battery_sag: None,
            sensor_noise_scale_range: [1.0, 1.0],
            action_delay_steps_range: [0, 0],
            obs_delay_steps_range: [0, 0],
            expose_randomized_params_to_controller: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SampledDomainParams {
    pub plant_spec: AirframeSpec,
    pub controller_spec: AirframeSpec,
    pub wind_ned: Vec3,
    pub initial_battery_soc: f64,
    pub sensor_cfg: SensorConfig,
    pub action_delay_steps: usize,
    pub obs_delay_steps: usize,
    pub mass_scale: f64,
    pub inertia_scale: f64,
    pub motor_constant_scale: f64,
    pub motor_tau_scale: f64,
    pub drag_scale: f64,
    pub sensor_noise_scale: f64,
}

impl DomainRandConfig {
    pub fn sample(
        &self,
        nominal_spec: &AirframeSpec,
        base_sensor_cfg: &SensorConfig,
        rng: &mut SimRng,
    ) -> SampledDomainParams {
        if !self.enabled {
            return SampledDomainParams {
                plant_spec: nominal_spec.clone(),
                controller_spec: nominal_spec.clone(),
                wind_ned: [0.0; 3],
                initial_battery_soc: 1.0,
                sensor_cfg: *base_sensor_cfg,
                action_delay_steps: 0,
                obs_delay_steps: 0,
                mass_scale: 1.0,
                inertia_scale: 1.0,
                motor_constant_scale: 1.0,
                motor_tau_scale: 1.0,
                drag_scale: 1.0,
                sensor_noise_scale: 1.0,
            };
        }

        let mass_scale = rng.uniform(self.mass_scale_range[0], self.mass_scale_range[1]).max(0.2);
        let inertia_scale = rng.uniform(self.inertia_scale_range[0], self.inertia_scale_range[1]).max(0.2);
        let motor_k_scale = rng
            .uniform(self.motor_constant_scale_range[0], self.motor_constant_scale_range[1])
            .max(0.2);
        let motor_tau_scale = rng
            .uniform(self.motor_tau_scale_range[0], self.motor_tau_scale_range[1])
            .max(0.1);
        let drag_scale = rng.uniform(self.drag_scale_range[0], self.drag_scale_range[1]).max(0.0);
        let sensor_noise_scale = rng
            .uniform(self.sensor_noise_scale_range[0], self.sensor_noise_scale_range[1])
            .max(0.0);
        let initial_battery_soc = rng
            .uniform(self.battery_soc_range[0], self.battery_soc_range[1])
            .clamp(0.05, 1.0);

        let wind_ned = [
            rng.uniform(self.wind_ned_min[0], self.wind_ned_max[0]),
            rng.uniform(self.wind_ned_min[1], self.wind_ned_max[1]),
            rng.uniform(self.wind_ned_min[2], self.wind_ned_max[2]),
        ];
        let action_delay_steps = rng.uniform_usize(self.action_delay_steps_range[0], self.action_delay_steps_range[1]);
        let obs_delay_steps = rng.uniform_usize(self.obs_delay_steps_range[0], self.obs_delay_steps_range[1]);

        let mut plant = nominal_spec.clone();
        plant.mass *= mass_scale;
        for j in 0..3 {
            plant.inertia_diag[j] *= inertia_scale;
            plant.inertia_offdiag[j] *= inertia_scale;
            plant.linear_drag_coeff[j] *= drag_scale;
            plant.quad_drag_coeff[j] *= drag_scale;
        }
        plant.motor_constant *= motor_k_scale;
        plant.rotor_drag_coeff *= drag_scale;
        plant.time_constant_up *= motor_tau_scale;
        plant.time_constant_down *= motor_tau_scale;
        if let Some(en) = self.enable_battery_sag {
            plant.battery.enabled = en;
        }

        let ctrl_spec = if self.expose_randomized_params_to_controller {
            plant.clone()
        } else {
            nominal_spec.clone()
        };

        SampledDomainParams {
            plant_spec: plant,
            controller_spec: ctrl_spec,
            wind_ned,
            initial_battery_soc,
            sensor_cfg: base_sensor_cfg.scaled_noise(sensor_noise_scale),
            action_delay_steps,
            obs_delay_steps,
            mass_scale,
            inertia_scale,
            motor_constant_scale: motor_k_scale,
            motor_tau_scale,
            drag_scale,
            sensor_noise_scale,
        }
    }
}
