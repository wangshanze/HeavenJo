//! Deterministic fast RNG & hardware-realistic IMU / Mag / Baro / Odom sensor simulation.
//!
//! Strictly separates **physical ground truth** (`QuadState`) from **simulated sensor
//! measurements** (`SensorMeasurement`): sensor noise, biases, and hardware range clipping
//! (e.g. ±16g accelerometer, ±2000 deg/s gyroscope) NEVER alter rigid-body dynamics truth.

use serde::{Deserialize, Serialize};

use crate::frames::{
    euler_to_quat, mat3_t_mul_v3, normalize_quat, quat_multiply, quat_to_rotmat, Quat, Vec3,
    GRAVITY,
};
use crate::quad_6dof::QuadState;

pub const DEFAULT_HOME_ALT_M: f64 = 488.0;
pub const MAG_FIELD_NED_GAUSS: Vec3 = [0.215, 0.010, 0.430];

/// Fast, deterministic, zero-dependency xorshift64* PRNG for per-env RL reproducibility.
#[derive(Debug, Clone, Copy)]
pub struct SimRng {
    state: u64,
    spare_normal: Option<f64>,
}

impl SimRng {
    pub fn from_seed(seed: u64) -> Self {
        // SplitMix64 avalanche so adjacent seeds (0, 1, 2, ...) decorrelate completely
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        let state = (z ^ (z >> 31)).max(1);
        Self {
            state,
            spare_normal: None,
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Uniform in `[low, high]`.
    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        if high <= low {
            low
        } else {
            low + (high - low) * self.next_f64()
        }
    }

    /// Uniform integer in `[low, high]` inclusive.
    #[inline]
    pub fn uniform_usize(&mut self, low: usize, high: usize) -> usize {
        if high <= low {
            low
        } else {
            let span = (high - low + 1) as u64;
            low + (self.next_u64() % span) as usize
        }
    }

    /// Standard Gaussian N(0, 1) via Box-Muller transform.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Hardware-realistic IMU / Mag / Baro / Odometry sensor configuration.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SensorConfig {
    pub enabled: bool,
    pub clip_imu: bool,
    /// Full-scale accelerometer range [m/s^2] (default: +/-16 g = 156.9064 m/s^2, matching Pixhawk ICM-20689/BMI088).
    pub accel_range_mps2: f64,
    /// Full-scale gyroscope range [rad/s] (default: +/-2000 deg/s = 34.9066 rad/s).
    pub gyro_range_rad_s: f64,
    pub accel_noise_std: f64,
    pub gyro_noise_std: f64,
    pub mag_noise_std: f64,
    pub baro_noise_std: f64,
    pub pos_noise_std: f64,
    pub vel_noise_std: f64,
    pub att_noise_rad: f64,
    pub accel_bias_frd: Vec3,
    pub gyro_bias_frd: Vec3,
}

impl Default for SensorConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            clip_imu: true,
            accel_range_mps2: 16.0 * GRAVITY,
            gyro_range_rad_s: 2000.0_f64.to_radians(),
            accel_noise_std: 0.02,
            gyro_noise_std: 0.002,
            mag_noise_std: 0.002,
            baro_noise_std: 0.015,
            pos_noise_std: 0.005,
            vel_noise_std: 0.01,
            att_noise_rad: 0.002,
            accel_bias_frd: [0.0; 3],
            gyro_bias_frd: [0.0; 3],
        }
    }
}

impl SensorConfig {
    /// Realistic PX4 SITL HIL_SENSOR noise profile (prevents EKF2 stuck-sensor rejection while keeping low noise).
    pub fn px4_hil_default() -> Self {
        Self {
            enabled: true,
            clip_imu: true,
            accel_range_mps2: 16.0 * GRAVITY,
            gyro_range_rad_s: 2000.0_f64.to_radians(),
            accel_noise_std: 0.01,
            gyro_noise_std: 0.0005,
            mag_noise_std: 0.001,
            baro_noise_std: 0.01,
            pos_noise_std: 0.0,
            vel_noise_std: 0.0,
            att_noise_rad: 0.0,
            accel_bias_frd: [0.0; 3],
            gyro_bias_frd: [0.0; 3],
        }
    }

    pub fn scaled_noise(&self, scale: f64) -> Self {
        let s = scale.max(0.0);
        let mut c = *self;
        c.accel_noise_std *= s;
        c.gyro_noise_std *= s;
        c.mag_noise_std *= s;
        c.baro_noise_std *= s;
        c.pos_noise_std *= s;
        c.vel_noise_std *= s;
        c.att_noise_rad *= s;
        c
    }
}

/// Output of sensor simulation for one physics tick (strictly distinct from `QuadState` truth).
#[derive(Debug, Clone, Copy)]
pub struct SensorMeasurement {
    pub accel_frd: Vec3,
    pub gyro_frd: Vec3,
    pub mag_frd: Vec3,
    pub baro_pressure_hpa: f64,
    pub baro_alt_msl_m: f64,
    pub pos_ned: Vec3,
    pub vel_ned: Vec3,
    pub quat_frd_to_ned: Quat,
    pub accel_saturated: bool,
    pub gyro_saturated: bool,
}

impl SensorMeasurement {
    pub fn state_13d(&self) -> [f64; 13] {
        [
            self.pos_ned[0], self.pos_ned[1], self.pos_ned[2],
            self.quat_frd_to_ned[0], self.quat_frd_to_ned[1], self.quat_frd_to_ned[2], self.quat_frd_to_ned[3],
            self.vel_ned[0], self.vel_ned[1], self.vel_ned[2],
            self.gyro_frd[0], self.gyro_frd[1], self.gyro_frd[2],
        ]
    }
}

#[inline]
fn clip_axis(val: f64, limit: f64) -> (f64, bool) {
    if limit <= 0.0 {
        return (val, false);
    }
    if val > limit {
        (limit, true)
    } else if val < -limit {
        (-limit, true)
    } else {
        (val, false)
    }
}

/// Sample noisy + range-saturated sensors from physical ground-truth `QuadState`.
/// NEVER mutates `QuadState`!
pub fn sample_sensors(state: &QuadState, cfg: &SensorConfig, rng: &mut SimRng) -> SensorMeasurement {
    let r = quat_to_rotmat(state.quat_frd_to_ned);
    let mag_true = mat3_t_mul_v3(&r, MAG_FIELD_NED_GAUSS);
    let alt_msl = DEFAULT_HOME_ALT_M - state.pos_ned[2];
    let pressure_true = 1013.25 * (1.0 - 2.25577e-5 * alt_msl).powf(5.25588);

    let mut accel = [
        state.imu_accel_frd[0] + cfg.accel_bias_frd[0],
        state.imu_accel_frd[1] + cfg.accel_bias_frd[1],
        state.imu_accel_frd[2] + cfg.accel_bias_frd[2],
    ];
    let mut gyro = [
        state.omega_frd[0] + cfg.gyro_bias_frd[0],
        state.omega_frd[1] + cfg.gyro_bias_frd[1],
        state.omega_frd[2] + cfg.gyro_bias_frd[2],
    ];
    let mut mag = mag_true;
    let mut pressure = pressure_true;
    let mut pos = state.pos_ned;
    let mut vel = state.vel_ned;
    let mut quat = state.quat_frd_to_ned;

    if cfg.enabled {
        if cfg.accel_noise_std > 0.0 {
            for a in &mut accel {
                *a += rng.normal() * cfg.accel_noise_std;
            }
        }
        if cfg.gyro_noise_std > 0.0 {
            for g in &mut gyro {
                *g += rng.normal() * cfg.gyro_noise_std;
            }
        }
        if cfg.mag_noise_std > 0.0 {
            for m in &mut mag {
                *m += rng.normal() * cfg.mag_noise_std;
            }
        }
        if cfg.baro_noise_std > 0.0 {
            pressure += rng.normal() * cfg.baro_noise_std;
        }
        if cfg.pos_noise_std > 0.0 {
            for p in &mut pos {
                *p += rng.normal() * cfg.pos_noise_std;
            }
        }
        if cfg.vel_noise_std > 0.0 {
            for v in &mut vel {
                *v += rng.normal() * cfg.vel_noise_std;
            }
        }
        if cfg.att_noise_rad > 0.0 {
            let dq = euler_to_quat(
                rng.normal() * cfg.att_noise_rad,
                rng.normal() * cfg.att_noise_rad,
                rng.normal() * cfg.att_noise_rad,
            );
            quat = normalize_quat(quat_multiply(quat, dq));
        }
    }

    let mut accel_sat = false;
    let mut gyro_sat = false;
    if cfg.clip_imu {
        for a in &mut accel {
            let (v, sat) = clip_axis(*a, cfg.accel_range_mps2);
            *a = v;
            accel_sat |= sat;
        }
        for g in &mut gyro {
            let (v, sat) = clip_axis(*g, cfg.gyro_range_rad_s);
            *g = v;
            gyro_sat |= sat;
        }
    }

    SensorMeasurement {
        accel_frd: accel,
        gyro_frd: gyro,
        mag_frd: mag,
        baro_pressure_hpa: pressure,
        baro_alt_msl_m: alt_msl,
        pos_ned: pos,
        vel_ned: vel,
        quat_frd_to_ned: quat,
        accel_saturated: accel_sat,
        gyro_saturated: gyro_sat,
    }
}
