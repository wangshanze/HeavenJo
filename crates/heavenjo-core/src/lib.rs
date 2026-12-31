//! HeavenJo Core — Native Rust PX4-calibrated 6-DoF quadrotor physics, SoftPX4 controller, and MAVLink/SITL stack.

pub mod airframes;
pub mod domain_rand;
pub mod frames;
pub mod mavlink;
pub mod quad_6dof;
pub mod sensors;
pub mod soft_px4;
pub mod thrust_mapper;
pub mod vec_env;

pub use airframes::{AirframeSpec, BatteryConfig, PX4Gains, RotorSpec, BUILTIN_AIRFRAME_NAMES, MAX_ROTORS};
pub use domain_rand::{DomainRandConfig, SampledDomainParams};
pub use frames::{Quat, Vec3, GRAVITY};
pub use mavlink::{
    FlightFsm, OwnedWslPx4Process, PX4HilBridge, PX4InstanceConfig, VirtualPX4Server,
};
pub use quad_6dof::{CrashConfig, Quad6DoF, QuadState};
pub use sensors::{sample_sensors, SensorConfig, SensorMeasurement, SimRng};
pub use soft_px4::{ControlMode, PX4ControlAllocator, SoftPX4Controller};
pub use thrust_mapper::{
    motor_cmd_to_px4_thrust, px4_thrust_to_motor_cmd, HoverCalibration, ThrustCurveMode,
    ThrustMapper, ThrustMapperConfig, DEFAULT_THR_MDL_FAC,
};
pub use vec_env::{
    cpu_parallel_threads, BatchQuadSim, EnvSlot, FLAG_ACCEL_SAT, FLAG_ARMED, FLAG_CRASHED,
    FLAG_GYRO_SAT, FLAG_ON_GROUND,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_all_builtin_airframes_hover_flight_and_calibration() {
        for &name in AirframeSpec::list_builtin() {
            let spec = AirframeSpec::from_name(name).unwrap();
            let n_rot = spec.num_rotors();
            let mut quad = Quad6DoF::new(spec.clone());
            let mut ctrl = SoftPX4Controller::new(&spec);

            // 1. Exact hover equilibrium over 2.0s (500 RK4 steps)
            quad.reset([0.0, 0.0, -2.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
            let u_hov = [spec.hover_throttle(); MAX_ROTORS];
            for _ in 0..500 {
                quad.step(&u_hov[..n_rot], 0.004);
            }
            let drift = frames::v3_norm(frames::v3_sub(quad.state.pos_ned, [0.0, 0.0, -2.0]));
            assert!(drift < 1e-6, "{name} hover drift too high: {drift}");

            // 2. Ground takeoff -> [2.0, -1.0, -2.0], yaw=45 deg in 12.0s (allows high-drag airframes like px4vision to settle)
            quad.reset([0.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, true);
            ctrl.reset(0.0);
            let act = [2.0, -1.0, -2.0, 45.0_f64.to_radians(), 0.0];
            for _ in 0..3000 {
                let u = ctrl.compute_motor_commands(&quad.state, &act, ControlMode::Position, 0.004);
                quad.step(&u[..n_rot], 0.004);
            }
            let pos_err = frames::v3_norm(frames::v3_sub(quad.state.pos_ned, [2.0, -1.0, -2.0]));
            assert!(pos_err < 0.05, "{name} takeoff waypoint error too large: {pos_err}");

            // 3. Unified CTBR vs CTBR_NORM vs ATTITUDE vs MOTOR exact hover equivalence (10.0s!)
            let cal = spec.hover_calibration(None);
            let motor_act = [cal.hover_motor_cmd; MAX_ROTORS];
            for (label, mode, act_slice) in [
                ("CTBR", ControlMode::Ctbr, &[GRAVITY, 0.0, 0.0, 0.0, 0.0][..]),
                ("CTBR_NORM", ControlMode::CtbrNorm, &[cal.hover_thrust_norm, 0.0, 0.0, 0.0, 0.0][..]),
                ("ATTITUDE", ControlMode::Attitude, &[cal.hover_thrust_norm, 0.0, 0.0, 0.0, f64::NAN][..]),
                ("MOTOR", ControlMode::Motor, &motor_act[..n_rot]),
            ] {
                quad.reset([0.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
                ctrl.reset(0.0);
                for _ in 0..2500 {
                    let u = ctrl.compute_motor_commands(&quad.state, act_slice, mode, 0.004);
                    quad.step(&u[..n_rot], 0.004);
                }
                let z_drift = (quad.state.pos_ned[2] - (-1.5)).abs();
                assert!(z_drift < 1e-5, "{name} {label} 10s hover drift too large: {z_drift}");
            }
        }
    }

    #[test]
    fn test_made_in_heaven_speed_benchmark() {
        let spec = AirframeSpec::x500();
        let mut quad = Quad6DoF::new(spec.clone());
        let mut ctrl = SoftPX4Controller::new(&spec);
        quad.reset([0.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
        let n = 50_000;
        let t0 = Instant::now();
        for _ in 0..n {
            let u = ctrl.compute_motor_commands(&quad.state, &[2.0, 0.0, 0.0, 0.0, 0.0], ControlMode::Velocity, 0.004);
            quad.step(&u, 0.004);
        }
        let dt = t0.elapsed().as_secs_f64();
        let steps_per_sec = (n as f64) / dt;
        let rtf = (n as f64 * 0.004) / dt;
        eprintln!("[Rust Single-Core] {steps_per_sec:.0} RK4+SoftPX4 steps/s ({rtf:.1}x real-time)");
        assert!(rtf > 100.0, "Expected >100x real-time in Rust, got {rtf:.1}x");
    }

    #[test]
    fn test_touchdown_imu_impulse_conservation() {
        for &name in AirframeSpec::list_builtin() {
            let spec = AirframeSpec::from_name(name).unwrap();
            let mut quad = Quad6DoF::new(spec.clone());
            // Start 0.05m above ground descending at +0.65 m/s (typical PX4 landing speed)
            let z0 = -spec.landing_gear_height - 0.05;
            quad.reset([0.0, 0.0, z0], [0.0, 0.0, 0.65], [1.0, 0.0, 0.0, 0.0], false, false);
            let dt = 0.004;
            let mut dv_imu_z = 0.0;
            let mut peak_imu_g = 0.0_f64;
            for _ in 0..250 {
                let st = quad.step(&[0.0; MAX_ROTORS], dt);
                dv_imu_z += (st.imu_accel_frd[2] + GRAVITY) * dt;
                peak_imu_g = peak_imu_g.max(st.imu_accel_frd[2].abs() / GRAVITY);
            }
            // Exact momentum conservation: integral of (imu_z + g) dt == v_final - v_init == -0.65 m/s
            assert!(
                (dv_imu_z - (-0.65)).abs() < 1e-3,
                "{name} touchdown IMU impulse mismatch: dv={dv_imu_z} vs -0.65"
            );
            // Peak specific force must stay strictly below PX4 16g accel range
            assert!(peak_imu_g < 15.0, "{name} touchdown peak IMU exceeded 15g: {peak_imu_g:.2}g");
            // Resting altitude must equal -landing_gear_height within 1 mm
            assert!(
                (quad.state.pos_ned[2] - (-spec.landing_gear_height)).abs() < 1e-3,
                "{name} resting z={} vs {}",
                quad.state.pos_ned[2],
                -spec.landing_gear_height
            );
            assert!(quad.state.on_ground);
            assert!(!quad.state.crashed, "{name} normal 0.65 m/s touchdown should NOT flag crash");
        }
    }

    #[test]
    fn test_extreme_ground_contact_freefall_tilted_horizontal_and_timesteps() {
        for &name in AirframeSpec::list_builtin() {
            let spec = AirframeSpec::from_name(name).unwrap();

            // 1. 0.5m and 2.0m motor-off free-fall: true IMU unclipped (>16g), sensor IMU clipped at ±16g, crash flagged
            for drop_h in [0.5_f64, 2.0_f64] {
                let mut quad = Quad6DoF::new(spec.clone());
                let z0 = -spec.landing_gear_height - drop_h;
                quad.reset([0.0, 0.0, z0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
                let mut rng = SimRng::from_seed(42);
                let scfg = SensorConfig::default();
                let mut peak_true_g = 0.0_f64;
                let mut peak_meas_g = 0.0_f64;
                let mut saw_sat = false;
                for _ in 0..500 {
                    let st = quad.step(&[0.0; MAX_ROTORS], 0.004);
                    assert!(st.pos_ned.iter().all(|v| v.is_finite()));
                    assert!(st.vel_ned.iter().all(|v| v.is_finite()));
                    assert!(st.imu_accel_frd.iter().all(|v| v.is_finite()));
                    let meas = sample_sensors(&st, &scfg, &mut rng);
                    peak_true_g = peak_true_g.max(frames::v3_norm(st.imu_accel_frd) / GRAVITY);
                    peak_meas_g = peak_meas_g.max(frames::v3_norm(meas.accel_frd) / GRAVITY);
                    saw_sat |= meas.accel_saturated;
                }
                assert!(quad.state.crashed, "{name} {drop_h}m free-fall must flag crash");
                assert!(quad.state.last_impact_speed_mps > 2.8, "{name} {drop_h}m impact speed too low");
                assert!(peak_true_g > 16.0, "{name} {drop_h}m true physical peak should not be clipped: {peak_true_g:.2}g");
                assert!(saw_sat, "{name} {drop_h}m sensor model should flag accel saturation");
                assert!(peak_meas_g <= 16.01, "{name} {drop_h}m sensor accel exceeded 16g clip: {peak_meas_g:.2}g");
                assert!(quad.state.vel_ned[2].abs() < 0.05, "{name} {drop_h}m failed to settle after crash");
            }

            // 2. Tilted touchdown (25 deg roll, 15 deg pitch) with horizontal skid velocity (3.5 m/s)
            {
                let mut quad = Quad6DoF::new(spec.clone());
                let q0 = frames::euler_to_quat(25.0_f64.to_radians(), 15.0_f64.to_radians(), 0.0);
                quad.reset([0.0, 0.0, -0.35], [3.5, -1.5, 1.2], q0, false, false);
                for _ in 0..750 {
                    let st = quad.step(&[0.0; MAX_ROTORS], 0.004);
                    assert!(st.pos_ned.iter().all(|v| v.is_finite()));
                    assert!(st.vel_ned.iter().all(|v| v.is_finite()));
                    assert!(st.omega_frd.iter().all(|v| v.is_finite()));
                }
                assert!(quad.state.on_ground, "{name} tilted skid landing failed to settle on ground");
                assert!(frames::v3_norm(quad.state.vel_ned) < 0.15, "{name} horizontal friction failed to stop skid");
            }

            // 3. Multi-timestep numerical stability (200 Hz, 250 Hz, 500 Hz, 1000 Hz)
            for dt in [0.005_f64, 0.004, 0.002, 0.001] {
                let mut quad = Quad6DoF::new(spec.clone());
                let z0 = -spec.landing_gear_height - 0.5;
                quad.reset([0.0, 0.0, z0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], false, false);
                let n_steps = (1.5 / dt).round() as usize;
                for _ in 0..n_steps {
                    let st = quad.step(&[0.0; MAX_ROTORS], dt);
                    assert!(st.pos_ned.iter().all(|v| v.is_finite()));
                    assert!(st.vel_ned.iter().all(|v| v.is_finite()));
                }
                assert!(quad.state.on_ground);
                assert!(frames::v3_norm(quad.state.vel_ned) < 0.1);
            }
        }
    }

    #[test]
    fn test_domain_randomization_and_controller_exposure_toggle() {
        let spec = AirframeSpec::x500();
        let scfg = SensorConfig { enabled: true, ..SensorConfig::default() };
        let mut cfg = DomainRandConfig {
            enabled: true,
            mass_scale_range: [0.85, 1.15],
            inertia_scale_range: [0.85, 1.15],
            motor_constant_scale_range: [0.9, 1.1],
            motor_tau_scale_range: [0.8, 1.2],
            drag_scale_range: [0.5, 1.5],
            wind_ned_min: [-2.0, -2.0, -0.5],
            wind_ned_max: [2.0, 2.0, 0.5],
            battery_soc_range: [0.5, 1.0],
            enable_battery_sag: Some(true),
            sensor_noise_scale_range: [0.5, 1.5],
            action_delay_steps_range: [0, 2],
            obs_delay_steps_range: [0, 2],
            expose_randomized_params_to_controller: false,
        };
        let mut rng = SimRng::from_seed(12345);
        let p_hidden = cfg.sample(&spec, &scfg, &mut rng);
        assert!((p_hidden.plant_spec.mass - spec.mass).abs() > 1e-6);
        assert!((p_hidden.controller_spec.mass - spec.mass).abs() < 1e-12);
        assert!((p_hidden.plant_spec.hover_thrust_norm() - spec.hover_thrust_norm()).abs() > 1e-4);

        cfg.expose_randomized_params_to_controller = true;
        let p_exposed = cfg.sample(&spec, &scfg, &mut rng);
        assert!((p_exposed.controller_spec.mass - p_exposed.plant_spec.mass).abs() < 1e-12);
        assert!((p_exposed.controller_spec.hover_thrust_norm() - p_exposed.plant_spec.hover_thrust_norm()).abs() < 1e-12);
    }
}
