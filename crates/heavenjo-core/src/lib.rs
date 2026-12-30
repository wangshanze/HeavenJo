//! HeavenJo Core — Native Rust PX4-calibrated 6-DoF quadrotor physics, SoftPX4 controller, and MAVLink/SITL stack.

pub mod airframes;
pub mod frames;
pub mod mavlink;
pub mod quad_6dof;
pub mod soft_px4;
pub mod thrust_mapper;
pub mod vec_env;

pub use airframes::{AirframeSpec, BatteryConfig, PX4Gains, RotorSpec};
pub use frames::{Quat, Vec3, GRAVITY};
pub use mavlink::{FlightFsm, PX4HilBridge, VirtualPX4Server};
pub use quad_6dof::{Quad6DoF, QuadState};
pub use soft_px4::{ControlMode, PX4ControlAllocator, SoftPX4Controller};
pub use thrust_mapper::{
    motor_cmd_to_px4_thrust, px4_thrust_to_motor_cmd, HoverCalibration, ThrustCurveMode,
    ThrustMapper, ThrustMapperConfig, DEFAULT_THR_MDL_FAC,
};
pub use vec_env::BatchQuadSim;

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn test_x500_and_iris_hover_and_calibration() {
        for name in ["x500", "iris"] {
            let spec = AirframeSpec::from_name(name).unwrap();
            let mut quad = Quad6DoF::new(spec.clone());
            let mut ctrl = SoftPX4Controller::new(&spec);

            // 1. Exact hover equilibrium over 2.0s (500 RK4 steps)
            quad.reset([0.0, 0.0, -2.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
            let u_hov = [spec.hover_throttle(); 4];
            for _ in 0..500 {
                quad.step(u_hov, 0.004);
            }
            let drift = frames::v3_norm(frames::v3_sub(quad.state.pos_ned, [0.0, 0.0, -2.0]));
            assert!(drift < 1e-6, "{name} hover drift too high: {drift}");

            // 2. Ground takeoff -> [2.0, -1.0, -2.0], yaw=45 deg in 7.0s
            quad.reset([0.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, true);
            ctrl.reset(0.0);
            let act = [2.0, -1.0, -2.0, 45.0_f64.to_radians(), 0.0];
            for _ in 0..1750 {
                let u = ctrl.compute_motor_commands(&quad.state, act, ControlMode::Position, 0.004);
                quad.step(u, 0.004);
            }
            let pos_err = frames::v3_norm(frames::v3_sub(quad.state.pos_ned, [2.0, -1.0, -2.0]));
            assert!(pos_err < 0.05, "{name} takeoff waypoint error too large: {pos_err}");

            // 3. Unified CTBR vs CTBR_NORM vs ATTITUDE vs MOTOR exact hover equivalence (10.0s!)
            let cal = spec.hover_calibration(None);
            for (label, mode, act) in [
                ("CTBR", ControlMode::Ctbr, [GRAVITY, 0.0, 0.0, 0.0, 0.0]),
                ("CTBR_NORM", ControlMode::CtbrNorm, [cal.hover_thrust_norm, 0.0, 0.0, 0.0, 0.0]),
                ("ATTITUDE", ControlMode::Attitude, [cal.hover_thrust_norm, 0.0, 0.0, 0.0, f64::NAN]),
                ("MOTOR", ControlMode::Motor, [cal.hover_motor_cmd, cal.hover_motor_cmd, cal.hover_motor_cmd, cal.hover_motor_cmd, 0.0]),
            ] {
                quad.reset([0.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], true, true);
                ctrl.reset(0.0);
                for _ in 0..2500 {
                    let u = ctrl.compute_motor_commands(&quad.state, act, mode, 0.004);
                    quad.step(u, 0.004);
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
            let u = ctrl.compute_motor_commands(&quad.state, [2.0, 0.0, 0.0, 0.0, 0.0], ControlMode::Velocity, 0.004);
            quad.step(u, 0.004);
        }
        let dt = t0.elapsed().as_secs_f64();
        let steps_per_sec = (n as f64) / dt;
        let rtf = (n as f64 * 0.004) / dt;
        eprintln!("[Rust Single-Core] {steps_per_sec:.0} RK4+SoftPX4 steps/s ({rtf:.1}x real-time)");
        assert!(rtf > 100.0, "Expected >100x real-time in Rust, got {rtf:.1}x");
    }
}
