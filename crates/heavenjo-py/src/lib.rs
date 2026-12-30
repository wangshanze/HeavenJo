//! PyO3 native Python bindings (`import heavenjo_rs`) — 100x-200x faster Rust core for RL / JEPA / VLA!

use heavenjo_core::{AirframeSpec, BatchQuadSim, ControlMode, Quad6DoF, SoftPX4Controller};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn parse_mode(mode: &str) -> PyResult<ControlMode> {
    match mode.trim().to_ascii_lowercase().as_str() {
        "position" => Ok(ControlMode::Position),
        "velocity" => Ok(ControlMode::Velocity),
        "attitude" => Ok(ControlMode::Attitude),
        "ctbr" => Ok(ControlMode::Ctbr),
        "ctbr_norm" => Ok(ControlMode::CtbrNorm),
        "motor" => Ok(ControlMode::Motor),
        _ => Err(PyValueError::new_err(format!("Unknown ControlMode: {mode}"))),
    }
}

/// High-speed Rust single quadrotor + SoftPX4 engine exposed directly to Python.
#[pyclass]
pub struct RustQuadSim {
    quad: Quad6DoF,
    ctrl: SoftPX4Controller,
}

#[pymethods]
impl RustQuadSim {
    #[new]
    #[pyo3(signature = (airframe="x500"))]
    fn new(airframe: &str) -> PyResult<Self> {
        let spec = AirframeSpec::from_name(airframe)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown airframe: {airframe}")))?;
        let quad = Quad6DoF::new(spec.clone());
        let ctrl = SoftPX4Controller::new(&spec);
        Ok(Self { quad, ctrl })
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, -1.5], hover_init=true, armed=true))]
    fn reset(&mut self, pos_ned: [f64; 3], hover_init: bool, armed: bool) {
        self.quad.reset(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, armed);
        self.ctrl.reset(0.0);
    }

    /// Step `substeps` RK4 ticks at `dt_phys` (returns 13D state: pos(3), quat(4), vel(3), omega(3)).
    #[pyo3(signature = (action, mode="velocity", dt_phys=0.004, substeps=5))]
    fn step(&mut self, action: Vec<f64>, mode: &str, dt_phys: f64, substeps: usize) -> PyResult<[f64; 13]> {
        let m = parse_mode(mode)?;
        let mut act = [0.0_f64; 5];
        for (i, &v) in action.iter().take(5).enumerate() {
            act[i] = v;
        }
        if action.len() < 5 {
            act[4] = f64::NAN;
        }
        for _ in 0..substeps.max(1) {
            let u = self.ctrl.compute_motor_commands(&self.quad.state, act, m, dt_phys);
            self.quad.step(u, dt_phys);
        }
        Ok(self.state_13d())
    }

    fn state_13d(&self) -> [f64; 13] {
        let s = self.quad.state;
        [
            s.pos_ned[0], s.pos_ned[1], s.pos_ned[2],
            s.quat_frd_to_ned[0], s.quat_frd_to_ned[1], s.quat_frd_to_ned[2], s.quat_frd_to_ned[3],
            s.vel_ned[0], s.vel_ned[1], s.vel_ned[2],
            s.omega_frd[0], s.omega_frd[1], s.omega_frd[2],
        ]
    }

    fn motor_omega(&self) -> [f64; 4] {
        self.quad.state.motor_omega
    }

    fn hover_throttle(&self) -> f64 {
        self.quad.spec.hover_throttle()
    }
}

/// Rayon multi-threaded parallel batch simulator for RL / World Models (millions of steps/sec!).
#[pyclass]
pub struct RustBatchQuadSim {
    inner: BatchQuadSim,
}

#[pymethods]
impl RustBatchQuadSim {
    #[new]
    #[pyo3(signature = (num_envs, airframe="x500"))]
    fn new(num_envs: usize, airframe: &str) -> PyResult<Self> {
        let spec = AirframeSpec::from_name(airframe)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown airframe: {airframe}")))?;
        Ok(Self { inner: BatchQuadSim::new(spec, num_envs) })
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, -1.5], hover_init=true))]
    fn reset_all(&mut self, pos_ned: [f64; 3], hover_init: bool) {
        self.inner.reset_all(pos_ned, hover_init);
    }

    #[pyo3(signature = (actions, mode="velocity", dt_phys=0.004, substeps=5))]
    fn step_batch(
        &mut self,
        actions: Vec<[f64; 4]>,
        mode: &str,
        dt_phys: f64,
        substeps: usize,
    ) -> PyResult<Vec<[f64; 13]>> {
        let m = parse_mode(mode)?;
        if actions.len() != self.inner.len() {
            return Err(PyValueError::new_err("actions length must match num_envs"));
        }
        let acts5: Vec<[f64; 5]> = actions.iter().map(|a| [a[0], a[1], a[2], a[3], f64::NAN]).collect();
        self.inner.step_batch(&acts5, m, dt_phys, substeps.max(1));
        Ok(self
            .inner
            .quads
            .iter()
            .map(|q| {
                let s = q.state;
                [
                    s.pos_ned[0], s.pos_ned[1], s.pos_ned[2],
                    s.quat_frd_to_ned[0], s.quat_frd_to_ned[1], s.quat_frd_to_ned[2], s.quat_frd_to_ned[3],
                    s.vel_ned[0], s.vel_ned[1], s.vel_ned[2],
                    s.omega_frd[0], s.omega_frd[1], s.omega_frd[2],
                ]
            })
            .collect())
    }
}

#[pymodule]
fn heavenjo_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustQuadSim>()?;
    m.add_class::<RustBatchQuadSim>()?;
    Ok(())
}
