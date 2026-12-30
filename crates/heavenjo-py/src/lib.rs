//! PyO3 native Python bindings (`import heavenjo_rs`) — 100x-200x faster Rust core for RL / JEPA / VLA
//! and direct Python access to the compiled Rust `Quad6DoF`, `SoftPX4Controller`, `VirtualPX4Server`,
//! and `PX4HilBridge`.

use heavenjo_core::{
    AirframeSpec, BatchQuadSim, ControlMode, PX4HilBridge, Quad6DoF, SoftPX4Controller,
    VirtualPX4Server,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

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
    #[pyo3(signature = (airframe="x500", thr_mdl_fac=None))]
    fn new(airframe: &str, thr_mdl_fac: Option<f64>) -> PyResult<Self> {
        let mut spec = AirframeSpec::from_name(airframe)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown airframe: {airframe}")))?;
        if let Some(k) = thr_mdl_fac {
            spec.thr_mdl_fac = k.clamp(0.0, 1.0);
        }
        let quad = Quad6DoF::new(spec.clone());
        let ctrl = SoftPX4Controller::new(&spec);
        Ok(Self { quad, ctrl })
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, -1.5], hover_init=true, armed=true))]
    fn reset(&mut self, pos_ned: [f64; 3], hover_init: bool, armed: bool) {
        self.quad
            .reset(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, armed);
        self.ctrl.reset(0.0);
    }

    /// Compute one motor command vector `u in [0, 1]^4` without stepping dynamics.
    #[pyo3(signature = (action, mode="ctbr", dt_phys=0.004))]
    fn compute_motor_commands(&mut self, action: Vec<f64>, mode: &str, dt_phys: f64) -> PyResult<[f64; 4]> {
        let m = parse_mode(mode)?;
        let mut act = [0.0_f64; 5];
        for (i, &v) in action.iter().take(5).enumerate() {
            act[i] = v;
        }
        if action.len() < 5 {
            act[4] = f64::NAN;
        }
        Ok(self.ctrl.compute_motor_commands(&self.quad.state, act, m, dt_phys))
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

    fn sim_time(&self) -> f64 {
        self.quad.state.sim_time
    }

    fn hover_rot_velocity(&self) -> f64 {
        self.quad.spec.hover_rot_velocity()
    }

    fn hover_motor_cmd(&self) -> f64 {
        self.quad.spec.hover_motor_cmd()
    }

    fn hover_throttle(&self) -> f64 {
        self.quad.spec.hover_throttle()
    }

    fn hover_thrust_norm(&self) -> f64 {
        self.quad.spec.hover_thrust_norm()
    }

    fn thr_mdl_fac(&self) -> f64 {
        self.quad.spec.thr_mdl_fac
    }

    #[pyo3(signature = (c_mps2, voltage=0.0))]
    fn specific_thrust_to_motor_cmd(&self, c_mps2: f64, voltage: f64) -> f64 {
        self.ctrl.thrust_mapper.specific_thrust_to_motor_cmd(c_mps2, voltage)
    }

    #[pyo3(signature = (c_mps2, voltage=0.0))]
    fn specific_thrust_to_px4_thrust(&self, c_mps2: f64, voltage: f64) -> f64 {
        self.ctrl.thrust_mapper.specific_thrust_to_px4_thrust(c_mps2, voltage)
    }

    #[pyo3(signature = (voltage=None))]
    fn hover_calibration<'py>(&self, py: Python<'py>, voltage: Option<f64>) -> PyResult<Bound<'py, PyDict>> {
        let cal = self.quad.spec.hover_calibration(voltage);
        let d = PyDict::new_bound(py);
        d.set_item("airframe", &self.quad.spec.name)?;
        d.set_item("mass", cal.mass)?;
        d.set_item("gravity", cal.gravity)?;
        d.set_item("num_rotors", cal.num_rotors)?;
        d.set_item("motor_constant", cal.motor_constant)?;
        d.set_item("idle_rot_velocity", cal.idle_rot_velocity)?;
        d.set_item("max_rot_velocity", cal.max_rot_velocity)?;
        d.set_item("thr_mdl_fac", cal.thr_mdl_fac)?;
        d.set_item("voltage", cal.voltage)?;
        d.set_item("voltage_scale", cal.voltage_scale)?;
        d.set_item("hover_rot_velocity", cal.hover_rot_velocity)?;
        d.set_item("hover_motor_cmd", cal.hover_motor_cmd)?;
        d.set_item("hover_thrust_norm", cal.hover_thrust_norm)?;
        d.set_item("max_specific_thrust", cal.max_specific_thrust)?;
        Ok(d)
    }
}

/// Rayon multi-threaded parallel batch simulator for RL / World Models (millions of steps/sec!).
#[pyclass]
pub struct RustBatchQuadSim {
    spec: AirframeSpec,
    inner: BatchQuadSim,
}

#[pymethods]
impl RustBatchQuadSim {
    #[new]
    #[pyo3(signature = (num_envs, airframe="x500", thr_mdl_fac=None))]
    fn new(num_envs: usize, airframe: &str, thr_mdl_fac: Option<f64>) -> PyResult<Self> {
        let mut spec = AirframeSpec::from_name(airframe)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown airframe: {airframe}")))?;
        if let Some(k) = thr_mdl_fac {
            spec.thr_mdl_fac = k.clamp(0.0, 1.0);
        }
        Ok(Self { inner: BatchQuadSim::new(spec.clone(), num_envs), spec })
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, -1.5], hover_init=true))]
    fn reset_all(&mut self, pos_ned: [f64; 3], hover_init: bool) {
        self.inner.reset_all(pos_ned, hover_init);
    }

    fn hover_thrust_norm(&self) -> f64 {
        self.spec.hover_thrust_norm()
    }

    fn hover_motor_cmd(&self) -> f64 {
        self.spec.hover_motor_cmd()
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

/// Native Rust MAVLink Virtual SoftPX4 server harness (exact same Rust core as HeavenJo Studio).
#[pyclass]
pub struct RustSoftPx4MavSim {
    spec: AirframeSpec,
    quad: Quad6DoF,
    ctrl: SoftPX4Controller,
    srv: VirtualPX4Server,
    last_cmd: (ControlMode, [f64; 5], bool),
    last_motor_cmd: [f64; 4],
}

#[pymethods]
impl RustSoftPx4MavSim {
    #[new]
    #[pyo3(signature = (airframe="x500", client_port=14540, server_port=14580))]
    fn new(airframe: &str, client_port: u16, server_port: u16) -> PyResult<Self> {
        let spec = AirframeSpec::from_name(airframe)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown airframe: {airframe}")))?;
        let mut quad = Quad6DoF::new(spec.clone());
        quad.reset([0.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
        let ctrl = SoftPX4Controller::new(&spec);
        let mut srv = VirtualPX4Server::new(client_port, server_port);
        srv.set_airframe_params(&spec);
        Ok(Self {
            spec,
            quad,
            ctrl,
            srv,
            last_cmd: (ControlMode::Motor, [0.0; 5], false),
            last_motor_cmd: [0.0; 4],
        })
    }

    fn start(&mut self) -> PyResult<()> {
        self.srv.start().map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn stop(&mut self) {
        self.srv.stop();
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, 0.0], hover_init=false, armed=false))]
    fn reset(&mut self, pos_ned: [f64; 3], hover_init: bool, armed: bool) {
        self.quad.reset(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, armed);
        self.ctrl.reset(0.0);
        self.srv.armed = armed;
        self.srv.fsm = if armed {
            heavenjo_core::FlightFsm::Hold
        } else {
            heavenjo_core::FlightFsm::Disarmed
        };
        self.srv.hold_pos_ned = pos_ned;
        self.srv.hold_yaw = 0.0;
        self.last_cmd = (ControlMode::Motor, [0.0; 5], armed);
        self.last_motor_cmd = [0.0; 4];
    }

    #[pyo3(signature = (dt_phys=0.004))]
    fn tick(&mut self, dt_phys: f64) {
        self.last_cmd = self.srv.poll(&self.quad.state);
        let (mode, act, armed) = self.last_cmd;
        self.quad.state.armed = armed;
        let u = if armed {
            self.ctrl.compute_motor_commands(&self.quad.state, act, mode, dt_phys)
        } else {
            [0.0; 4]
        };
        self.last_motor_cmd = u;
        self.quad.step(u, dt_phys);
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.quad.state;
        let d = PyDict::new_bound(py);
        d.set_item("sim_time", s.sim_time)?;
        d.set_item("pos_ned", s.pos_ned)?;
        d.set_item("vel_ned", s.vel_ned)?;
        d.set_item("quat", s.quat_frd_to_ned)?;
        d.set_item("euler_rpy", s.euler_rpy())?;
        d.set_item("omega_frd", s.omega_frd)?;
        d.set_item("motor_cmd", self.last_motor_cmd)?;
        d.set_item("motor_omega", s.motor_omega)?;
        d.set_item("armed", s.armed)?;
        d.set_item("on_ground", s.on_ground)?;
        d.set_item("fsm", self.srv.fsm.as_str())?;
        d.set_item("hover_thrust_norm", self.spec.hover_thrust_norm())?;
        Ok(d)
    }
}

/// Native Rust PX4 HIL Lockstep bridge + Quad6DoF harness (exact same Rust core as HeavenJo Studio SITL).
#[pyclass]
pub struct RustSitlSim {
    spec: AirframeSpec,
    quad: Quad6DoF,
    bridge: PX4HilBridge,
    last_motor_cmd: [f64; 4],
}

#[pymethods]
impl RustSitlSim {
    #[new]
    #[pyo3(signature = (airframe="x500", tcp_port=4560, instance_id=None))]
    fn new(airframe: &str, tcp_port: u16, instance_id: Option<u16>) -> PyResult<Self> {
        let spec = AirframeSpec::from_name(airframe)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown airframe: {airframe}")))?;
        let mut quad = Quad6DoF::new(spec.clone());
        quad.reset([0.0, 0.0, 0.0], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);
        let inst = instance_id.unwrap_or_else(|| tcp_port.saturating_sub(4560));
        let bridge = PX4HilBridge::with_instance(heavenjo_core::PX4InstanceConfig {
            instance_id: inst,
            tcp_port,
            udp_client_port: 14540 + inst,
            udp_server_port: 14580 + inst,
        });
        Ok(Self {
            spec,
            quad,
            bridge,
            last_motor_cmd: [0.0; 4],
        })
    }

    fn wsl_pid(&self) -> Option<u32> {
        self.bridge.wsl_pid()
    }

    fn start(&mut self) -> PyResult<()> {
        self.bridge.start().map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn stop(&mut self) {
        self.bridge.stop();
    }

    fn disconnect_client(&mut self) {
        self.bridge.disconnect_client();
    }

    #[pyo3(signature = (px4_dir_wsl="~/PX4-Autopilot"))]
    fn launch_wsl2_px4(&mut self, px4_dir_wsl: &str) -> PyResult<String> {
        self.bridge
            .launch_wsl2_px4_sitl(px4_dir_wsl, &self.spec)
            .map_err(PyRuntimeError::new_err)
    }

    fn drain_px4_logs(&self) -> Vec<String> {
        self.bridge.drain_wsl_logs()
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, 0.0], hover_init=false, armed=false))]
    fn reset(&mut self, pos_ned: [f64; 3], hover_init: bool, armed: bool) {
        self.quad.reset(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, armed);
        self.last_motor_cmd = [0.0; 4];
    }

    fn accept_if_pending(&mut self) -> bool {
        self.bridge.accept_if_pending()
    }

    #[pyo3(signature = (dt_phys=0.004))]
    fn exchange_step(&mut self, dt_phys: f64) -> bool {
        let (u, armed, ok) = self.bridge.exchange_step(&self.quad.state);
        if ok {
            self.quad.state.armed = armed;
            self.last_motor_cmd = u;
            self.quad.step(u, dt_phys);
        }
        ok
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.quad.state;
        let d = PyDict::new_bound(py);
        d.set_item("sim_time", s.sim_time)?;
        d.set_item("pos_ned", s.pos_ned)?;
        d.set_item("vel_ned", s.vel_ned)?;
        d.set_item("quat", s.quat_frd_to_ned)?;
        d.set_item("euler_rpy", s.euler_rpy())?;
        d.set_item("omega_frd", s.omega_frd)?;
        d.set_item("motor_cmd", self.last_motor_cmd)?;
        d.set_item("motor_omega", s.motor_omega)?;
        d.set_item("armed", s.armed)?;
        d.set_item("on_ground", s.on_ground)?;
        d.set_item("connected", self.bridge.connected)?;
        d.set_item("rx_count", self.bridge.rx_count)?;
        d.set_item("hover_thrust_norm", self.spec.hover_thrust_norm())?;
        Ok(d)
    }
}

#[pymodule]
fn heavenjo_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<RustQuadSim>()?;
    m.add_class::<RustBatchQuadSim>()?;
    m.add_class::<RustSoftPx4MavSim>()?;
    m.add_class::<RustSitlSim>()?;
    Ok(())
}
