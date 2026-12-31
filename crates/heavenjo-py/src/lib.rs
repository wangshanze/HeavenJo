//! PyO3 native Python bindings (`import heavenjo_rs`) — Single-Source-of-Truth Rust Core for:
//!   - High-speed single & multi-threaded CPU batch RL/World-Model simulation (NumPy contiguous arrays + GIL release)
//!   - Canonical PX4 airframe specs, 3-layer CTBR thrust mapping, SoftPX4 controller, and 6-DoF dynamics
//!   - Native Rust MAVLink Virtual PX4 UDP server and PID-owned WSL2 PX4 SITL lockstep bridge.

use heavenjo_core::{
    cpu_parallel_threads as core_cpu_threads, motor_cmd_to_px4_thrust as core_motor_to_px4,
    px4_thrust_to_motor_cmd as core_px4_to_motor, sample_sensors, AirframeSpec, BatchQuadSim,
    ControlMode, CrashConfig, DomainRandConfig, FlightFsm, PX4ControlAllocator, PX4HilBridge,
    PX4InstanceConfig, Quad6DoF, QuadState, SensorConfig, SimRng, SoftPX4Controller, ThrustMapper,
    ThrustMapperConfig, VirtualPX4Server, FLAG_ACCEL_SAT, FLAG_ARMED, FLAG_CRASHED, FLAG_GYRO_SAT,
    FLAG_ON_GROUND, MAX_ROTORS,
};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadwriteArray1, PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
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

fn mode_to_str(mode: ControlMode) -> &'static str {
    match mode {
        ControlMode::Position => "position",
        ControlMode::Velocity => "velocity",
        ControlMode::Attitude => "attitude",
        ControlMode::Ctbr => "ctbr",
        ControlMode::CtbrNorm => "ctbr_norm",
        ControlMode::Motor => "motor",
    }
}

fn parse_spec_json(spec_json: &str) -> PyResult<AirframeSpec> {
    let spec = serde_json::from_str::<AirframeSpec>(spec_json)
        .map_err(|e| PyValueError::new_err(format!("Invalid AirframeSpec JSON: {e}")))?;
    if spec.inverse_inertia().is_none() {
        return Err(PyValueError::new_err("Inertia tensor must be positive definite"));
    }
    Ok(spec)
}

fn resolve_spec(
    airframe: &str,
    thr_mdl_fac: Option<f64>,
    spec_json: Option<&str>,
) -> PyResult<AirframeSpec> {
    let mut spec = if let Some(js) = spec_json {
        parse_spec_json(js)?
    } else {
        AirframeSpec::from_name(airframe)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown airframe: {airframe}")))?
    };
    if let Some(k) = thr_mdl_fac {
        spec.thr_mdl_fac = k.clamp(0.0, 1.0);
    }
    Ok(spec)
}

fn state_to_pydict<'py>(py: Python<'py>, s: &QuadState) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("pos_ned", s.pos_ned)?;
    d.set_item("vel_ned", s.vel_ned)?;
    d.set_item("quat_frd_to_ned", s.quat_frd_to_ned)?;
    d.set_item("omega_frd", s.omega_frd)?;
    d.set_item("motor_omega", s.motor_omega_slice().to_vec())?;
    d.set_item("acc_ned", s.acc_ned)?;
    d.set_item("imu_accel_frd", s.imu_accel_frd)?;
    d.set_item("euler_rpy", s.euler_rpy())?;
    d.set_item("battery_soc", s.battery_soc)?;
    d.set_item("battery_voltage", s.battery_voltage)?;
    d.set_item("sim_time", s.sim_time)?;
    d.set_item("armed", s.armed)?;
    d.set_item("on_ground", s.on_ground)?;
    d.set_item("crashed", s.crashed)?;
    d.set_item("last_impact_speed_mps", s.last_impact_speed_mps)?;
    Ok(d)
}

fn meas_to_pydict<'py>(
    py: Python<'py>,
    m: &heavenjo_core::SensorMeasurement,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new_bound(py);
    d.set_item("accel_frd", m.accel_frd)?;
    d.set_item("gyro_frd", m.gyro_frd)?;
    d.set_item("mag_frd", m.mag_frd)?;
    d.set_item("baro_pressure_hpa", m.baro_pressure_hpa)?;
    d.set_item("baro_alt_msl_m", m.baro_alt_msl_m)?;
    d.set_item("pos_ned", m.pos_ned)?;
    d.set_item("vel_ned", m.vel_ned)?;
    d.set_item("quat_frd_to_ned", m.quat_frd_to_ned)?;
    d.set_item("accel_saturated", m.accel_saturated)?;
    d.set_item("gyro_saturated", m.gyro_saturated)?;
    Ok(d)
}

// =============================================================================
// Module-level Canonical Functions (Single Source of Truth in Rust Core)
// =============================================================================
#[pyfunction]
fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn cpu_parallel_threads() -> usize {
    core_cpu_threads()
}

#[pyfunction]
fn register_airframe(raw: &str) -> PyResult<()> {
    parse_spec_json(raw)?.register().map_err(PyValueError::new_err)
}

#[pyfunction]
fn airframe_xml_path(name:&str) -> PyResult<String> {
    heavenjo_core::airframes::visual_path(name,std::path::Path::new(""))
        .map(|p|p.to_string_lossy().to_string()).ok_or_else(||PyValueError::new_err("Unknown model"))
}

#[pyfunction]
fn list_builtin_airframes() -> Vec<String> {
    AirframeSpec::names()
}

#[pyfunction]
fn get_airframe_spec_json(name: &str) -> PyResult<String> {
    let spec = AirframeSpec::from_name(name)
        .ok_or_else(|| PyValueError::new_err(format!("Unknown builtin airframe: {name}")))?;
    serde_json::to_string(&spec).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (spec_json, voltage=None))]
fn airframe_hover_calibration_json(spec_json: &str, voltage: Option<f64>) -> PyResult<String> {
    let spec = parse_spec_json(spec_json)?;
    let cal = spec.hover_calibration(voltage);
    serde_json::to_string(&cal).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

#[pyfunction]
#[pyo3(signature = (u, thr_mdl_fac=1.0))]
fn motor_cmd_to_px4_thrust(u: f64, thr_mdl_fac: f64) -> f64 {
    core_motor_to_px4(u, thr_mdl_fac)
}

#[pyfunction]
#[pyo3(signature = (thrust_norm, thr_mdl_fac=1.0))]
fn px4_thrust_to_motor_cmd(thrust_norm: f64, thr_mdl_fac: f64) -> f64 {
    core_px4_to_motor(thrust_norm, thr_mdl_fac)
}

// =============================================================================
// ThrustMapper & Control Allocator Wrappers
// =============================================================================
#[pyclass]
pub struct RustThrustMapper {
    inner: ThrustMapper,
}

#[pymethods]
impl RustThrustMapper {
    #[new]
    fn new(cfg_json: &str) -> PyResult<Self> {
        let cfg: ThrustMapperConfig = serde_json::from_str(cfg_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid ThrustMapperConfig JSON: {e}")))?;
        Ok(Self {
            inner: ThrustMapper::new(cfg),
        })
    }

    #[staticmethod]
    fn from_spec_json(spec_json: &str) -> PyResult<Self> {
        let spec = parse_spec_json(spec_json)?;
        Ok(Self {
            inner: ThrustMapper::new(spec.make_thrust_mapper_config()),
        })
    }

    fn config_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.inner.cfg).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    #[pyo3(signature = (voltage=0.0))]
    fn voltage_scale(&self, voltage: f64) -> f64 {
        self.inner.voltage_scale(voltage)
    }

    #[pyo3(signature = (c_mps2, voltage=0.0))]
    fn specific_thrust_to_motor_cmd(&self, c_mps2: f64, voltage: f64) -> f64 {
        self.inner.specific_thrust_to_motor_cmd(c_mps2, voltage)
    }

    #[pyo3(signature = (c_mps2, voltage=0.0))]
    fn specific_thrust_to_throttle(&self, c_mps2: f64, voltage: f64) -> f64 {
        self.inner.specific_thrust_to_throttle(c_mps2, voltage)
    }

    #[pyo3(signature = (u, voltage=0.0))]
    fn motor_cmd_to_specific_thrust(&self, u: f64, voltage: f64) -> f64 {
        self.inner.motor_cmd_to_specific_thrust(u, voltage)
    }

    #[pyo3(signature = (u, voltage=0.0))]
    fn throttle_to_specific_thrust(&self, u: f64, voltage: f64) -> f64 {
        self.inner.throttle_to_specific_thrust(u, voltage)
    }

    #[pyo3(signature = (c_mps2, voltage=0.0))]
    fn specific_thrust_to_px4_thrust(&self, c_mps2: f64, voltage: f64) -> f64 {
        self.inner.specific_thrust_to_px4_thrust(c_mps2, voltage)
    }

    #[pyo3(signature = (thrust_norm, voltage=0.0))]
    fn px4_thrust_to_specific_thrust(&self, thrust_norm: f64, voltage: f64) -> f64 {
        self.inner.px4_thrust_to_specific_thrust(thrust_norm, voltage)
    }

    #[pyo3(signature = (c_mps2, wx, wy, wz, voltage=0.0))]
    fn map_ctbr_to_px4(&self, c_mps2: f64, wx: f64, wy: f64, wz: f64, voltage: f64) -> (f64, f64, f64, f64) {
        self.inner.map_ctbr_to_px4(c_mps2, wx, wy, wz, voltage).into()
    }

    #[pyo3(signature = (voltage=0.0))]
    fn hover_calibration_json(&self, voltage: f64) -> PyResult<String> {
        serde_json::to_string(&self.inner.hover_calibration(voltage))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyclass]
pub struct RustPX4ControlAllocator {
    inner: PX4ControlAllocator,
}

#[pymethods]
impl RustPX4ControlAllocator {
    #[new]
    fn new(spec_json: &str) -> PyResult<Self> {
        let spec = parse_spec_json(spec_json)?;
        Ok(Self {
            inner: PX4ControlAllocator::new(&spec),
        })
    }

    fn allocate(&self, torque_norm: [f64; 3], thrust_norm: f64) -> Vec<f64> {
        let out = self.inner.allocate(torque_norm, thrust_norm);
        out[..self.inner.num_rotors].to_vec()
    }
}

// =============================================================================
// Direct Rust Quad6DoF & SoftPX4Controller Wrappers (for heavenjo.core.*)
// =============================================================================
#[pyclass]
pub struct RustQuadDynamics {
    quad: Quad6DoF,
    sensor_cfg: SensorConfig,
    rng: SimRng,
}

#[pymethods]
impl RustQuadDynamics {
    #[new]
    #[pyo3(signature = (spec_json, sensor_cfg_json=None, crash_cfg_json=None, seed=0))]
    fn new(
        spec_json: &str,
        sensor_cfg_json: Option<&str>,
        crash_cfg_json: Option<&str>,
        seed: u64,
    ) -> PyResult<Self> {
        let spec = parse_spec_json(spec_json)?;
        let sensor_cfg = match sensor_cfg_json {
            Some(js) => serde_json::from_str::<SensorConfig>(js)
                .map_err(|e| PyValueError::new_err(format!("Invalid SensorConfig JSON: {e}")))?,
            None => SensorConfig::default(),
        };
        let mut quad = Quad6DoF::new(spec);
        if let Some(js) = crash_cfg_json {
            quad.crash_cfg = serde_json::from_str::<CrashConfig>(js)
                .map_err(|e| PyValueError::new_err(format!("Invalid CrashConfig JSON: {e}")))?;
        }
        Ok(Self {
            quad,
            sensor_cfg,
            rng: SimRng::from_seed(seed),
        })
    }

    fn set_spec_json(&mut self, spec_json: &str) -> PyResult<()> {
        self.quad.set_spec(parse_spec_json(spec_json)?);
        Ok(())
    }

    fn set_sensor_cfg_json(&mut self, sensor_cfg_json: &str) -> PyResult<()> {
        self.sensor_cfg = serde_json::from_str::<SensorConfig>(sensor_cfg_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid SensorConfig JSON: {e}")))?;
        Ok(())
    }

    fn set_crash_cfg_json(&mut self, crash_cfg_json: &str) -> PyResult<()> {
        self.quad.crash_cfg = serde_json::from_str::<CrashConfig>(crash_cfg_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid CrashConfig JSON: {e}")))?;
        Ok(())
    }

    fn reseed(&mut self, seed: u64) {
        self.rng = SimRng::from_seed(seed);
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, -1.5], vel_ned=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0], hover_init=true, armed=true, battery_soc=1.0))]
    fn reset(
        &mut self,
        pos_ned: [f64; 3],
        vel_ned: [f64; 3],
        quat: [f64; 4],
        hover_init: bool,
        armed: bool,
        battery_soc: f64,
    ) {
        self.quad
            .reset_with_soc(pos_ned, vel_ned, quat, hover_init, armed, battery_soc);
    }

    #[pyo3(signature = (motor_cmd, dt, wind_ned=None))]
    fn step(&mut self, motor_cmd: Vec<f64>, dt: f64, wind_ned: Option<[f64; 3]>) {
        self.quad
            .step_with_wind(&motor_cmd, dt, wind_ned.unwrap_or([0.0; 3]));
    }

    /// Fuse `substeps` of controller + RK4 dynamics into a single Rust call (zero per-substep FFI overhead).
    #[pyo3(signature = (controller, action, mode="velocity", dt=0.004, substeps=5, wind_ned=None))]
    fn step_with_controller(
        &mut self,
        controller: &mut RustSoftPX4Controller,
        action: Vec<f64>,
        mode: &str,
        dt: f64,
        substeps: usize,
        wind_ned: Option<[f64; 3]>,
    ) -> PyResult<Vec<f64>> {
        let m = parse_mode(mode)?;
        let n_rot = self.quad.spec.num_rotors();
        let wind = wind_ned.unwrap_or([0.0; 3]);
        let mut last_u = [0.0; MAX_ROTORS];
        for _ in 0..substeps.max(1) {
            last_u = if self.quad.state.armed {
                controller.ctrl.compute_motor_commands(&self.quad.state, &action, m, dt)
            } else {
                [0.0; MAX_ROTORS]
            };
            self.quad.step_with_wind(&last_u[..n_rot], dt, wind);
        }
        Ok(last_u[..n_rot].to_vec())
    }

    #[pyo3(signature = (normal_ned, penetration_m=0.0, restitution=0.35, crash_disarm=true))]
    fn apply_collision_impulse(
        &mut self,
        normal_ned: [f64; 3],
        penetration_m: f64,
        restitution: f64,
        crash_disarm: bool,
    ) {
        self.quad
            .apply_collision_impulse(normal_ned, penetration_m, restitution, crash_disarm);
    }

    fn state_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        state_to_pydict(py, &self.quad.state)
    }

    fn sample_sensors<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let meas = sample_sensors(&self.quad.state, &self.sensor_cfg, &mut self.rng);
        meas_to_pydict(py, &meas)
    }

    fn set_armed(&mut self, armed: bool) {
        self.quad.state.armed = armed;
    }

    fn set_battery_voltage(&mut self, voltage: f64) {
        self.quad.state.battery_voltage = voltage;
    }

    #[pyo3(signature = (motor_cmd, armed=true))]
    fn motor_cmd_to_target_omega(&self, motor_cmd: Vec<f64>, armed: bool) -> Vec<f64> {
        let n_rot = self.quad.spec.num_rotors();
        self.quad.motor_cmd_to_target_omega(&motor_cmd, armed)[..n_rot].to_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn set_state(
        &mut self,
        pos_ned: [f64; 3],
        vel_ned: [f64; 3],
        quat: [f64; 4],
        omega_frd: [f64; 3],
        motor_omega: Vec<f64>,
        acc_ned: [f64; 3],
        imu_accel_frd: [f64; 3],
        battery_soc: f64,
        battery_voltage: f64,
        sim_time: f64,
        armed: bool,
        on_ground: bool,
        crashed: bool,
        last_impact_speed_mps: f64,
    ) {
        let n_rot = self.quad.spec.num_rotors();
        let mut mw = [0.0; MAX_ROTORS];
        for (i, &v) in motor_omega.iter().take(n_rot).enumerate() {
            mw[i] = v;
        }
        self.quad.state = QuadState {
            pos_ned,
            vel_ned,
            quat_frd_to_ned: quat,
            omega_frd,
            num_rotors: n_rot,
            motor_omega: mw,
            acc_ned,
            imu_accel_frd,
            battery_soc,
            battery_voltage,
            sim_time,
            armed,
            on_ground,
            crashed,
            last_impact_speed_mps,
        };
    }

    fn spec_json(&self) -> PyResult<String> {
        serde_json::to_string(&self.quad.spec).map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }
}

#[pyclass]
pub struct RustSoftPX4Controller {
    ctrl: SoftPX4Controller,
}

#[pymethods]
impl RustSoftPX4Controller {
    #[new]
    fn new(spec_json: &str) -> PyResult<Self> {
        let spec = parse_spec_json(spec_json)?;
        Ok(Self {
            ctrl: SoftPX4Controller::new(&spec),
        })
    }

    #[pyo3(signature = (yaw_init=0.0))]
    fn reset(&mut self, yaw_init: f64) {
        self.ctrl.reset(yaw_init);
    }

    #[pyo3(signature = (dynamics, action, mode="velocity", dt=0.004))]
    fn compute_motor_commands_from_dynamics(
        &mut self,
        dynamics: &RustQuadDynamics,
        action: Vec<f64>,
        mode: &str,
        dt: f64,
    ) -> PyResult<Vec<f64>> {
        let m = parse_mode(mode)?;
        let n_rot = self.ctrl.allocator.num_rotors;
        let out = self.ctrl.compute_motor_commands(&dynamics.quad.state, &action, m, dt);
        Ok(out[..n_rot].to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (pos_ned, vel_ned, quat, omega_frd, battery_voltage, action, mode="velocity", dt=0.004, on_ground=false))]
    fn compute_motor_commands(
        &mut self,
        pos_ned: [f64; 3],
        vel_ned: [f64; 3],
        quat: [f64; 4],
        omega_frd: [f64; 3],
        battery_voltage: f64,
        action: Vec<f64>,
        mode: &str,
        dt: f64,
        on_ground: bool,
    ) -> PyResult<Vec<f64>> {
        let m = parse_mode(mode)?;
        let n_rot = self.ctrl.allocator.num_rotors;
        let st = QuadState {
            on_ground,
            pos_ned,
            vel_ned,
            quat_frd_to_ned: quat,
            omega_frd,
            num_rotors: n_rot,
            battery_voltage,
            ..QuadState::default()
        };
        let out = self.ctrl.compute_motor_commands(&st, &action, m, dt);
        Ok(out[..n_rot].to_vec())
    }
}

// =============================================================================
// Direct Rust MAVLink VirtualPX4Server & PX4HilBridge Wrappers
// =============================================================================
#[pyclass]
pub struct RustVirtualPX4Server {
    srv: VirtualPX4Server,
}

#[pymethods]
impl RustVirtualPX4Server {
    #[new]
    #[pyo3(signature = (client_port=14540, server_port=14580))]
    fn new(client_port: u16, server_port: u16) -> Self {
        Self {
            srv: VirtualPX4Server::new(client_port, server_port),
        }
    }

    fn set_spec_json(&mut self, spec_json: &str) -> PyResult<()> {
        let spec = parse_spec_json(spec_json)?;
        self.srv.set_airframe_params(&spec);
        Ok(())
    }

    fn start(&mut self) -> PyResult<()> {
        self.srv
            .start()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn stop(&mut self) {
        self.srv.stop();
    }

    fn is_running(&self) -> bool {
        self.srv.is_running()
    }

    fn client_connected(&self) -> bool {
        self.srv.client_connected()
    }

    fn rx_packets(&self) -> u64 {
        self.srv.rx_packets
    }

    fn fsm(&self) -> &'static str {
        self.srv.fsm.as_str()
    }

    fn set_fsm(&mut self, fsm: &str) -> PyResult<()> {
        self.srv.fsm = match fsm.trim().to_ascii_uppercase().as_str() {
            "DISARMED" => FlightFsm::Disarmed,
            "HOLD" => FlightFsm::Hold,
            "TAKEOFF" => FlightFsm::Takeoff,
            "OFFBOARD" => FlightFsm::Offboard,
            "LAND" => FlightFsm::Land,
            _ => return Err(PyValueError::new_err(format!("Unknown FlightFsm: {fsm}"))),
        };
        Ok(())
    }

    fn armed(&self) -> bool {
        self.srv.armed
    }

    fn set_armed(&mut self, armed: bool) {
        self.srv.armed = armed;
    }

    fn set_hold_pose(&mut self, pos_ned: [f64; 3], yaw: f64) {
        self.srv.hold_pos_ned = pos_ned;
        self.srv.hold_yaw = yaw;
    }

    fn mpc_thr_hover(&self) -> f64 {
        self.srv.mpc_thr_hover
    }

    fn thr_mdl_fac(&self) -> f64 {
        self.srv.thr_mdl_fac
    }

    fn poll_from_dynamics(&mut self, dynamics: &RustQuadDynamics) -> (&'static str, [f64; 5], bool) {
        let (mode, act, armed) = self.srv.poll(&dynamics.quad.state);
        (mode_to_str(mode), act, armed)
    }

    #[allow(clippy::too_many_arguments)]
    fn poll_state(
        &mut self,
        pos_ned: [f64; 3],
        vel_ned: [f64; 3],
        quat: [f64; 4],
        omega_frd: [f64; 3],
        battery_soc: f64,
        battery_voltage: f64,
        sim_time: f64,
        armed: bool,
        on_ground: bool,
    ) -> (&'static str, [f64; 5], bool) {
        let st = QuadState {
            pos_ned,
            vel_ned,
            quat_frd_to_ned: quat,
            omega_frd,
            battery_soc,
            battery_voltage,
            sim_time,
            armed,
            on_ground,
            ..QuadState::default()
        };
        let (mode, act, out_armed) = self.srv.poll(&st);
        (mode_to_str(mode), act, out_armed)
    }
}

#[pyclass]
pub struct RustPX4HilBridge {
    bridge: PX4HilBridge,
}

#[pymethods]
impl RustPX4HilBridge {
    #[new]
    #[pyo3(signature = (tcp_port=4560, instance_id=None))]
    fn new(tcp_port: u16, instance_id: Option<u16>) -> Self {
        let inst = instance_id.unwrap_or_else(|| tcp_port.saturating_sub(4560));
        Self {
            bridge: PX4HilBridge::with_instance(PX4InstanceConfig {
                instance_id: inst,
                tcp_port,
                udp_client_port: 14540 + inst,
                udp_server_port: 14580 + inst,
            }),
        }
    }

    fn start(&mut self) -> PyResult<()> {
        self.bridge
            .start()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn stop(&mut self) {
        self.bridge.stop();
    }

    fn disconnect_client(&mut self) {
        self.bridge.disconnect_client();
    }

    fn accept_if_pending(&mut self) -> bool {
        self.bridge.accept_if_pending()
    }

    fn connected(&self) -> bool {
        self.bridge.connected
    }

    fn peer_label(&self) -> String {
        self.bridge.peer_label.clone()
    }

    fn rx_count(&self) -> u64 {
        self.bridge.rx_count
    }

    fn last_armed(&self) -> bool {
        self.bridge.last_armed
    }

    fn last_motor_cmd(&self) -> Vec<f64> {
        self.bridge.last_motor_cmd.to_vec()
    }

    fn wsl_pid(&self) -> Option<u32> {
        self.bridge.wsl_pid()
    }

    fn is_wsl_running(&mut self) -> bool {
        self.bridge.is_wsl_running()
    }

    fn drain_wsl_logs(&self) -> Vec<String> {
        self.bridge.drain_wsl_logs()
    }

    fn launch_wsl2_px4(&mut self, px4_dir_wsl: &str, spec_json: &str) -> PyResult<String> {
        let spec = parse_spec_json(spec_json)?;
        self.bridge
            .launch_wsl2_px4_sitl(px4_dir_wsl, &spec)
            .map_err(PyRuntimeError::new_err)
    }

    fn stop_wsl_process(&mut self) {
        self.bridge.stop_wsl_process();
    }

    fn exchange_step_from_dynamics(&mut self, dynamics: &RustQuadDynamics) -> (Vec<f64>, bool, bool) {
        let n_rot = dynamics.quad.spec.num_rotors();
        let (u, armed, ok) = self.bridge.exchange_step(&dynamics.quad.state);
        (u[..n_rot].to_vec(), armed, ok)
    }

    fn exchange_step_state(
        &mut self,
        pos_ned: [f64; 3],
        vel_ned: [f64; 3],
        quat: [f64; 4],
        omega_frd: [f64; 3],
        imu_accel_frd: [f64; 3],
        sim_time: f64,
    ) -> (Vec<f64>, bool, bool) {
        let st = QuadState {
            pos_ned,
            vel_ned,
            quat_frd_to_ned: quat,
            omega_frd,
            imu_accel_frd,
            sim_time,
            ..QuadState::default()
        };
        let (u, armed, ok) = self.bridge.exchange_step(&st);
        (u.to_vec(), armed, ok)
    }
}

// =============================================================================
// High-speed Single Quadrotor + SoftPX4 Engine (RustQuadSim)
// =============================================================================
#[pyclass]
pub struct RustQuadSim {
    quad: Quad6DoF,
    ctrl: SoftPX4Controller,
    sensor_cfg: SensorConfig,
    rng: SimRng,
}

#[pymethods]
impl RustQuadSim {
    #[new]
    #[pyo3(signature = (airframe="x500", thr_mdl_fac=None, spec_json=None, sensor_cfg_json=None, crash_cfg_json=None, seed=0))]
    fn new(
        airframe: &str,
        thr_mdl_fac: Option<f64>,
        spec_json: Option<&str>,
        sensor_cfg_json: Option<&str>,
        crash_cfg_json: Option<&str>,
        seed: u64,
    ) -> PyResult<Self> {
        let spec = resolve_spec(airframe, thr_mdl_fac, spec_json)?;
        let sensor_cfg = match sensor_cfg_json {
            Some(js) => serde_json::from_str::<SensorConfig>(js)
                .map_err(|e| PyValueError::new_err(format!("Invalid SensorConfig JSON: {e}")))?,
            None => SensorConfig::default(),
        };
        let mut quad = Quad6DoF::new(spec.clone());
        if let Some(js) = crash_cfg_json {
            quad.crash_cfg = serde_json::from_str::<CrashConfig>(js)
                .map_err(|e| PyValueError::new_err(format!("Invalid CrashConfig JSON: {e}")))?;
        }
        let ctrl = SoftPX4Controller::new(&spec);
        Ok(Self {
            quad,
            ctrl,
            sensor_cfg,
            rng: SimRng::from_seed(seed),
        })
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, -1.5], hover_init=true, armed=true, vel_ned=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0]))]
    fn reset(
        &mut self,
        pos_ned: [f64; 3],
        hover_init: bool,
        armed: bool,
        vel_ned: [f64; 3],
        quat: [f64; 4],
    ) {
        self.quad.reset(pos_ned, vel_ned, quat, hover_init, armed);
        self.ctrl.reset(self.quad.state.euler_rpy()[2]);
    }

    fn reseed(&mut self, seed: u64) {
        self.rng = SimRng::from_seed(seed);
    }

    #[pyo3(signature = (action, mode="ctbr", dt_phys=0.004))]
    fn compute_motor_commands(
        &mut self,
        action: Vec<f64>,
        mode: &str,
        dt_phys: f64,
    ) -> PyResult<Vec<f64>> {
        let m = parse_mode(mode)?;
        let n_rot = self.quad.spec.num_rotors();
        let out = self.ctrl.compute_motor_commands(&self.quad.state, &action, m, dt_phys);
        Ok(out[..n_rot].to_vec())
    }

    /// Step `substeps` RK4 ticks at `dt_phys` (returns 13D ground-truth state).
    #[pyo3(signature = (action, mode="velocity", dt_phys=0.004, substeps=5, wind_ned=None))]
    fn step(
        &mut self,
        action: Vec<f64>,
        mode: &str,
        dt_phys: f64,
        substeps: usize,
        wind_ned: Option<[f64; 3]>,
    ) -> PyResult<[f64; 13]> {
        let m = parse_mode(mode)?;
        let n_rot = self.quad.spec.num_rotors();
        let wind = wind_ned.unwrap_or([0.0; 3]);
        for _ in 0..substeps.max(1) {
            let u = self.ctrl.compute_motor_commands(&self.quad.state, &action, m, dt_phys);
            self.quad.step_with_wind(&u[..n_rot], dt_phys, wind);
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

    fn state_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        state_to_pydict(py, &self.quad.state)
    }

    fn sample_sensors<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let meas = sample_sensors(&self.quad.state, &self.sensor_cfg, &mut self.rng);
        meas_to_pydict(py, &meas)
    }

    fn motor_omega(&self) -> Vec<f64> {
        self.quad.state.motor_omega_slice().to_vec()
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

// =============================================================================
// High-Throughput CPU Multi-Threaded Batch Engine (RustBatchQuadSim)
// =============================================================================
/// Rayon CPU multi-threaded parallel batch simulator with contiguous NumPy zero-copy FFI,
/// GIL release, independent per-env RNG / sensor noise / delays / domain randomization,
/// and strict ground-truth vs sensor-observation separation.
#[pyclass]
pub struct RustBatchQuadSim {
    inner: BatchQuadSim,
}

#[pymethods]
impl RustBatchQuadSim {
    #[new]
    #[pyo3(signature = (
        num_envs,
        airframe="x500",
        thr_mdl_fac=None,
        spec_json=None,
        sensor_cfg_json=None,
        domain_rand_json=None,
        crash_cfg_json=None,
        seed=0
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        airframe: &str,
        thr_mdl_fac: Option<f64>,
        spec_json: Option<&str>,
        sensor_cfg_json: Option<&str>,
        domain_rand_json: Option<&str>,
        crash_cfg_json: Option<&str>,
        seed: u64,
    ) -> PyResult<Self> {
        let spec = resolve_spec(airframe, thr_mdl_fac, spec_json)?;
        let sensor_cfg = match sensor_cfg_json {
            Some(js) => serde_json::from_str::<SensorConfig>(js)
                .map_err(|e| PyValueError::new_err(format!("Invalid SensorConfig JSON: {e}")))?,
            None => SensorConfig::default(),
        };
        let domain_rand = match domain_rand_json {
            Some(js) => serde_json::from_str::<DomainRandConfig>(js)
                .map_err(|e| PyValueError::new_err(format!("Invalid DomainRandConfig JSON: {e}")))?,
            None => DomainRandConfig::default(),
        };
        let crash_cfg = match crash_cfg_json {
            Some(js) => serde_json::from_str::<CrashConfig>(js)
                .map_err(|e| PyValueError::new_err(format!("Invalid CrashConfig JSON: {e}")))?,
            None => CrashConfig::default(),
        };
        Ok(Self {
            inner: BatchQuadSim::new_with_config(
                spec,
                num_envs,
                seed,
                sensor_cfg,
                domain_rand,
                crash_cfg,
            ),
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn num_rotors(&self) -> usize {
        self.inner.num_rotors()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn hover_thrust_norm(&self) -> f64 {
        self.inner.nominal_spec.hover_thrust_norm()
    }

    fn hover_motor_cmd(&self) -> f64 {
        self.inner.nominal_spec.hover_motor_cmd()
    }

    fn reseed(&mut self, seed: u64) {
        self.inner.reseed(seed);
    }

    fn set_sensor_config_json(&mut self, cfg_json: &str) -> PyResult<()> {
        self.inner.base_sensor_cfg = serde_json::from_str::<SensorConfig>(cfg_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid SensorConfig JSON: {e}")))?;
        Ok(())
    }

    fn set_domain_randomization_json(&mut self, cfg_json: &str) -> PyResult<()> {
        self.inner.domain_rand = serde_json::from_str::<DomainRandConfig>(cfg_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid DomainRandConfig JSON: {e}")))?;
        Ok(())
    }

    fn set_wind_all(&mut self, wind_ned: [f64; 3]) {
        self.inner.set_wind_all(wind_ned);
    }

    fn set_wind_batch(&mut self, winds: PyReadonlyArray2<f64>) -> PyResult<()> {
        let shape = winds.shape();
        if shape[0] != self.inner.len() || shape[1] != 3 {
            return Err(PyValueError::new_err("winds must have shape (num_envs, 3)"));
        }
        let slice = winds
            .as_slice()
            .map_err(|_| PyValueError::new_err("winds must be C-contiguous float64"))?;
        self.inner.set_wind_batch(slice);
        Ok(())
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, -1.5], hover_init=true, armed=true, vel_ned=[0.0, 0.0, 0.0], quat=[1.0, 0.0, 0.0, 0.0], randomize=None))]
    fn reset_all(
        &mut self,
        py: Python<'_>,
        pos_ned: [f64; 3],
        hover_init: bool,
        armed: bool,
        vel_ned: [f64; 3],
        quat: [f64; 4],
        randomize: Option<bool>,
    ) {
        let rand_flag = randomize.unwrap_or(self.inner.domain_rand.enabled);
        py.allow_threads(|| {
            self.inner
                .reset_all_full(pos_ned, vel_ned, quat, hover_init, armed, rand_flag);
        });
    }

    #[pyo3(signature = (indices, positions=None, velocities=None, yaws=None, hover_init=true, armed=true, randomize=None))]
    #[allow(clippy::too_many_arguments)]
    fn reset_indices(
        &mut self,
        indices: Vec<isize>,
        positions: Option<PyReadonlyArray2<f64>>,
        velocities: Option<PyReadonlyArray2<f64>>,
        yaws: Option<PyReadonlyArray1<f64>>,
        hover_init: bool,
        armed: bool,
        randomize: Option<bool>,
    ) -> PyResult<()> {
        let n = self.inner.len();
        let mut valid_indices = Vec::with_capacity(indices.len());
        for idx in indices {
            if idx < 0 || (idx as usize) >= n {
                return Err(PyIndexError::new_err(format!(
                    "reset_indices index {idx} is out of bounds for num_envs={n}"
                )));
            }
            valid_indices.push(idx as usize);
        }
        let pos_slice = match positions.as_ref() {
            Some(arr) => {
                if arr.shape()[0] != valid_indices.len() || arr.shape()[1] != 3 {
                    return Err(PyValueError::new_err("positions must have shape (len(indices), 3)"));
                }
                Some(
                    arr.as_slice()
                        .map_err(|_| PyValueError::new_err("positions must be C-contiguous float64"))?,
                )
            }
            None => None,
        };
        let vel_slice = match velocities.as_ref() {
            Some(arr) => {
                if arr.shape()[0] != valid_indices.len() || arr.shape()[1] != 3 {
                    return Err(PyValueError::new_err("velocities must have shape (len(indices), 3)"));
                }
                Some(
                    arr.as_slice()
                        .map_err(|_| PyValueError::new_err("velocities must be C-contiguous float64"))?,
                )
            }
            None => None,
        };
        let yaw_slice = match yaws.as_ref() {
            Some(arr) => {
                if arr.shape()[0] != valid_indices.len() {
                    return Err(PyValueError::new_err("yaws must have length len(indices)"));
                }
                Some(
                    arr.as_slice()
                        .map_err(|_| PyValueError::new_err("yaws must be C-contiguous float64"))?,
                )
            }
            None => None,
        };
        let rand_flag = randomize.unwrap_or(self.inner.domain_rand.enabled);
        self.inner
            .reset_indices(
                &valid_indices,
                pos_slice,
                vel_slice,
                yaw_slice,
                hover_init,
                armed,
                rand_flag,
            )
            .map_err(PyIndexError::new_err)?;
        Ok(())
    }

    /// Zero-allocation in-place batch step writing directly into caller-owned C-contiguous NumPy arrays.
    /// Releases the Python GIL during multi-threaded Rayon execution.
    #[pyo3(signature = (actions, out_gt, out_obs, out_imu, out_motor, out_flags, mode="velocity", dt_phys=0.004, substeps=5))]
    #[allow(clippy::too_many_arguments)]
    fn step_batch_into(
        &mut self,
        py: Python<'_>,
        actions: PyReadonlyArray2<f64>,
        mut out_gt: PyReadwriteArray2<f64>,
        mut out_obs: PyReadwriteArray2<f64>,
        mut out_imu: PyReadwriteArray2<f64>,
        mut out_motor: PyReadwriteArray2<f64>,
        mut out_flags: PyReadwriteArray1<u8>,
        mode: &str,
        dt_phys: f64,
        substeps: usize,
    ) -> PyResult<()> {
        let m = parse_mode(mode)?;
        let n = self.inner.len();
        let n_rot = self.inner.num_rotors();
        let act_shape = actions.shape();
        let valid_act = if m == ControlMode::Motor {
            act_shape[1] == n_rot
        } else {
            act_shape[1] == 4 || act_shape[1] == 5
        };
        if act_shape[0] != n || !valid_act {
            return Err(PyValueError::new_err(format!(
                "actions shape ({}, {}) invalid for num_envs={n}, mode={mode}, num_rotors={n_rot}",
                act_shape[0], act_shape[1]
            )));
        }
        if out_gt.shape() != [n, 13]
            || out_obs.shape() != [n, 13]
            || out_imu.shape() != [n, 6]
            || out_motor.shape() != [n, n_rot]
            || out_flags.shape() != [n]
        {
            return Err(PyValueError::new_err("Output buffer shape mismatch"));
        }
        let act_dim = act_shape[1];
        let act_s = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be C-contiguous float64"))?;
        let gt_s = out_gt
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out_gt must be C-contiguous float64"))?;
        let obs_s = out_obs
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out_obs must be C-contiguous float64"))?;
        let imu_s = out_imu
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out_imu must be C-contiguous float64"))?;
        let mot_s = out_motor
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out_motor must be C-contiguous float64"))?;
        let flg_s = out_flags
            .as_slice_mut()
            .map_err(|_| PyValueError::new_err("out_flags must be C-contiguous uint8"))?;

        py.allow_threads(|| {
            self.inner.step_batch_flat(
                act_s, act_dim, m, dt_phys, substeps, gt_s, obs_s, imu_s, mot_s, flg_s,
            );
        });
        Ok(())
    }

    /// Standard contiguous-NumPy batch step returning `(gt_states, obs_states, imu, motor_omega, flags)`.
    /// Releases the Python GIL during Rayon parallel execution.
    #[pyo3(signature = (actions, mode="velocity", dt_phys=0.004, substeps=5))]
    #[allow(clippy::type_complexity)]
    fn step_batch_np<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray2<f64>,
        mode: &str,
        dt_phys: f64,
        substeps: usize,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let m = parse_mode(mode)?;
        let n = self.inner.len();
        let n_rot = self.inner.num_rotors();
        let act_shape = actions.shape();
        let valid_act = if m == ControlMode::Motor {
            act_shape[1] == n_rot
        } else {
            act_shape[1] == 4 || act_shape[1] == 5
        };
        if act_shape[0] != n || !valid_act {
            return Err(PyValueError::new_err(format!(
                "actions shape ({}, {}) invalid for num_envs={n}, mode={mode}, num_rotors={n_rot}",
                act_shape[0], act_shape[1]
            )));
        }
        let act_dim = act_shape[1];
        let act_s = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions must be C-contiguous float64"))?;

        let mut gt = vec![0.0_f64; n * 13];
        let mut obs = vec![0.0_f64; n * 13];
        let mut imu = vec![0.0_f64; n * 6];
        let mut mot = vec![0.0_f64; n * n_rot];
        let mut flg = vec![0_u8; n];

        py.allow_threads(|| {
            self.inner.step_batch_flat(
                act_s, act_dim, m, dt_phys, substeps, &mut gt, &mut obs, &mut imu, &mut mot,
                &mut flg,
            );
        });

        Ok((
            gt.into_pyarray_bound(py).reshape([n, 13])?,
            obs.into_pyarray_bound(py).reshape([n, 13])?,
            imu.into_pyarray_bound(py).reshape([n, 6])?,
            mot.into_pyarray_bound(py).reshape([n, n_rot])?,
            flg.into_pyarray_bound(py),
        ))
    }

    /// Backward-compatible `step_batch(actions, mode, dt_phys, substeps)` returning `(N, 13)` ground-truth NumPy array.
    #[pyo3(signature = (actions, mode="velocity", dt_phys=0.004, substeps=5))]
    fn step_batch<'py>(
        &mut self,
        py: Python<'py>,
        actions: &Bound<'py, PyAny>,
        mode: &str,
        dt_phys: f64,
        substeps: usize,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if let Ok(arr) = actions.extract::<PyReadonlyArray2<f64>>() {
            let (gt, _, _, _, _) = self.step_batch_np(py, arr, mode, dt_phys, substeps)?;
            return Ok(gt);
        }
        // Fallback for Python list-of-lists `[[a0, a1, a2, a3], ...]`
        let rows: Vec<Vec<f64>> = actions.extract()?;
        let n = self.inner.len();
        let n_rot = self.inner.num_rotors();
        if rows.len() != n || rows.is_empty() {
            return Err(PyValueError::new_err("actions length must match num_envs"));
        }
        let act_dim = rows[0].len();
        if rows.iter().any(|r| r.len() != act_dim) {
            return Err(PyValueError::new_err("all action rows must have equal length"));
        }
        let m = parse_mode(mode)?;
        let flat_acts: Vec<f64> = rows.into_iter().flatten().collect();
        let mut gt = vec![0.0_f64; n * 13];
        let mut obs = vec![0.0_f64; n * 13];
        let mut imu = vec![0.0_f64; n * 6];
        let mut mot = vec![0.0_f64; n * n_rot];
        let mut flg = vec![0_u8; n];
        py.allow_threads(|| {
            self.inner.step_batch_flat(
                &flat_acts, act_dim, m, dt_phys, substeps, &mut gt, &mut obs, &mut imu, &mut mot,
                &mut flg,
            );
        });
        Ok(gt.into_pyarray_bound(py).reshape([n, 13])?)
    }

    /// Snapshot current states without advancing physics: returns `(gt_N13, obs_N13, imu_N6, motor_N_rot, flags_N)`.
    #[allow(clippy::type_complexity)]
    fn get_states<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray2<f64>>,
        Bound<'py, PyArray1<u8>>,
    )> {
        let n = self.inner.len();
        let n_rot = self.inner.num_rotors();
        let mut gt = vec![0.0_f64; n * 13];
        let mut obs = vec![0.0_f64; n * 13];
        let mut imu = vec![0.0_f64; n * 6];
        let mut mot = vec![0.0_f64; n * n_rot];
        let mut flg = vec![0_u8; n];
        self.inner
            .write_states_flat(&mut gt, &mut obs, &mut imu, &mut mot, &mut flg);
        Ok((
            gt.into_pyarray_bound(py).reshape([n, 13])?,
            obs.into_pyarray_bound(py).reshape([n, 13])?,
            imu.into_pyarray_bound(py).reshape([n, 6])?,
            mot.into_pyarray_bound(py).reshape([n, n_rot])?,
            flg.into_pyarray_bound(py),
        ))
    }

    /// Inspect per-environment active randomized physical parameters (for asymmetric actor-critic / logging).
    fn get_env_params<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut out = Vec::with_capacity(self.inner.len());
        for env in &self.inner.envs {
            let d = PyDict::new_bound(py);
            d.set_item("mass", env.quad.spec.mass)?;
            d.set_item("inertia_diag", env.quad.spec.inertia_diag)?;
            d.set_item("inertia_offdiag", env.quad.spec.inertia_offdiag)?;
            d.set_item("motor_constant", env.quad.spec.motor_constant)?;
            d.set_item("time_constant_up", env.quad.spec.time_constant_up)?;
            d.set_item("time_constant_down", env.quad.spec.time_constant_down)?;
            d.set_item("hover_thrust_norm", env.quad.spec.hover_thrust_norm())?;
            d.set_item("ctrl_hover_thrust_norm", env.sampled.controller_spec.hover_thrust_norm())?;
            d.set_item("wind_ned", env.wind_ned)?;
            d.set_item("action_delay_steps", env.sampled.action_delay_steps)?;
            d.set_item("obs_delay_steps", env.sampled.obs_delay_steps)?;
            d.set_item("battery_soc", env.quad.state.battery_soc)?;
            out.push(d);
        }
        Ok(out)
    }
}

// =============================================================================
// Native Rust MAVLink Virtual SoftPX4 & SITL Test Harnesses
// =============================================================================
#[pyclass]
pub struct RustSoftPx4MavSim {
    spec: AirframeSpec,
    quad: Quad6DoF,
    ctrl: SoftPX4Controller,
    srv: VirtualPX4Server,
    last_cmd: (ControlMode, [f64; 5], bool),
    last_motor_cmd: [f64; MAX_ROTORS],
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
            last_motor_cmd: [0.0; MAX_ROTORS],
        })
    }

    fn start(&mut self) -> PyResult<()> {
        self.srv
            .start()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
    }

    fn stop(&mut self) {
        self.srv.stop();
    }

    #[pyo3(signature = (pos_ned=[0.0, 0.0, 0.0], hover_init=false, armed=false))]
    fn reset(&mut self, pos_ned: [f64; 3], hover_init: bool, armed: bool) {
        self.quad
            .reset(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, armed);
        self.ctrl.reset(0.0);
        self.srv.armed = armed;
        self.srv.fsm = if armed {
            FlightFsm::Hold
        } else {
            FlightFsm::Disarmed
        };
        self.srv.hold_pos_ned = pos_ned;
        self.srv.hold_yaw = 0.0;
        self.last_cmd = (ControlMode::Motor, [0.0; 5], armed);
        self.last_motor_cmd = [0.0; MAX_ROTORS];
    }

    #[pyo3(signature = (dt_phys=0.004))]
    fn tick(&mut self, dt_phys: f64) {
        self.last_cmd = self.srv.poll(&self.quad.state);
        let (mode, act, armed) = self.last_cmd;
        let n_rot = self.spec.num_rotors();
        self.quad.state.armed = armed;
        let u = if armed {
            self.ctrl.compute_motor_commands(&self.quad.state, &act, mode, dt_phys)
        } else {
            [0.0; MAX_ROTORS]
        };
        self.last_motor_cmd = u;
        self.quad.step(&u[..n_rot], dt_phys);
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.quad.state;
        let n_rot = self.spec.num_rotors();
        let d = PyDict::new_bound(py);
        d.set_item("sim_time", s.sim_time)?;
        d.set_item("pos_ned", s.pos_ned)?;
        d.set_item("vel_ned", s.vel_ned)?;
        d.set_item("quat", s.quat_frd_to_ned)?;
        d.set_item("euler_rpy", s.euler_rpy())?;
        d.set_item("omega_frd", s.omega_frd)?;
        d.set_item("motor_cmd", self.last_motor_cmd[..n_rot].to_vec())?;
        d.set_item("motor_omega", s.motor_omega_slice().to_vec())?;
        d.set_item("armed", s.armed)?;
        d.set_item("on_ground", s.on_ground)?;
        d.set_item("crashed", s.crashed)?;
        d.set_item("fsm", self.srv.fsm.as_str())?;
        d.set_item("hover_thrust_norm", self.spec.hover_thrust_norm())?;
        Ok(d)
    }
}

#[pyclass]
pub struct RustSitlSim {
    spec: AirframeSpec,
    quad: Quad6DoF,
    bridge: PX4HilBridge,
    last_motor_cmd: [f64; MAX_ROTORS],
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
        let bridge = PX4HilBridge::with_instance(PX4InstanceConfig {
            instance_id: inst,
            tcp_port,
            udp_client_port: 14540 + inst,
            udp_server_port: 14580 + inst,
        });
        Ok(Self {
            spec,
            quad,
            bridge,
            last_motor_cmd: [0.0; MAX_ROTORS],
        })
    }

    fn wsl_pid(&self) -> Option<u32> {
        self.bridge.wsl_pid()
    }

    fn start(&mut self) -> PyResult<()> {
        self.bridge
            .start()
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))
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
        self.quad
            .reset(pos_ned, [0.0; 3], [1.0, 0.0, 0.0, 0.0], hover_init, armed);
        self.last_motor_cmd = [0.0; MAX_ROTORS];
    }

    fn accept_if_pending(&mut self) -> bool {
        self.bridge.accept_if_pending()
    }

    #[pyo3(signature = (dt_phys=0.004))]
    fn exchange_step(&mut self, dt_phys: f64) -> bool {
        let (u, armed, ok) = self.bridge.exchange_step(&self.quad.state);
        if ok {
            let n_rot = self.spec.num_rotors();
            self.quad.state.armed = armed;
            self.last_motor_cmd = u;
            self.quad.step(&u[..n_rot], dt_phys);
        }
        ok
    }

    fn snapshot<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let s = self.quad.state;
        let n_rot = self.spec.num_rotors();
        let d = PyDict::new_bound(py);
        d.set_item("sim_time", s.sim_time)?;
        d.set_item("pos_ned", s.pos_ned)?;
        d.set_item("vel_ned", s.vel_ned)?;
        d.set_item("quat", s.quat_frd_to_ned)?;
        d.set_item("euler_rpy", s.euler_rpy())?;
        d.set_item("omega_frd", s.omega_frd)?;
        d.set_item("motor_cmd", self.last_motor_cmd[..n_rot].to_vec())?;
        d.set_item("motor_omega", s.motor_omega_slice().to_vec())?;
        d.set_item("armed", s.armed)?;
        d.set_item("on_ground", s.on_ground)?;
        d.set_item("crashed", s.crashed)?;
        d.set_item("connected", self.bridge.connected)?;
        d.set_item("rx_count", self.bridge.rx_count)?;
        d.set_item("hover_thrust_norm", self.spec.hover_thrust_norm())?;
        Ok(d)
    }
}

#[pymodule]
fn heavenjo_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(register_airframe, m)?)?;
    m.add_function(wrap_pyfunction!(airframe_xml_path, m)?)?;
    m.add("FLAG_ARMED", FLAG_ARMED)?;
    m.add("FLAG_ON_GROUND", FLAG_ON_GROUND)?;
    m.add("FLAG_CRASHED", FLAG_CRASHED)?;
    m.add("FLAG_ACCEL_SAT", FLAG_ACCEL_SAT)?;
    m.add("FLAG_GYRO_SAT", FLAG_GYRO_SAT)?;
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_parallel_threads, m)?)?;
    m.add_function(wrap_pyfunction!(list_builtin_airframes, m)?)?;
    m.add_function(wrap_pyfunction!(get_airframe_spec_json, m)?)?;
    m.add_function(wrap_pyfunction!(airframe_hover_calibration_json, m)?)?;
    m.add_function(wrap_pyfunction!(motor_cmd_to_px4_thrust, m)?)?;
    m.add_function(wrap_pyfunction!(px4_thrust_to_motor_cmd, m)?)?;
    m.add_class::<RustThrustMapper>()?;
    m.add_class::<RustPX4ControlAllocator>()?;
    m.add_class::<RustQuadDynamics>()?;
    m.add_class::<RustSoftPX4Controller>()?;
    m.add_class::<RustVirtualPX4Server>()?;
    m.add_class::<RustPX4HilBridge>()?;
    m.add_class::<RustQuadSim>()?;
    m.add_class::<RustBatchQuadSim>()?;
    m.add_class::<RustSoftPx4MavSim>()?;
    m.add_class::<RustSitlSim>()?;
    Ok(())
}
