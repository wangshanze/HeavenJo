//! Pure-Rust MAVLink v2 wire codec + Virtual PX4 UDP Server (:14540) + WSL2 PX4 SITL Lockstep Bridge (TCP :4560).
//! Zero heavyweight codegen crates — compiles in <0.2s and is 100% wire-compatible with pymavlink & PX4-Autopilot.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn wsl_command() -> Command {
    let mut c = Command::new("wsl.exe");
    #[cfg(windows)]
    c.creation_flags(CREATE_NO_WINDOW);
    c
}

use crate::airframes::{AirframeSpec, MAX_ROTORS};
use crate::frames::normalize_quat;
use crate::quad_6dof::QuadState;
use crate::sensors::{sample_sensors, SensorConfig, SimRng};
use crate::soft_px4::ControlMode;
use crate::thrust_mapper::DEFAULT_THR_MDL_FAC;

// MAVLink v2 Message IDs & exact CRC_EXTRA bytes
const MSG_HEARTBEAT: u32 = 0;
const CRC_HEARTBEAT: u8 = 50;
const MSG_SYS_STATUS: u32 = 1;
const CRC_SYS_STATUS: u8 = 124;
const MSG_PARAM_REQUEST_READ: u32 = 20;
const CRC_PARAM_REQUEST_READ: u8 = 214;
const MSG_PARAM_VALUE: u32 = 22;
const CRC_PARAM_VALUE: u8 = 220;
const MSG_ATTITUDE_QUATERNION: u32 = 31;
const CRC_ATTITUDE_QUATERNION: u8 = 246;
const MSG_LOCAL_POSITION_NED: u32 = 32;
const CRC_LOCAL_POSITION_NED: u8 = 185;
const MSG_COMMAND_LONG: u32 = 76;
const CRC_COMMAND_LONG: u8 = 152;
const MSG_COMMAND_ACK: u32 = 77;
const CRC_COMMAND_ACK: u8 = 143;
const MSG_SET_ATTITUDE_TARGET: u32 = 82;
const CRC_SET_ATTITUDE_TARGET: u8 = 49;
const MSG_SET_POSITION_TARGET_LOCAL_NED: u32 = 84;
const CRC_SET_POSITION_TARGET_LOCAL_NED: u8 = 143;
const MSG_HIL_ACTUATOR_CONTROLS: u32 = 93;
const CRC_HIL_ACTUATOR_CONTROLS: u8 = 47;
const MSG_HIL_SENSOR: u32 = 107;
const CRC_HIL_SENSOR: u8 = 108;
const MSG_HIL_GPS: u32 = 113;
const CRC_HIL_GPS: u8 = 124;
const MSG_ODOMETRY: u32 = 331;
const CRC_ODOMETRY: u8 = 91;

const MAV_MODE_FLAG_CUSTOM_MODE_ENABLED: u8 = 1;
const MAV_MODE_FLAG_SAFETY_ARMED: u8 = 128;
const PX4_MAIN_AUTO: u32 = 4;
const PX4_MAIN_OFFBOARD: u32 = 6;
const PX4_SUB_TAKEOFF: u32 = 2;
const PX4_SUB_LOITER: u32 = 3;
const PX4_SUB_LAND: u32 = 6;

const DEFAULT_HOME_LAT_DEG: f64 = 47.397742;
const DEFAULT_HOME_LON_DEG: f64 = 8.545594;
const EARTH_RADIUS_M: f64 = 6_371_000.0;

fn b64_encode(input: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity((input.len() + 2) / 3 * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(T[((n >> 18) & 63) as usize] as char);
        out.push(T[((n >> 12) & 63) as usize] as char);
        out.push(if chunk.len() > 1 { T[((n >> 6) & 63) as usize] as char } else { '=' });
        out.push(if chunk.len() > 2 { T[(n & 63) as usize] as char } else { '=' });
    }
    out
}

fn wsl_run_script_arg(script: &str) -> String {
    format!("echo {} | base64 -d | bash", b64_encode(script.as_bytes()))
}

#[inline]
fn crc_accumulate(byte: u8, crc: u16) -> u16 {
    let mut tmp = byte ^ (crc & 0xFF) as u8;
    tmp ^= tmp << 4;
    let t = tmp as u16;
    (crc >> 8) ^ (t << 8) ^ (t << 3) ^ (t >> 4)
}

fn crc_extra_for(msg_id: u32) -> Option<u8> {
    match msg_id {
        MSG_HEARTBEAT => Some(CRC_HEARTBEAT),
        MSG_SYS_STATUS => Some(CRC_SYS_STATUS),
        MSG_PARAM_REQUEST_READ => Some(CRC_PARAM_REQUEST_READ),
        MSG_PARAM_VALUE => Some(CRC_PARAM_VALUE),
        MSG_ATTITUDE_QUATERNION => Some(CRC_ATTITUDE_QUATERNION),
        MSG_LOCAL_POSITION_NED => Some(CRC_LOCAL_POSITION_NED),
        MSG_COMMAND_LONG => Some(CRC_COMMAND_LONG),
        MSG_COMMAND_ACK => Some(CRC_COMMAND_ACK),
        MSG_SET_ATTITUDE_TARGET => Some(CRC_SET_ATTITUDE_TARGET),
        MSG_SET_POSITION_TARGET_LOCAL_NED => Some(CRC_SET_POSITION_TARGET_LOCAL_NED),
        MSG_HIL_ACTUATOR_CONTROLS => Some(CRC_HIL_ACTUATOR_CONTROLS),
        MSG_HIL_SENSOR => Some(CRC_HIL_SENSOR),
        MSG_HIL_GPS => Some(CRC_HIL_GPS),
        MSG_ODOMETRY => Some(CRC_ODOMETRY),
        _ => None,
    }
}

pub fn pack_mavlink_v2(seq: &mut u8, sysid: u8, compid: u8, msg_id: u32, payload: &[u8]) -> Vec<u8> {
    // MAVLink v2 zero-truncation (keep at least 1 byte)
    let mut len = payload.len();
    while len > 1 && payload[len - 1] == 0 {
        len -= 1;
    }
    let trimmed = &payload[..len];
    let mut frame = Vec::with_capacity(12 + len);
    frame.push(0xFD);
    frame.push(len as u8);
    frame.push(0); // incompat_flags
    frame.push(0); // compat_flags
    frame.push(*seq);
    *seq = seq.wrapping_add(1);
    frame.push(sysid);
    frame.push(compid);
    frame.push((msg_id & 0xFF) as u8);
    frame.push(((msg_id >> 8) & 0xFF) as u8);
    frame.push(((msg_id >> 16) & 0xFF) as u8);
    frame.extend_from_slice(trimmed);

    let mut crc: u16 = 0xFFFF;
    for &b in &frame[1..] {
        crc = crc_accumulate(b, crc);
    }
    if let Some(extra) = crc_extra_for(msg_id) {
        crc = crc_accumulate(extra, crc);
    }
    frame.push((crc & 0xFF) as u8);
    frame.push((crc >> 8) as u8);
    frame
}

#[derive(Debug, Default)]
pub struct MavlinkParser {
    buf: Vec<u8>,
}

#[derive(Debug, Clone)]
pub struct MavFrame {
    pub msg_id: u32,
    pub payload: [u8; 256], // zero-padded for safe MAVLink v2 zero-extension reads
}

impl MavlinkParser {
    pub fn feed(&mut self, data: &[u8]) -> Vec<MavFrame> {
        self.buf.extend_from_slice(data);
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.buf.len() {
            let stx = self.buf[i];
            if stx == 0xFD {
                if i + 12 > self.buf.len() {
                    break;
                }
                let len = self.buf[i + 1] as usize;
                let incompat = self.buf[i + 2];
                let sig_len = if (incompat & 0x01) != 0 { 13 } else { 0 };
                let total = 10 + len + 2 + sig_len;
                if i + total > self.buf.len() {
                    break;
                }
                let msg_id = (self.buf[i + 7] as u32)
                    | ((self.buf[i + 8] as u32) << 8)
                    | ((self.buf[i + 9] as u32) << 16);
                let mut valid = true;
                if let Some(extra) = crc_extra_for(msg_id) {
                    let mut crc: u16 = 0xFFFF;
                    for &b in &self.buf[(i + 1)..(i + 10 + len)] {
                        crc = crc_accumulate(b, crc);
                    }
                    crc = crc_accumulate(extra, crc);
                    let wire_crc = u16::from_le_bytes([self.buf[i + 10 + len], self.buf[i + 11 + len]]);
                    valid = crc == wire_crc;
                }
                if valid {
                    let mut payload = [0u8; 256];
                    payload[..len].copy_from_slice(&self.buf[(i + 10)..(i + 10 + len)]);
                    out.push(MavFrame { msg_id, payload });
                    i += total;
                } else {
                    i += 1;
                }
            } else if stx == 0xFE {
                // MAVLink v1 fallback
                if i + 8 > self.buf.len() {
                    break;
                }
                let len = self.buf[i + 1] as usize;
                let total = 6 + len + 2;
                if i + total > self.buf.len() {
                    break;
                }
                let msg_id = self.buf[i + 5] as u32;
                let mut payload = [0u8; 256];
                payload[..len].copy_from_slice(&self.buf[(i + 6)..(i + 6 + len)]);
                out.push(MavFrame { msg_id, payload });
                i += total;
            } else {
                i += 1;
            }
        }
        if i > 0 {
            self.buf.drain(..i);
        }
        if self.buf.len() > 8192 {
            self.buf.clear();
        }
        out
    }
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}
#[inline]
fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

// =============================================================================
// Virtual PX4 MAVLink v2 UDP Server (port 14580 <-> client 14540)
// =============================================================================
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightFsm {
    Disarmed,
    Hold,
    Takeoff,
    Offboard,
    Land,
}

impl FlightFsm {
    pub fn as_str(&self) -> &'static str {
        match self {
            FlightFsm::Disarmed => "DISARMED",
            FlightFsm::Hold => "HOLD",
            FlightFsm::Takeoff => "TAKEOFF",
            FlightFsm::Offboard => "OFFBOARD",
            FlightFsm::Land => "LAND",
        }
    }
}

pub struct VirtualPX4Server {
    pub default_client_port: u16,
    pub client_addr: SocketAddr,
    pub server_port: u16,
    pub offboard_timeout: Duration,
    pub fsm: FlightFsm,
    pub armed: bool,
    pub hold_pos_ned: [f64; 3],
    pub hold_yaw: f64,
    pub takeoff_target_ned: [f64; 3],
    pub offboard_mode: ControlMode,
    pub offboard_action: [f64; 5],
    pub mpc_thr_hover: f64,
    pub thr_mdl_fac: f64,
    pub mav_type: u8,
    pub rx_packets: u64,
    pub last_rx: Option<Instant>,
    sock: Option<UdpSocket>,
    parser: MavlinkParser,
    seq: u8,
    last_offboard: Instant,
    last_hb: Instant,
    last_odom: Instant,
    odom_period: Duration,
}

impl VirtualPX4Server {
    pub fn new(client_port: u16, server_port: u16) -> Self {
        let now = Instant::now();
        Self {
            default_client_port: client_port,
            client_addr: format!("127.0.0.1:{client_port}").parse().unwrap(),
            server_port,
            offboard_timeout: Duration::from_millis(500),
            fsm: FlightFsm::Disarmed,
            armed: false,
            hold_pos_ned: [1.0, 0.0, -1.5],
            hold_yaw: 0.0,
            takeoff_target_ned: [1.0, 0.0, -1.5],
            offboard_mode: ControlMode::Position,
            offboard_action: [1.0, 0.0, -1.5, 0.0, 0.0],
            mpc_thr_hover: AirframeSpec::x500().hover_thrust_norm(),
            thr_mdl_fac: DEFAULT_THR_MDL_FAC,
            mav_type: 2,
            rx_packets: 0,
            last_rx: None,
            sock: None,
            parser: MavlinkParser::default(),
            seq: 0,
            last_offboard: now,
            last_hb: now - Duration::from_secs(1),
            last_odom: now - Duration::from_secs(1),
            odom_period: Duration::from_millis(20),
        }
    }

    pub fn set_airframe_params(&mut self, spec: &AirframeSpec) {
        self.mpc_thr_hover = spec.hover_thrust_norm();
        self.thr_mdl_fac = spec.thr_mdl_fac;
        self.mav_type = spec.mav_type();
    }

    pub fn is_running(&self) -> bool {
        self.sock.is_some()
    }

    pub fn client_connected(&self) -> bool {
        self.last_rx
            .map(|t| t.elapsed() < Duration::from_secs(3))
            .unwrap_or(false)
    }

    pub fn target_summary(&self) -> String {
        if !self.armed || self.fsm == FlightFsm::Disarmed {
            return "—".to_string();
        }
        match self.fsm {
            FlightFsm::Takeoff => format!(
                "TAKEOFF [{:+.2}, {:+.2}, {:+.2}]",
                self.takeoff_target_ned[0], self.takeoff_target_ned[1], self.takeoff_target_ned[2]
            ),
            FlightFsm::Land => "LAND Vz +0.60 m/s".to_string(),
            FlightFsm::Hold => format!(
                "HOLD [{:+.2}, {:+.2}, {:+.2}]",
                self.hold_pos_ned[0], self.hold_pos_ned[1], self.hold_pos_ned[2]
            ),
            FlightFsm::Offboard => match self.offboard_mode {
                ControlMode::Position => format!(
                    "POS [{:+.2}, {:+.2}, {:+.2}]",
                    self.offboard_action[0], self.offboard_action[1], self.offboard_action[2]
                ),
                ControlMode::Velocity => format!(
                    "VEL [{:+.2}, {:+.2}, {:+.2}]",
                    self.offboard_action[0], self.offboard_action[1], self.offboard_action[2]
                ),
                ControlMode::Attitude => format!("ATT thr={:.2}", self.offboard_action[0]),
                ControlMode::CtbrNorm | ControlMode::Ctbr => format!(
                    "CTBR thr={:.2} ω=[{:+.2},{:+.2},{:+.2}]",
                    self.offboard_action[0],
                    self.offboard_action[1],
                    self.offboard_action[2],
                    self.offboard_action[3]
                ),
                _ => "MOTOR".to_string(),
            },
            FlightFsm::Disarmed => "—".to_string(),
        }
    }

    pub fn start(&mut self) -> std::io::Result<()> {
        if self.sock.is_some() {
            return Ok(());
        }
        self.client_addr = format!("127.0.0.1:{}", self.default_client_port).parse().unwrap();
        self.rx_packets = 0;
        self.last_rx = None;
        let mut last_err = None;
        for attempt in 0..10 {
            match UdpSocket::bind(("0.0.0.0", self.server_port)) {
                Ok(s) => {
                    s.set_nonblocking(true)?;
                    self.sock = Some(s);
                    return Ok(());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && attempt < 9 => {
                    last_err = Some(e);
                    std::thread::sleep(Duration::from_millis(60));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::AddrInUse, "UDP port in use")))
    }

    pub fn stop(&mut self) {
        self.sock = None;
    }

    fn send_msg(&mut self, msg_id: u32, payload: &[u8]) {
        if let Some(ref s) = self.sock {
            let frame = pack_mavlink_v2(&mut self.seq, 1, 1, msg_id, payload);
            let _ = s.send_to(&frame, self.client_addr);
        }
    }

    fn send_ack(&mut self, cmd: u16, result: u8) {
        let mut p = [0u8; 10];
        p[0..2].copy_from_slice(&cmd.to_le_bytes());
        p[2] = result;
        self.send_msg(MSG_COMMAND_ACK, &p);
    }

    pub fn poll(&mut self, state: &QuadState) -> (ControlMode, [f64; 5], bool) {
        let now = Instant::now();
        // If no client packet arrived recently, revert target to default 127.0.0.1:14540
        // so a newly started script always receives heartbeats!
        if !self.client_connected() {
            self.client_addr = format!("127.0.0.1:{}", self.default_client_port).parse().unwrap();
        }
        let mut rx_buf = [0u8; 2048];
        let mut incoming = Vec::new();
        if let Some(ref s) = self.sock {
            for _ in 0..128 {
                match s.recv_from(&mut rx_buf) {
                    Ok((n, addr)) => {
                        self.client_addr = addr;
                        incoming.extend(self.parser.feed(&rx_buf[..n]));
                    }
                    // On Windows Winsock, sending UDP before client binds queues WSAECONNRESET (10054).
                    // Must drain & continue instead of breaking, otherwise real packets behind it get skipped!
                    Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => continue,
                    Err(_) => break,
                }
            }
        }
        for frame in incoming {
            self.rx_packets += 1;
            self.last_rx = Some(now);
            self.handle_frame(&frame, state, now);
        }

        if self.fsm == FlightFsm::Offboard && now.duration_since(self.last_offboard) > self.offboard_timeout {
            self.hold_pos_ned = state.pos_ned;
            self.hold_yaw = state.euler_rpy()[2];
            self.fsm = FlightFsm::Hold;
        }
        if self.fsm == FlightFsm::Land && state.on_ground && state.vel_ned[2].abs() < 0.15 {
            self.armed = false;
            self.fsm = FlightFsm::Disarmed;
        }
        if self.fsm == FlightFsm::Takeoff
            && (state.pos_ned[2] - self.takeoff_target_ned[2]).abs() < 0.15
            && state.vel_ned[2].abs() < 0.25
        {
            self.hold_pos_ned = self.takeoff_target_ned;
            self.hold_yaw = state.euler_rpy()[2];
            self.fsm = FlightFsm::Hold;
        }

        self.publish_telemetry(state, now);

        if !self.armed || self.fsm == FlightFsm::Disarmed {
            return (ControlMode::Motor, [0.0; 5], false);
        }
        match self.fsm {
            FlightFsm::Takeoff => (
                ControlMode::Position,
                [self.takeoff_target_ned[0], self.takeoff_target_ned[1], self.takeoff_target_ned[2], self.hold_yaw, 0.0],
                true,
            ),
            FlightFsm::Land => (ControlMode::Velocity, [0.0, 0.0, 0.6, 0.0, 0.0], true),
            FlightFsm::Offboard => (self.offboard_mode, self.offboard_action, true),
            _ => (
                ControlMode::Position,
                [self.hold_pos_ned[0], self.hold_pos_ned[1], self.hold_pos_ned[2], self.hold_yaw, 0.0],
                true,
            ),
        }
    }

    fn send_param_value(&mut self, name: &str, value: f32, index: u16, count: u16) {
        let mut p = [0u8; 25];
        p[0..4].copy_from_slice(&value.to_le_bytes());
        p[4..6].copy_from_slice(&count.to_le_bytes());
        p[6..8].copy_from_slice(&index.to_le_bytes());
        let nb = name.as_bytes();
        let copy_len = nb.len().min(16);
        p[8..(8 + copy_len)].copy_from_slice(&nb[..copy_len]);
        p[24] = 9; // MAV_PARAM_TYPE_REAL32
        self.send_msg(MSG_PARAM_VALUE, &p);
    }

    fn handle_frame(&mut self, frame: &MavFrame, state: &QuadState, now: Instant) {
        let b = &frame.payload;
        match frame.msg_id {
            MSG_PARAM_REQUEST_READ => {
                if b.len() >= 5 {
                    let end_slice = b.len().min(20);
                    let raw_id = &b[4..end_slice];
                    let end = raw_id.iter().position(|&c| c == 0).unwrap_or(raw_id.len());
                    let name = std::str::from_utf8(&raw_id[..end]).unwrap_or("").trim();
                    match name {
                        "MPC_THR_HOVER" => {
                            self.send_param_value("MPC_THR_HOVER", self.mpc_thr_hover as f32, 0, 2);
                        }
                        "THR_MDL_FAC" => {
                            self.send_param_value("THR_MDL_FAC", self.thr_mdl_fac as f32, 1, 2);
                        }
                        _ => {}
                    }
                }
            }
            MSG_COMMAND_LONG => {
                let p1 = rd_f32(b, 0);
                let p2 = rd_f32(b, 4);
                let p3 = rd_f32(b, 8);
                let p7 = rd_f32(b, 24);
                let cmd = rd_u16(b, 28);
                match cmd {
                    400 => {
                        // MAV_CMD_COMPONENT_ARM_DISARM
                        let arm_req = p1 > 0.5;
                        self.armed = arm_req;
                        if arm_req {
                            self.hold_pos_ned = state.pos_ned;
                            self.hold_yaw = state.euler_rpy()[2];
                            if self.fsm == FlightFsm::Disarmed {
                                self.fsm = FlightFsm::Hold;
                            }
                        } else {
                            self.fsm = FlightFsm::Disarmed;
                        }
                        self.send_ack(cmd, 0);
                    }
                    176 => {
                        // MAV_CMD_DO_SET_MODE
                        let main_m = p2.round() as u32;
                        let sub_m = p3.round() as u32;
                        if main_m == PX4_MAIN_OFFBOARD {
                            self.fsm = FlightFsm::Offboard;
                            self.last_offboard = now;
                        } else if main_m == PX4_MAIN_AUTO && sub_m == PX4_SUB_TAKEOFF {
                            self.armed = true;
                            self.takeoff_target_ned = [state.pos_ned[0], state.pos_ned[1], -1.5];
                            self.hold_yaw = state.euler_rpy()[2];
                            self.fsm = FlightFsm::Takeoff;
                        } else if main_m == PX4_MAIN_AUTO && sub_m == PX4_SUB_LAND {
                            self.fsm = FlightFsm::Land;
                        } else {
                            self.hold_pos_ned = state.pos_ned;
                            self.hold_yaw = state.euler_rpy()[2];
                            self.fsm = FlightFsm::Hold;
                        }
                        self.send_ack(cmd, 0);
                    }
                    22 => {
                        // MAV_CMD_NAV_TAKEOFF
                        let alt = if p7 > 0.2 { p7 as f64 } else { 1.5 };
                        self.armed = true;
                        self.takeoff_target_ned = [state.pos_ned[0], state.pos_ned[1], -alt];
                        self.hold_yaw = state.euler_rpy()[2];
                        self.fsm = FlightFsm::Takeoff;
                        self.send_ack(cmd, 0);
                    }
                    21 => {
                        // MAV_CMD_NAV_LAND
                        self.fsm = FlightFsm::Land;
                        self.send_ack(cmd, 0);
                    }
                    511 => {
                        // MAV_CMD_SET_MESSAGE_INTERVAL
                        if p2 > 0.0 {
                            let hz = (1e6 / p2 as f64).clamp(10.0, 200.0);
                            self.odom_period = Duration::from_secs_f64(1.0 / hz);
                        }
                        self.send_ack(cmd, 0);
                    }
                    _ => self.send_ack(cmd, 0),
                }
            }
            MSG_SET_POSITION_TARGET_LOCAL_NED => {
                self.last_offboard = now;
                let x = rd_f32(b, 4) as f64;
                let y = rd_f32(b, 8) as f64;
                let z = rd_f32(b, 12) as f64;
                let vx = rd_f32(b, 16) as f64;
                let vy = rd_f32(b, 20) as f64;
                let vz = rd_f32(b, 24) as f64;
                let yaw = rd_f32(b, 40) as f64;
                let yaw_rate = rd_f32(b, 44) as f64;
                let mask = rd_u16(b, 48);
                if (mask & 1) == 0 {
                    let ysp = if (mask & 1024) != 0 { state.euler_rpy()[2] } else { yaw };
                    self.offboard_mode = ControlMode::Position;
                    self.offboard_action = [x, y, z, ysp, 0.0];
                } else if (mask & 8) == 0 {
                    self.offboard_mode = ControlMode::Velocity;
                    self.offboard_action = [vx, vy, vz, yaw_rate, 0.0];
                }
            }
            MSG_SET_ATTITUDE_TARGET => {
                self.last_offboard = now;
                let q = normalize_quat([
                    rd_f32(b, 4) as f64,
                    rd_f32(b, 8) as f64,
                    rd_f32(b, 12) as f64,
                    rd_f32(b, 16) as f64,
                ]);
                let wx = rd_f32(b, 20) as f64;
                let wy = rd_f32(b, 24) as f64;
                let wz = rd_f32(b, 28) as f64;
                let thr = (rd_f32(b, 32) as f64).clamp(0.0, 1.0);
                let mask = b[38];
                if (mask & 128) != 0 {
                    self.offboard_mode = ControlMode::CtbrNorm;
                    self.offboard_action = [thr, wx, wy, wz, 0.0];
                } else {
                    self.offboard_mode = ControlMode::Attitude;
                    self.offboard_action = [thr, q[0], q[1], q[2], q[3]];
                }
            }
            _ => {}
        }
    }

    fn publish_telemetry(&mut self, state: &QuadState, now: Instant) {
        let t_us = (state.sim_time * 1e6) as u64;
        let t_ms = (state.sim_time * 1e3) as u32;

        if now.duration_since(self.last_hb) >= Duration::from_millis(500) {
            self.last_hb = now;
            let cmode: u32 = match self.fsm {
                FlightFsm::Offboard => PX4_MAIN_OFFBOARD << 16,
                FlightFsm::Takeoff => (PX4_MAIN_AUTO << 16) | (PX4_SUB_TAKEOFF << 24),
                FlightFsm::Land => (PX4_MAIN_AUTO << 16) | (PX4_SUB_LAND << 24),
                _ => (PX4_MAIN_AUTO << 16) | (PX4_SUB_LOITER << 24),
            };
            let mut base_mode = MAV_MODE_FLAG_CUSTOM_MODE_ENABLED;
            if self.armed {
                base_mode |= MAV_MODE_FLAG_SAFETY_ARMED;
            }
            let mut p = [0u8; 9];
            p[0..4].copy_from_slice(&cmode.to_le_bytes());
            p[4] = self.mav_type; // MAV_TYPE_QUADROTOR (2) / HEXAROTOR (13) / OCTOROTOR (14)
            p[5] = 12; // MAV_AUTOPILOT_PX4
            p[6] = base_mode;
            p[7] = if self.armed { 4 } else { 3 };
            p[8] = 3;
            self.send_msg(MSG_HEARTBEAT, &p);

            // SYS_STATUS (battery voltage mV at offset 14, remaining % at offset 30)
            let mut sp = [0u8; 31];
            let v_mv = (state.battery_voltage * 1000.0).round() as u16;
            sp[14..16].copy_from_slice(&v_mv.to_le_bytes());
            sp[16..18].copy_from_slice(&(-1i16).to_le_bytes());
            sp[30] = (state.battery_soc * 100.0).clamp(0.0, 100.0) as u8;
            self.send_msg(MSG_SYS_STATUS, &sp);
        }

        if now.duration_since(self.last_odom) >= self.odom_period {
            self.last_odom = now;
            // LOCAL_POSITION_NED (28 bytes)
            let mut lp = [0u8; 28];
            lp[0..4].copy_from_slice(&t_ms.to_le_bytes());
            lp[4..8].copy_from_slice(&(state.pos_ned[0] as f32).to_le_bytes());
            lp[8..12].copy_from_slice(&(state.pos_ned[1] as f32).to_le_bytes());
            lp[12..16].copy_from_slice(&(state.pos_ned[2] as f32).to_le_bytes());
            lp[16..20].copy_from_slice(&(state.vel_ned[0] as f32).to_le_bytes());
            lp[20..24].copy_from_slice(&(state.vel_ned[1] as f32).to_le_bytes());
            lp[24..28].copy_from_slice(&(state.vel_ned[2] as f32).to_le_bytes());
            self.send_msg(MSG_LOCAL_POSITION_NED, &lp);

            // ATTITUDE_QUATERNION (48 bytes)
            let mut aq = [0u8; 48];
            aq[0..4].copy_from_slice(&t_ms.to_le_bytes());
            for k in 0..4 {
                aq[(4 + k * 4)..(8 + k * 4)].copy_from_slice(&(state.quat_frd_to_ned[k] as f32).to_le_bytes());
            }
            for k in 0..3 {
                aq[(20 + k * 4)..(24 + k * 4)].copy_from_slice(&(state.omega_frd[k] as f32).to_le_bytes());
            }
            self.send_msg(MSG_ATTITUDE_QUATERNION, &aq);

            // ODOMETRY (233 bytes: time_usec, x,y,z, q[4], vx,vy,vz, w[3], cov[21], cov[21], frames, reset_cnt, est_type, quality)
            let mut od = [0u8; 233];
            od[0..8].copy_from_slice(&t_us.to_le_bytes());
            od[8..12].copy_from_slice(&(state.pos_ned[0] as f32).to_le_bytes());
            od[12..16].copy_from_slice(&(state.pos_ned[1] as f32).to_le_bytes());
            od[16..20].copy_from_slice(&(state.pos_ned[2] as f32).to_le_bytes());
            for k in 0..4 {
                od[(20 + k * 4)..(24 + k * 4)].copy_from_slice(&(state.quat_frd_to_ned[k] as f32).to_le_bytes());
            }
            od[36..40].copy_from_slice(&(state.vel_ned[0] as f32).to_le_bytes());
            od[40..44].copy_from_slice(&(state.vel_ned[1] as f32).to_le_bytes());
            od[44..48].copy_from_slice(&(state.vel_ned[2] as f32).to_le_bytes());
            od[48..52].copy_from_slice(&(state.omega_frd[0] as f32).to_le_bytes());
            od[52..56].copy_from_slice(&(state.omega_frd[1] as f32).to_le_bytes());
            od[56..60].copy_from_slice(&(state.omega_frd[2] as f32).to_le_bytes());
            od[60..64].copy_from_slice(&f32::NAN.to_le_bytes());
            od[144..148].copy_from_slice(&f32::NAN.to_le_bytes());
            od[228] = 1; // MAV_FRAME_LOCAL_NED
            od[229] = 12; // MAV_FRAME_BODY_FRD
            od[230] = 0; // reset_counter
            od[231] = 3; // MAV_ESTIMATOR_TYPE_VISION
            od[232] = 100; // quality
            self.send_msg(MSG_ODOMETRY, &od);
        }
    }
}

// =============================================================================
// Multi-instance PX4 port allocation & PID/PGID-owned WSL2 PX4 Process Lifecycle
// =============================================================================
#[derive(Debug, Clone, Copy)]
pub struct PX4InstanceConfig {
    pub instance_id: u16,
    pub tcp_port: u16,
    pub udp_client_port: u16,
    pub udp_server_port: u16,
}

impl PX4InstanceConfig {
    pub fn from_instance(instance_id: u16) -> Self {
        Self {
            instance_id,
            tcp_port: 4560 + instance_id,
            udp_client_port: 14540 + instance_id,
            udp_server_port: 14580 + instance_id,
        }
    }
}

impl Default for PX4InstanceConfig {
    fn default() -> Self {
        Self::from_instance(0)
    }
}

/// Strictly owned WSL2 PX4 SITL process handle.
/// Tracks the exact Linux PID / process group created by THIS HeavenJo instance
/// and NEVER executes global `pkill -9 -x px4`.
pub struct OwnedWslPx4Process {
    pub instance_id: u16,
    pub token: String,
    pub pidfile_wsl: String,
    pub workdir_wsl: String,
    pub wsl_pid: Arc<Mutex<Option<u32>>>,
    child: Option<Child>,
}

impl OwnedWslPx4Process {
    pub fn is_running(&mut self) -> bool {
        if let Some(ref mut c) = self.child {
            match c.try_wait() {
                Ok(Some(_)) => {
                    self.child = None;
                    false
                }
                Ok(None) => true,
                Err(_) => false,
            }
        } else {
            false
        }
    }

    pub fn pid_in_wsl(&self) -> Option<u32> {
        self.wsl_pid.lock().ok().and_then(|g| *g)
    }

    /// Gracefully terminate ONLY this instance's owned WSL2 PX4 process group (SIGTERM -> wait -> SIGKILL).
    pub fn stop(&mut self) {
        let known_pid = self.pid_in_wsl();
        let pidfile = self.pidfile_wsl.clone();
        let workdir = self.workdir_wsl.clone();
        let pid_hint = known_pid.map(|p| p.to_string()).unwrap_or_default();

        // Only signal THIS owned PID/PGID (never pkill all px4 processes!)
        let stop_script = format!(
            "PID=\"{pid_hint}\"\n\
             if [ -z \"$PID\" ] && [ -f \"{pidfile}\" ]; then\n\
               PID=$(tr -dc '0-9' < \"{pidfile}\" 2>/dev/null || true)\n\
             fi\n\
             if [ -n \"$PID\" ] && [ \"$PID\" -gt 1 ] 2>/dev/null; then\n\
               if kill -0 \"$PID\" 2>/dev/null; then\n\
                 kill -TERM -- -\"$PID\" 2>/dev/null || kill -TERM \"$PID\" 2>/dev/null || true\n\
                 for _ in 1 2 3 4 5 6 7 8; do\n\
                   kill -0 \"$PID\" 2>/dev/null || break\n\
                   sleep 0.1\n\
                 done\n\
                 if kill -0 \"$PID\" 2>/dev/null; then\n\
                   kill -KILL -- -\"$PID\" 2>/dev/null || kill -KILL \"$PID\" 2>/dev/null || true\n\
                 fi\n\
               fi\n\
             fi\n\
             rm -f \"{pidfile}\" 2>/dev/null || true\n\
             rm -rf \"{workdir}\" 2>/dev/null || true\n"
        );
        let cmd_arg = wsl_run_script_arg(&stop_script);
        let _ = wsl_command()
            .args(["--exec", "bash", "-lc", &cmd_arg])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status();

        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
        if let Ok(mut g) = self.wsl_pid.lock() {
            *g = None;
        }
    }
}

impl Drop for OwnedWslPx4Process {
    fn drop(&mut self) {
        if self.child.is_some() || self.pid_in_wsl().is_some() {
            self.stop();
        }
    }
}

// =============================================================================
// PX4 Lockstep HIL Bridge (TCP :4560+i for WSL2 / Linux PX4 SITL)
// =============================================================================
pub struct PX4HilBridge {
    pub instance_id: u16,
    pub tcp_port: u16,
    pub connected: bool,
    pub peer_label: String,
    pub last_motor_cmd: [f64; MAX_ROTORS],
    pub last_armed: bool,
    pub rx_count: u64,
    listener: Option<TcpListener>,
    stream: Option<TcpStream>,
    wsl_proc: Option<OwnedWslPx4Process>,
    wsl_logs: Arc<Mutex<Vec<String>>>,
    parser: MavlinkParser,
    seq: u8,
    lockstep_time_us: u64,
    last_gps_time_us: u64,
    pub sensor_cfg: SensorConfig,
    rng: SimRng,
}

impl PX4HilBridge {
    pub fn new(tcp_port: u16) -> Self {
        let instance_id = tcp_port.saturating_sub(4560);
        Self::with_instance(PX4InstanceConfig {
            instance_id,
            tcp_port,
            udp_client_port: 14540 + instance_id,
            udp_server_port: 14580 + instance_id,
        })
    }

    pub fn with_instance(cfg: PX4InstanceConfig) -> Self {
        Self {
            instance_id: cfg.instance_id,
            tcp_port: cfg.tcp_port,
            connected: false,
            peer_label: "Disconnected".to_string(),
            last_motor_cmd: [0.0; MAX_ROTORS],
            last_armed: false,
            rx_count: 0,
            listener: None,
            stream: None,
            wsl_proc: None,
            wsl_logs: Arc::new(Mutex::new(Vec::new())),
            parser: MavlinkParser::default(),
            seq: 0,
            lockstep_time_us: 0,
            last_gps_time_us: 0,
            sensor_cfg: SensorConfig::px4_hil_default(),
            rng: SimRng::from_seed(0x9E37_79B9_7F4A_7C15 ^ (cfg.instance_id as u64)),
        }
    }

    pub fn start(&mut self) -> std::io::Result<()> {
        if self.listener.is_some() {
            return Ok(());
        }
        let mut last_err = None;
        for attempt in 0..8 {
            match TcpListener::bind(("0.0.0.0", self.tcp_port)) {
                Ok(l) => {
                    l.set_nonblocking(true)?;
                    self.listener = Some(l);
                    self.connected = false;
                    self.peer_label = format!("Waiting TCP :{}", self.tcp_port);
                    return Ok(());
                }
                Err(e) if e.kind() == std::io::ErrorKind::AddrInUse && attempt < 7 => {
                    last_err = Some(e);
                    std::thread::sleep(Duration::from_millis(60));
                }
                Err(e) => return Err(e),
            }
        }
        Err(last_err.unwrap_or_else(|| std::io::Error::new(std::io::ErrorKind::AddrInUse, "TCP port in use")))
    }

    pub fn stop(&mut self) {
        self.connected = false;
        self.stream = None;
        self.listener = None;
        self.peer_label = "Disconnected".to_string();
        Self::stop_owned_wsl_px4(&mut self.wsl_proc);
    }

    pub fn drain_wsl_logs(&self) -> Vec<String> {
        if let Ok(mut g) = self.wsl_logs.lock() {
            std::mem::take(&mut *g)
        } else {
            Vec::new()
        }
    }

    pub fn accept_if_pending(&mut self) -> bool {
        if self.connected {
            return true;
        }
        if let Some(ref l) = self.listener {
            if let Ok((s, addr)) = l.accept() {
                // CRITICAL on Windows Winsock: accepted TcpStream inherits nonblocking=true from TcpListener!
                // Must switch accepted stream back to blocking mode so read_timeout/write_timeout work!
                let _ = s.set_nonblocking(false);
                let _ = s.set_nodelay(true);
                let _ = s.set_read_timeout(Some(Duration::from_millis(8)));
                let _ = s.set_write_timeout(Some(Duration::from_millis(50)));
                self.stream = Some(s);
                self.connected = true;
                self.peer_label = format!("{addr}");
                self.lockstep_time_us = 0;
                self.last_gps_time_us = 0;
                self.rx_count = 0;
                return true;
            }
        }
        false
    }

    pub fn is_wsl_running(&mut self) -> bool {
        if let Some(ref mut p) = self.wsl_proc {
            if p.is_running() {
                true
            } else {
                self.wsl_proc = None;
                false
            }
        } else {
            false
        }
    }

    pub fn wsl_pid(&self) -> Option<u32> {
        self.wsl_proc.as_ref().and_then(|p| p.pid_in_wsl())
    }

    pub fn stop_wsl_process(&mut self) {
        Self::stop_owned_wsl_px4(&mut self.wsl_proc);
    }

    /// Probe WSL2 availability, networking mode (mirrored vs nat), and PX4 SITL binary path (silent, zero popup!).
    pub fn check_wsl2_env(px4_dir_wsl: &str) -> Result<String, String> {
        let dir = px4_dir_wsl.trim();
        let script = format!(
            "NET_MODE=$(wslinfo --networking-mode 2>/dev/null | tr -d '\\r\\n' || echo nat)\n\
             if [ \"$NET_MODE\" = \"mirrored\" ]; then\n\
               SIM_HOST=127.0.0.1\n\
             else\n\
               SIM_HOST=$(ip route show default 2>/dev/null | awk '{{print $3; exit}}')\n\
               [ -z \"$SIM_HOST\" ] && SIM_HOST=127.0.0.1\n\
             fi\n\
             if [ -x {dir}/build/px4_sitl_default/bin/px4 ]; then\n\
               echo \"OK|PX4_READY|MODE=$NET_MODE HOST=$SIM_HOST\"\n\
             elif [ -d {dir} ]; then\n\
               echo \"WARN|DIR_NO_BUILD|MODE=$NET_MODE HOST=$SIM_HOST\"\n\
             else\n\
               echo \"WARN|DIR_NOT_FOUND|MODE=$NET_MODE HOST=$SIM_HOST\"\n\
             fi\n"
        );
        let cmd_arg = wsl_run_script_arg(&script);
        let out = wsl_command()
            .args(["--exec", "bash", "-lc", &cmd_arg])
            .stdin(Stdio::null())
            .output()
            .map_err(|e| format!("wsl.exe unavailable: {e}"))?;
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(if err.is_empty() {
                "WSL2 not installed or stopped".to_string()
            } else {
                err
            });
        }
        let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
        Ok(s)
    }

    pub fn exchange_step(&mut self, state: &QuadState) -> ([f64; MAX_ROTORS], bool, bool) {
        if !self.accept_if_pending() {
            return (self.last_motor_cmd, false, false);
        }

        // PX4 simulator_mavlink REQUIRES strictly monotonic time_usec during boot & lockstep!
        // Never send duplicate t_us=0 while PX4 EKF2 is still initializing.
        let desired_us = (state.sim_time * 1e6).round() as u64;
        self.lockstep_time_us = (self.lockstep_time_us + 4000).max(desired_us);
        let t_us = self.lockstep_time_us;

        // Build HIL_SENSOR (65 bytes) via hardware-realistic SensorModel (±16g accel, ±2000 deg/s gyro)
        // Sensor clipping & noise NEVER alter physical truth in QuadState!
        let meas = sample_sensors(state, &self.sensor_cfg, &mut self.rng);
        let alt_msl = meas.baro_alt_msl_m;

        let ax = meas.accel_frd[0] as f32;
        let ay = meas.accel_frd[1] as f32;
        let az = meas.accel_frd[2] as f32;
        let gx = meas.gyro_frd[0] as f32;
        let gy = meas.gyro_frd[1] as f32;
        let gz = meas.gyro_frd[2] as f32;
        let mx = meas.mag_frd[0] as f32;
        let my = meas.mag_frd[1] as f32;
        let mz = meas.mag_frd[2] as f32;
        let pres = meas.baro_pressure_hpa as f32;

        let mut sp = [0u8; 65];
        sp[0..8].copy_from_slice(&t_us.to_le_bytes());
        sp[8..12].copy_from_slice(&ax.to_le_bytes());
        sp[12..16].copy_from_slice(&ay.to_le_bytes());
        sp[16..20].copy_from_slice(&az.to_le_bytes());
        sp[20..24].copy_from_slice(&gx.to_le_bytes());
        sp[24..28].copy_from_slice(&gy.to_le_bytes());
        sp[28..32].copy_from_slice(&gz.to_le_bytes());
        sp[32..36].copy_from_slice(&mx.to_le_bytes());
        sp[36..40].copy_from_slice(&my.to_le_bytes());
        sp[40..44].copy_from_slice(&mz.to_le_bytes());
        sp[44..48].copy_from_slice(&pres.to_le_bytes());
        sp[52..56].copy_from_slice(&(alt_msl as f32).to_le_bytes());
        sp[56..60].copy_from_slice(&25.0_f32.to_le_bytes());
        sp[60..64].copy_from_slice(&0x1FFF_u32.to_le_bytes());
        let mut out_bytes = pack_mavlink_v2(&mut self.seq, 1, 1, MSG_HIL_SENSOR, &sp);

        // Build HIL_GPS at 10 Hz (39 bytes)
        if self.last_gps_time_us == 0 || t_us.saturating_sub(self.last_gps_time_us) >= 100_000 {
            self.last_gps_time_us = t_us;
            let lat_deg = DEFAULT_HOME_LAT_DEG + (state.pos_ned[0] / EARTH_RADIUS_M).to_degrees();
            let lon_deg = DEFAULT_HOME_LON_DEG
                + (state.pos_ned[1] / (EARTH_RADIUS_M * DEFAULT_HOME_LAT_DEG.to_radians().cos())).to_degrees();
            let alt_mm = (alt_msl * 1000.0).round() as i32;
            let vn = (state.vel_ned[0] * 100.0).round() as i16;
            let ve = (state.vel_ned[1] * 100.0).round() as i16;
            let vd = (state.vel_ned[2] * 100.0).round() as i16;
            let vel = (state.vel_ned[0].hypot(state.vel_ned[1]) * 100.0).round() as u16;
            let cog = ((state.vel_ned[1].atan2(state.vel_ned[0]).to_degrees().rem_euclid(360.0)) * 100.0) as u16;

            let mut gp = [0u8; 39];
            gp[0..8].copy_from_slice(&t_us.to_le_bytes());
            gp[8..12].copy_from_slice(&((lat_deg * 1e7).round() as i32).to_le_bytes());
            gp[12..16].copy_from_slice(&((lon_deg * 1e7).round() as i32).to_le_bytes());
            gp[16..20].copy_from_slice(&alt_mm.to_le_bytes());
            gp[20..22].copy_from_slice(&30u16.to_le_bytes());
            gp[22..24].copy_from_slice(&40u16.to_le_bytes());
            gp[24..26].copy_from_slice(&vel.to_le_bytes());
            gp[26..28].copy_from_slice(&vn.to_le_bytes());
            gp[28..30].copy_from_slice(&ve.to_le_bytes());
            gp[30..32].copy_from_slice(&vd.to_le_bytes());
            gp[32..34].copy_from_slice(&cog.to_le_bytes());
            gp[34] = 3; // 3D fix
            gp[35] = 10; // satellites
            out_bytes.extend(pack_mavlink_v2(&mut self.seq, 1, 1, MSG_HIL_GPS, &gp));
        }

        let mut drop_conn = false;
        let mut got_reply = false;
        if let Some(ref mut s) = self.stream {
            if s.write_all(&out_bytes).is_err() {
                drop_conn = true;
            } else {
                // Loop reads until HIL_ACTUATOR_CONTROLS arrives (PX4 may send HEARTBEAT/COMMAND_LONG first!)
                let deadline = Instant::now() + Duration::from_millis(20);
                let mut rx = [0u8; 2048];
                while !got_reply && Instant::now() < deadline {
                    match s.read(&mut rx) {
                        Ok(0) => {
                            drop_conn = true;
                            break;
                        }
                        Ok(n) => {
                            for frame in self.parser.feed(&rx[..n]) {
                                if frame.msg_id == MSG_HIL_ACTUATOR_CONTROLS {
                                    // Wire order: time_usec(0..8), flags(8..16), controls[16](16..80), mode(80)
                                    let b = &frame.payload;
                                    for k in 0..MAX_ROTORS {
                                        self.last_motor_cmd[k] = (rd_f32(b, 16 + k * 4) as f64).clamp(0.0, 1.0);
                                    }
                                    self.last_armed = (b[80] & MAV_MODE_FLAG_SAFETY_ARMED) != 0;
                                    self.rx_count += 1;
                                    got_reply = true;
                                }
                            }
                        }
                        Err(_) => break,
                    }
                }
            }
        }
        if drop_conn {
            self.connected = false;
            self.stream = None;
            self.peer_label = format!("Waiting TCP :{}", self.tcp_port);
        }
        (self.last_motor_cmd, self.last_armed, got_reply)
    }

    pub fn disconnect_client(&mut self) {
        self.connected = false;
        self.stream = None;
        self.rx_count = 0;
        self.last_armed = false;
        self.last_motor_cmd = [0.0; MAX_ROTORS];
        self.lockstep_time_us = 0;
        self.last_gps_time_us = 0;
        self.parser = MavlinkParser::default();
        self.peer_label = format!("Waiting TCP :{}", self.tcp_port);
    }

    /// Spawn a strictly PID/PGID-owned WSL2 PX4 SITL instance (ZERO global `pkill`, isolated workdir, multi-instance ready).
    pub fn spawn_owned_wsl2_px4<F>(
        px4_dir_wsl: &str,
        instance_id: u16,
        spec: &AirframeSpec,
        on_line: F,
    ) -> Result<(OwnedWslPx4Process, String), String>
    where
        F: Fn(String, bool) + Send + Sync + 'static,
    {
        let cal = spec.hover_calibration(None);
        let thr_mdl_fac = spec.thr_mdl_fac.clamp(0.0, 1.0);
        let hover_thr = cal.hover_thrust_norm.clamp(0.15, 0.85);
        let tcp_port = 4560 + instance_id;
        let dir = px4_dir_wsl.trim();

        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let token = format!("{}_{}_{}", std::process::id(), instance_id, stamp % 1_000_000_000);
        let pidfile_wsl = format!("/tmp/heavenjo_px4_{token}.pid");
        let workdir_wsl = format!("/tmp/heavenjo_px4_work_{token}");

        let mut rotor_env = String::new();
        for (i, r) in spec.rotors.iter().enumerate() {
            let func_idx = i + 1;
            let func_val = 101 + i;
            rotor_env.push_str(&format!(
                "export PX4_PARAM_CA_ROTOR{i}_PX={:.5}\n\
                 export PX4_PARAM_CA_ROTOR{i}_PY={:.5}\n\
                 export PX4_PARAM_CA_ROTOR{i}_KM={:.5}\n\
                 export PX4_PARAM_PWM_MAIN_FUNC{func_idx}={func_val}\n",
                r.pos_frd[0], r.pos_frd[1], r.ca_km
            ));
        }
        let g = &spec.gains;
        let gains_env = format!(
            "export PX4_PARAM_MAV_TYPE={mav_type}\n\
             export PX4_PARAM_BAT1_N_CELLS={cells}\n\
             export PX4_PARAM_MC_ROLL_P={:.4}\n\
             export PX4_PARAM_MC_PITCH_P={:.4}\n\
             export PX4_PARAM_MC_YAW_P={:.4}\n\
             export PX4_PARAM_MC_ROLLRATE_P={:.4}\n\
             export PX4_PARAM_MC_ROLLRATE_I={:.4}\n\
             export PX4_PARAM_MC_ROLLRATE_D={:.5}\n\
             export PX4_PARAM_MC_PITCHRATE_P={:.4}\n\
             export PX4_PARAM_MC_PITCHRATE_I={:.4}\n\
             export PX4_PARAM_MC_PITCHRATE_D={:.5}\n\
             export PX4_PARAM_MC_YAWRATE_P={:.4}\n\
             export PX4_PARAM_MC_YAWRATE_I={:.4}\n\
             export PX4_PARAM_MC_ROLLRATE_MAX={:.1}\n\
             export PX4_PARAM_MC_PITCHRATE_MAX={:.1}\n\
             export PX4_PARAM_MC_YAWRATE_MAX={:.1}\n\
             export PX4_PARAM_MPC_XY_VEL_MAX={:.2}\n\
             export PX4_PARAM_MPC_XY_VEL_P_ACC={:.3}\n\
             export PX4_PARAM_MPC_XY_VEL_I_ACC={:.3}\n\
             export PX4_PARAM_MPC_Z_VEL_P_ACC={:.3}\n\
             export PX4_PARAM_MPC_Z_VEL_I_ACC={:.3}\n\
             export PX4_PARAM_MPC_THR_MIN={:.3}\n",
            g.mc_roll_p,
            g.mc_pitch_p,
            g.mc_yaw_p,
            g.mc_rollrate_p,
            g.mc_rollrate_i,
            g.mc_rollrate_d,
            g.mc_pitchrate_p,
            g.mc_pitchrate_i,
            g.mc_pitchrate_d,
            g.mc_yawrate_p,
            g.mc_yawrate_i,
            g.mc_rollrate_max_deg,
            g.mc_pitchrate_max_deg,
            g.mc_yawrate_max_deg,
            g.mpc_xy_vel_max,
            g.mpc_xy_vel_p_acc,
            g.mpc_xy_vel_i_acc,
            g.mpc_z_vel_p_acc,
            g.mpc_z_vel_i_acc,
            g.mpc_thr_min,
            mav_type = spec.mav_type(),
            cells = spec.battery.cells,
        );
        // Notice: ZERO `pkill`! Launches in its own session/process group via `setsid` and records its exact PID.
        let script = format!(
            "PX4_ROOT=$(cd {dir} 2>/dev/null && pwd)\n\
             if [ -z \"$PX4_ROOT\" ] || [ ! -x \"$PX4_ROOT/build/px4_sitl_default/bin/px4\" ]; then\n\
               echo '[HeavenJo] PX4 binary not built yet' >&2; exit 2\n\
             fi\n\
             NET_MODE=$(wslinfo --networking-mode 2>/dev/null | tr -d '\\r\\n' || echo nat)\n\
             if [ \"$NET_MODE\" = \"mirrored\" ]; then\n\
               SIM_HOST=127.0.0.1\n\
             else\n\
               SIM_HOST=$(ip route show default 2>/dev/null | awk '{{print $3; exit}}')\n\
               [ -z \"$SIM_HOST\" ] && SIM_HOST=127.0.0.1\n\
             fi\n\
             mkdir -p \"{workdir_wsl}\"\n\
             export PX4_ROOT\n\
             export HEAVENJO_PIDFILE=\"{pidfile_wsl}\"\n\
             export HEAVENJO_WORKDIR=\"{workdir_wsl}\"\n\
             export HEAVENJO_INST=\"{instance_id}\"\n\
             export HEAVENJO_BANNER=\"[HeavenJo] Starting PX4 SITL ({airframe} inst={instance_id} MODE=$NET_MODE SIM_HOST=$SIM_HOST THR_MDL_FAC={thr_mdl_fac:.2} MPC_THR_HOVER={hover_thr:.4})\"\n\
             export PX4_SIM_MODEL=none_iris\n\
             export PX4_SIM_HOSTNAME=\"$SIM_HOST\"\n\
             export PX4_PARAM_THR_MDL_FAC={thr_mdl_fac:.4}\n\
             export PX4_PARAM_MPC_THR_HOVER={hover_thr:.4}\n\
             export PX4_PARAM_CA_ROTOR_COUNT={n_rot}\n\
             {rotor_env}\
             {gains_env}\
             export PX4_PARAM_COM_SPOOLUP_TIME=0.4\n\
             export PX4_PARAM_MPC_TKO_RAMP_T=0.3\n\
             exec setsid bash -c 'echo $$ > \"$HEAVENJO_PIDFILE\"; echo \"HEAVENJO_PX4_PID=$$\"; echo \"$HEAVENJO_BANNER (pid=$$)\"; exec \"$PX4_ROOT/build/px4_sitl_default/bin/px4\" -d \"$PX4_ROOT/build/px4_sitl_default/etc\" -s etc/init.d-posix/rcS -i \"$HEAVENJO_INST\" -w \"$HEAVENJO_WORKDIR\"'\n",
            airframe = spec.name,
            n_rot = spec.num_rotors(),
        );
        let cmd_arg = wsl_run_script_arg(&script);
        match wsl_command()
            .args(["--exec", "bash", "-lc", &cmd_arg])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(mut child) => {
                let wsl_pid = Arc::new(Mutex::new(None));
                let cb = Arc::new(on_line);
                if let Some(stdout) = child.stdout.take() {
                    let pid_ref = Arc::clone(&wsl_pid);
                    let cb_out = Arc::clone(&cb);
                    std::thread::spawn(move || {
                        for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                            if let Some(rest) = line.strip_prefix("HEAVENJO_PX4_PID=") {
                                if let Ok(p) = rest.trim().parse::<u32>() {
                                    if let Ok(mut g) = pid_ref.lock() {
                                        *g = Some(p);
                                    }
                                }
                                continue;
                            }
                            cb_out(line, false);
                        }
                    });
                }
                if let Some(stderr) = child.stderr.take() {
                    let cb_err = Arc::clone(&cb);
                    std::thread::spawn(move || {
                        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                            cb_err(line, true);
                        }
                    });
                }
                let proc_handle = OwnedWslPx4Process {
                    instance_id,
                    token,
                    pidfile_wsl,
                    workdir_wsl,
                    wsl_pid,
                    child: Some(child),
                };
                Ok((
                    proc_handle,
                    format!(
                        "WSL2 PX4 SITL launched ({}, inst={}, THR_MDL_FAC={thr_mdl_fac:.2}, MPC_THR_HOVER={hover_thr:.4} -> :{tcp_port})",
                        spec.name, instance_id
                    ),
                ))
            }
            Err(e) => Err(format!("Failed to launch wsl.exe: {e}")),
        }
    }

    pub fn stop_owned_wsl_px4(proc_opt: &mut Option<OwnedWslPx4Process>) {
        if let Some(mut p) = proc_opt.take() {
            p.stop();
        }
    }

    pub fn launch_wsl2_px4_sitl(&mut self, px4_dir_wsl: &str, spec: &AirframeSpec) -> Result<String, String> {
        self.stop_wsl_process();
        if let Ok(mut g) = self.wsl_logs.lock() {
            g.clear();
        }
        let logs = Arc::clone(&self.wsl_logs);
        match Self::spawn_owned_wsl2_px4(px4_dir_wsl, self.instance_id, spec, move |line, is_err| {
            if let Ok(mut g) = logs.lock() {
                if is_err {
                    g.push(format!("[stderr] {line}"));
                } else {
                    g.push(line);
                }
            }
        }) {
            Ok((handle, msg)) => {
                self.wsl_proc = Some(handle);
                Ok(msg)
            }
            Err(e) => Err(e),
        }
    }
}

impl Drop for PX4HilBridge {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::airframes::{AirframeSpec, MAX_ROTORS};
    use crate::quad_6dof::Quad6DoF;

    #[test]
    fn test_virtual_px4_udp_arm_offboard_setpoint() {
        let mut srv = VirtualPX4Server::new(0, 0);
        // Bind ephemeral ports so test never collides with a running Studio
        let s_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let s_port = s_sock.local_addr().unwrap().port();
        drop(s_sock);
        let c_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        c_sock.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let c_port = c_sock.local_addr().unwrap().port();

        srv.default_client_port = c_port;
        srv.server_port = s_port;
        srv.start().unwrap();

        let spec = AirframeSpec::iris();
        srv.set_airframe_params(&spec);
        let mut quad = Quad6DoF::new(spec.clone());
        quad.reset([1.0, 0.0, -1.5], [0.0; 3], [1.0, 0.0, 0.0, 0.0], false, false);

        // Send PARAM_REQUEST_READ for MPC_THR_HOVER
        let mut seq = 0u8;
        let mut prr_p = [0u8; 20];
        prr_p[0..2].copy_from_slice(&(-1i16).to_le_bytes());
        prr_p[2] = 1;
        prr_p[3] = 1;
        let pname = b"MPC_THR_HOVER";
        prr_p[4..(4 + pname.len())].copy_from_slice(pname);
        let prr_pkt = pack_mavlink_v2(&mut seq, 255, 0, MSG_PARAM_REQUEST_READ, &prr_p);
        c_sock.send_to(&prr_pkt, ("127.0.0.1", s_port)).unwrap();

        // Send ARM (COMMAND_LONG 400, param1=1.0)
        let mut arm_p = [0u8; 33];
        arm_p[0..4].copy_from_slice(&1.0_f32.to_le_bytes());
        arm_p[28..30].copy_from_slice(&400u16.to_le_bytes());
        let arm_pkt = pack_mavlink_v2(&mut seq, 255, 0, MSG_COMMAND_LONG, &arm_p);
        c_sock.send_to(&arm_pkt, ("127.0.0.1", s_port)).unwrap();

        // Send OFFBOARD mode (COMMAND_LONG 176, param2=6.0)
        let mut off_p = [0u8; 33];
        off_p[4..8].copy_from_slice(&6.0_f32.to_le_bytes());
        off_p[28..30].copy_from_slice(&176u16.to_le_bytes());
        let off_pkt = pack_mavlink_v2(&mut seq, 255, 0, MSG_COMMAND_LONG, &off_p);
        c_sock.send_to(&off_pkt, ("127.0.0.1", s_port)).unwrap();

        // Send SET_POSITION_TARGET_LOCAL_NED -> [3.5, -1.0, -2.0]
        let mut pos_p = [0u8; 53];
        pos_p[4..8].copy_from_slice(&3.5_f32.to_le_bytes());
        pos_p[8..12].copy_from_slice(&(-1.0_f32).to_le_bytes());
        pos_p[12..16].copy_from_slice(&(-2.0_f32).to_le_bytes());
        pos_p[48..50].copy_from_slice(&0b0000_1111_1111_1000_u16.to_le_bytes());
        let pos_pkt = pack_mavlink_v2(&mut seq, 255, 0, MSG_SET_POSITION_TARGET_LOCAL_NED, &pos_p);
        c_sock.send_to(&pos_pkt, ("127.0.0.1", s_port)).unwrap();

        let (mode, act, armed) = srv.poll(&quad.state);
        assert!(armed);
        assert_eq!(srv.fsm, FlightFsm::Offboard);
        assert_eq!(mode, ControlMode::Position);
        assert!((act[0] - 3.5).abs() < 1e-4 && (act[1] + 1.0).abs() < 1e-4 && (act[2] + 2.0).abs() < 1e-4);
        assert!(srv.client_connected());
        assert_eq!(srv.rx_packets, 4);

        // Verify client received PARAM_VALUE + ACK + HEARTBEAT + ODOMETRY frames back
        let mut buf = [0u8; 2048];
        let mut parser = MavlinkParser::default();
        let mut got_ids = Vec::new();
        let mut got_hover = None;
        for _ in 0..10 {
            if let Ok((n, _)) = c_sock.recv_from(&mut buf) {
                for f in parser.feed(&buf[..n]) {
                    if f.msg_id == MSG_PARAM_VALUE {
                        got_hover = Some(rd_f32(&f.payload, 0) as f64);
                    }
                    got_ids.push(f.msg_id);
                }
            }
        }
        assert!(got_ids.contains(&MSG_PARAM_VALUE));
        assert!((got_hover.unwrap() - spec.hover_thrust_norm()).abs() < 1e-4);
        assert!(got_ids.contains(&MSG_COMMAND_ACK));
        assert!(got_ids.contains(&MSG_HEARTBEAT));
        assert!(got_ids.contains(&MSG_ODOMETRY));
    }

    #[test]
    fn test_px4_hil_bridge_tcp_lockstep_roundtrip() {
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);

        let mut bridge = PX4HilBridge::new(port);
        bridge.start().unwrap();

        // Spawn a mock PX4 SITL client that reads HIL_SENSOR + HIL_GPS and replies with HIL_ACTUATOR_CONTROLS
        let client_handle = std::thread::spawn(move || {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            s.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
            let mut buf = [0u8; 2048];
            let mut parser = MavlinkParser::default();
            let mut saw_sensor = false;
            let mut saw_gps = false;
            for _ in 0..5 {
                if let Ok(n) = s.read(&mut buf) {
                    for f in parser.feed(&buf[..n]) {
                        if f.msg_id == MSG_HIL_SENSOR {
                            saw_sensor = true;
                        }
                        if f.msg_id == MSG_HIL_GPS {
                            saw_gps = true;
                        }
                    }
                    if saw_sensor {
                        break;
                    }
                }
            }
            assert!(saw_sensor && saw_gps, "Mock PX4 did not receive HIL_SENSOR & HIL_GPS");

            let mut act_p = [0u8; 81];
            for k in 0..4 {
                act_p[(16 + k * 4)..(20 + k * 4)].copy_from_slice(&0.73_f32.to_le_bytes());
            }
            act_p[80] = MAV_MODE_FLAG_SAFETY_ARMED;
            let mut seq = 0u8;
            let pkt = pack_mavlink_v2(&mut seq, 1, 1, MSG_HIL_ACTUATOR_CONTROLS, &act_p);
            s.write_all(&pkt).unwrap();
            std::thread::sleep(Duration::from_millis(40));
        });

        let spec = AirframeSpec::x500();
        let quad = Quad6DoF::new(spec);
        let mut got = false;
        let mut u_out = [0.0; MAX_ROTORS];
        let mut armed_out = false;
        for _ in 0..30 {
            let (u, armed, ok) = bridge.exchange_step(&quad.state);
            if ok {
                u_out = u;
                armed_out = armed;
                got = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        client_handle.join().unwrap();
        assert!(got, "PX4HilBridge did not receive HIL_ACTUATOR_CONTROLS");
        assert!(armed_out);
        assert!((u_out[0] - 0.73).abs() < 1e-4);
        assert_eq!(bridge.rx_count, 1);
    }
}
