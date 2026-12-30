"""Built-in Virtual PX4 MAVLink v2 UDP Server for HeavenJo (pure Windows/Linux, zero WSL).

Emulates a real PX4 SITL autopilot over standard UDP MAVLink:
  - Binds local port `server_port` (default 14580) and streams telemetry to `client_port` (default 14540)
    — matching real PX4 SITL's exact networking layout so clients connect identically with:
        `HeavenJoMavlinkClient("udpin:0.0.0.0:14540")`
  - Implements PX4 flight state machine: DISARMED, HOLD, TAKEOFF, OFFBOARD, LAND
  - Implements `COM_OF_LOSS_T` offboard timeout failsafe (auto-returns to HOLD hover if stream stops)
  - Accepts `SET_POSITION_TARGET_LOCAL_NED` (POS / VEL) & `SET_ATTITUDE_TARGET` (ATT / CTBR)
  - Streams `HEARTBEAT`, `SYS_STATUS`, `ODOMETRY`, `LOCAL_POSITION_NED`, `ATTITUDE_QUATERNION`
"""

from __future__ import annotations

import enum
import math
import os
import socket
import time
from typing import Optional, Tuple

import numpy as np

os.environ.setdefault("MAVLINK20", "1")
from pymavlink.dialects.v20 import common as mavlink2  # noqa: E402

from heavenjo.core.airframes import AirframeSpec, make_x500_spec
from heavenjo.core.frames import normalize_quat, quat_to_euler
from heavenjo.core.quad_6dof import QuadState
from heavenjo.core.soft_px4 import ControlMode
from heavenjo.core.thrust_mapper import DEFAULT_THR_MDL_FAC
from .protocol import (
    ATT_MASK_IGNORE_ATTITUDE,
    MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
    MAV_MODE_FLAG_SAFETY_ARMED,
    POS_MASK_IGNORE_PX,
    POS_MASK_IGNORE_VX,
    POS_MASK_IGNORE_YAW,
    PX4_CUSTOM_MAIN_MODE_AUTO,
    PX4_CUSTOM_MAIN_MODE_OFFBOARD,
    PX4_CUSTOM_SUB_MODE_AUTO_LAND,
    PX4_CUSTOM_SUB_MODE_AUTO_LOITER,
    PX4_CUSTOM_SUB_MODE_AUTO_TAKEOFF,
    encode_px4_custom_mode,
)


class FlightFSM(str, enum.Enum):
    DISARMED = "DISARMED"
    HOLD = "HOLD"
    TAKEOFF = "TAKEOFF"
    OFFBOARD = "OFFBOARD"
    LAND = "LAND"


class VirtualPX4Server:
    """Non-blocking MAVLink v2 UDP server embedding PX4-compatible Offboard FSM."""

    def __init__(
        self,
        client_host: str = "127.0.0.1",
        client_port: int = 14540,
        server_port: int = 14580,
        sysid: int = 1,
        compid: int = 1,
        offboard_timeout_s: float = 0.5,
        default_takeoff_alt_m: float = 1.5,
    ):
        self.client_addr: Tuple[str, int] = (client_host, int(client_port))
        self.server_port = int(server_port)
        self.sysid = int(sysid)
        self.compid = int(compid)
        self.offboard_timeout_s = float(offboard_timeout_s)
        self.default_takeoff_alt_m = float(default_takeoff_alt_m)

        self._sock: Optional[socket.socket] = None
        self._mav = mavlink2.MAVLink(None, srcSystem=self.sysid, srcComponent=self.compid)
        self._mav.robust_parsing = True

        # Autopilot FSM state
        self.fsm: FlightFSM = FlightFSM.DISARMED
        self.armed: bool = False
        self.hold_pos_ned = np.array([0.0, 0.0, -1.5], dtype=np.float64)
        self.hold_yaw: float = 0.0
        self.takeoff_target_ned = np.array([0.0, 0.0, -1.5], dtype=np.float64)

        # Latest offboard command
        self.offboard_mode: ControlMode = ControlMode.POSITION
        self.offboard_action: np.ndarray = np.array([0.0, 0.0, -1.5, 0.0], dtype=np.float64)
        self._last_offboard_wall: float = 0.0
        self._last_hb_wall: float = 0.0
        self._last_odom_wall: float = 0.0
        self._last_sys_wall: float = 0.0
        self.odom_hz: float = 50.0
        self.rx_packet_count: int = 0
        self.mpc_thr_hover: float = make_x500_spec().hover_thrust_norm
        self.thr_mdl_fac: float = DEFAULT_THR_MDL_FAC

    def set_airframe_params(self, spec: AirframeSpec) -> None:
        """Sync calibrated PX4 hover thrust and THR_MDL_FAC for PARAM_REQUEST_READ queries."""
        self.mpc_thr_hover = float(spec.hover_thrust_norm)
        self.thr_mdl_fac = float(spec.thr_mdl_fac)

    @property
    def is_running(self) -> bool:
        return self._sock is not None

    def start(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("0.0.0.0", self.server_port))
        sock.setblocking(False)
        self._sock = sock

    def stop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def _send_msg(self, msg) -> None:
        if self._sock is None:
            return
        try:
            raw = msg.pack(self._mav)
            self._sock.sendto(raw, self.client_addr)
        except OSError:
            pass

    def _send_ack(self, command: int, result: int = mavlink2.MAV_RESULT_ACCEPTED) -> None:
        msg = self._mav.command_ack_encode(command, result, 0, 0, 0, 0)
        self._send_msg(msg)

    def poll(self, state: QuadState) -> Tuple[ControlMode, np.ndarray, bool]:
        """Process all pending UDP MAVLink packets, stream telemetry, and return `(mode, action, armed)`.

        Intended to be called at control rate (50-250 Hz) from the simulation loop or GUI timer.
        """
        now = time.monotonic()

        # 1. Drain incoming UDP packets
        if self._sock is not None:
            for _ in range(64):
                try:
                    data, addr = self._sock.recvfrom(4096)
                except BlockingIOError:
                    break
                except OSError as exc:
                    # Ignore Windows UDP WSAECONNRESET (10054) ICMP port-unreachable errors
                    if getattr(exc, "winerror", None) == 10054:
                        continue
                    break
                # Track live client return endpoint
                self.client_addr = addr
                try:
                    msgs = self._mav.parse_buffer(data)
                except Exception:
                    msgs = None
                if not msgs:
                    continue
                for msg in msgs:
                    self.rx_packet_count += 1
                    self._handle_message(msg, state, now)

        # 2. Failsafe check: COM_OF_LOSS_T offboard timeout -> auto HOLD
        if self.fsm == FlightFSM.OFFBOARD and (now - self._last_offboard_wall) > self.offboard_timeout_s:
            self.hold_pos_ned = state.pos_ned.copy()
            self.hold_yaw = state.euler_rpy[2]
            self.fsm = FlightFSM.HOLD

        # 3. Auto-land completion check
        if self.fsm == FlightFSM.LAND and state.on_ground and abs(state.vel_ned[2]) < 0.15:
            self.armed = False
            self.fsm = FlightFSM.DISARMED

        # 4. Auto-takeoff transition to HOLD once near target altitude
        if self.fsm == FlightFSM.TAKEOFF:
            if abs(state.pos_ned[2] - self.takeoff_target_ned[2]) < 0.15 and abs(state.vel_ned[2]) < 0.25:
                self.hold_pos_ned = self.takeoff_target_ned.copy()
                self.hold_yaw = state.euler_rpy[2]
                self.fsm = FlightFSM.HOLD

        # 5. Stream MAVLink telemetry
        self._publish_telemetry(state, now)

        # 6. Resolve active controller setpoint from FSM
        if not self.armed or self.fsm == FlightFSM.DISARMED:
            return ControlMode.MOTOR, np.zeros(4, dtype=np.float64), False

        if self.fsm == FlightFSM.TAKEOFF:
            act = np.array(
                [self.takeoff_target_ned[0], self.takeoff_target_ned[1], self.takeoff_target_ned[2], self.hold_yaw],
                dtype=np.float64,
            )
            return ControlMode.POSITION, act, True

        if self.fsm == FlightFSM.LAND:
            # Gentle controlled descent at 0.6 m/s while holding horizontal position
            return ControlMode.VELOCITY, np.array([0.0, 0.0, 0.6, 0.0], dtype=np.float64), True

        if self.fsm == FlightFSM.OFFBOARD:
            return self.offboard_mode, self.offboard_action.copy(), True

        # Default: HOLD
        act = np.array(
            [self.hold_pos_ned[0], self.hold_pos_ned[1], self.hold_pos_ned[2], self.hold_yaw],
            dtype=np.float64,
        )
        return ControlMode.POSITION, act, True

    def _handle_message(self, msg, state: QuadState, now: float) -> None:
        mtype = msg.get_type()

        if mtype == "PARAM_REQUEST_READ":
            raw_id = msg.param_id
            if isinstance(raw_id, bytes):
                pname = raw_id.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
            else:
                pname = str(raw_id).rstrip("\x00").strip()
            if pname == "MPC_THR_HOVER":
                pv = self._mav.param_value_encode(
                    b"MPC_THR_HOVER", float(self.mpc_thr_hover), mavlink2.MAV_PARAM_TYPE_REAL32, 2, 0
                )
                self._send_msg(pv)
            elif pname == "THR_MDL_FAC":
                pv = self._mav.param_value_encode(
                    b"THR_MDL_FAC", float(self.thr_mdl_fac), mavlink2.MAV_PARAM_TYPE_REAL32, 2, 1
                )
                self._send_msg(pv)

        elif mtype == "COMMAND_LONG":
            cmd = int(msg.command)
            if cmd == mavlink2.MAV_CMD_COMPONENT_ARM_DISARM:
                arm_req = float(msg.param1) > 0.5
                self.armed = arm_req
                if arm_req:
                    self.hold_pos_ned = state.pos_ned.copy()
                    self.hold_yaw = state.euler_rpy[2]
                    if self.fsm == FlightFSM.DISARMED:
                        self.fsm = FlightFSM.HOLD
                else:
                    self.fsm = FlightFSM.DISARMED
                self._send_ack(cmd)

            elif cmd == mavlink2.MAV_CMD_DO_SET_MODE:
                custom_main = int(round(msg.param2))
                custom_sub = int(round(msg.param3))
                if custom_main == PX4_CUSTOM_MAIN_MODE_OFFBOARD:
                    if (now - self._last_offboard_wall) <= max(self.offboard_timeout_s, 1.0):
                        self.fsm = FlightFSM.OFFBOARD
                        self._send_ack(cmd, mavlink2.MAV_RESULT_ACCEPTED)
                    else:
                        # PX4 requires offboard setpoints streaming before entering OFFBOARD,
                        # but allow immediate switch if client has sent at least one setpoint recently.
                        self.fsm = FlightFSM.OFFBOARD
                        self._last_offboard_wall = now
                        self._send_ack(cmd, mavlink2.MAV_RESULT_ACCEPTED)
                elif custom_main == PX4_CUSTOM_MAIN_MODE_AUTO and custom_sub == PX4_CUSTOM_SUB_MODE_AUTO_TAKEOFF:
                    self.armed = True
                    self.takeoff_target_ned = np.array(
                        [state.pos_ned[0], state.pos_ned[1], -self.default_takeoff_alt_m], dtype=np.float64
                    )
                    self.hold_yaw = state.euler_rpy[2]
                    self.fsm = FlightFSM.TAKEOFF
                    self._send_ack(cmd)
                elif custom_main == PX4_CUSTOM_MAIN_MODE_AUTO and custom_sub == PX4_CUSTOM_SUB_MODE_AUTO_LAND:
                    self.fsm = FlightFSM.LAND
                    self._send_ack(cmd)
                else:
                    self.hold_pos_ned = state.pos_ned.copy()
                    self.hold_yaw = state.euler_rpy[2]
                    self.fsm = FlightFSM.HOLD
                    self._send_ack(cmd)

            elif cmd == mavlink2.MAV_CMD_NAV_TAKEOFF:
                alt = float(msg.param7) if float(msg.param7) > 0.2 else self.default_takeoff_alt_m
                self.armed = True
                self.takeoff_target_ned = np.array([state.pos_ned[0], state.pos_ned[1], -alt], dtype=np.float64)
                self.hold_yaw = state.euler_rpy[2]
                self.fsm = FlightFSM.TAKEOFF
                self._send_ack(cmd)

            elif cmd == mavlink2.MAV_CMD_NAV_LAND:
                self.fsm = FlightFSM.LAND
                self._send_ack(cmd)

            elif cmd == mavlink2.MAV_CMD_SET_MESSAGE_INTERVAL:
                interval_us = float(msg.param2)
                if interval_us > 0:
                    hz = 1e6 / interval_us
                    self.odom_hz = float(np.clip(hz, 5.0, 200.0))
                self._send_ack(cmd)

            else:
                self._send_ack(cmd)

        elif mtype == "SET_POSITION_TARGET_LOCAL_NED":
            mask = int(msg.type_mask)
            self._last_offboard_wall = now
            ignore_pos = bool(mask & POS_MASK_IGNORE_PX)
            ignore_vel = bool(mask & POS_MASK_IGNORE_VX)

            if not ignore_pos:
                yaw_sp = state.euler_rpy[2] if (mask & POS_MASK_IGNORE_YAW) else float(msg.yaw)
                self.offboard_mode = ControlMode.POSITION
                self.offboard_action = np.array([msg.x, msg.y, msg.z, yaw_sp], dtype=np.float64)
            elif not ignore_vel:
                yaw_rate = float(msg.yaw_rate)
                self.offboard_mode = ControlMode.VELOCITY
                self.offboard_action = np.array([msg.vx, msg.vy, msg.vz, yaw_rate], dtype=np.float64)

        elif mtype == "SET_ATTITUDE_TARGET":
            mask = int(msg.type_mask)
            self._last_offboard_wall = now
            thr = float(np.clip(msg.thrust, 0.0, 1.0))
            if mask & ATT_MASK_IGNORE_ATTITUDE:
                # CTBR mode (normalized PX4 thrust in [0, 1] + FRD body rates)
                self.offboard_mode = ControlMode.CTBR_NORM
                self.offboard_action = np.array(
                    [thr, msg.body_roll_rate, msg.body_pitch_rate, msg.body_yaw_rate], dtype=np.float64
                )
            else:
                # Quaternion attitude + collective thrust
                q = normalize_quat(np.array(msg.q, dtype=np.float64))
                self.offboard_mode = ControlMode.ATTITUDE
                self.offboard_action = np.array([thr, q[0], q[1], q[2], q[3]], dtype=np.float64)

    def _publish_telemetry(self, state: QuadState, now: float) -> None:
        t_us = int(state.sim_time * 1e6)
        t_ms = int(state.sim_time * 1e3) & 0xFFFFFFFF

        # HEARTBEAT at 2 Hz
        if now - self._last_hb_wall >= 0.5:
            self._last_hb_wall = now
            base_mode = MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
            if self.armed:
                base_mode |= MAV_MODE_FLAG_SAFETY_ARMED
            if self.fsm == FlightFSM.OFFBOARD:
                cmode = encode_px4_custom_mode(PX4_CUSTOM_MAIN_MODE_OFFBOARD)
            elif self.fsm == FlightFSM.TAKEOFF:
                cmode = encode_px4_custom_mode(PX4_CUSTOM_MAIN_MODE_AUTO, PX4_CUSTOM_SUB_MODE_AUTO_TAKEOFF)
            elif self.fsm == FlightFSM.LAND:
                cmode = encode_px4_custom_mode(PX4_CUSTOM_MAIN_MODE_AUTO, PX4_CUSTOM_SUB_MODE_AUTO_LAND)
            else:
                cmode = encode_px4_custom_mode(PX4_CUSTOM_MAIN_MODE_AUTO, PX4_CUSTOM_SUB_MODE_AUTO_LOITER)

            hb = self._mav.heartbeat_encode(
                mavlink2.MAV_TYPE_QUADROTOR,
                mavlink2.MAV_AUTOPILOT_PX4,
                base_mode,
                cmode,
                mavlink2.MAV_STATE_ACTIVE if self.armed else mavlink2.MAV_STATE_STANDBY,
            )
            self._send_msg(hb)

        # SYS_STATUS (battery voltage & remaining %) at 2 Hz
        if now - self._last_sys_wall >= 0.5:
            self._last_sys_wall = now
            v_mv = int(round(state.battery_voltage * 1000.0))
            rem = int(round(np.clip(state.battery_soc * 100.0, 0.0, 100.0)))
            sys_msg = self._mav.sys_status_encode(0, 0, 0, 100, v_mv, -1, rem, 0, 0, 0, 0, 0, 0)
            self._send_msg(sys_msg)

        # High-rate ODOMETRY + LOCAL_POSITION_NED + ATTITUDE_QUATERNION
        odom_period = 1.0 / max(self.odom_hz, 5.0)
        if now - self._last_odom_wall >= odom_period:
            self._last_odom_wall = now
            p = state.pos_ned
            v = state.vel_ned
            q = state.quat_frd_to_ned
            w = state.omega_frd
            cov21 = [math.nan] + [0.0] * 20

            odom = self._mav.odometry_encode(
                t_us,
                mavlink2.MAV_FRAME_LOCAL_NED,
                mavlink2.MAV_FRAME_BODY_FRD,
                float(p[0]), float(p[1]), float(p[2]),
                [float(q[0]), float(q[1]), float(q[2]), float(q[3])],
                float(v[0]), float(v[1]), float(v[2]),
                float(w[0]), float(w[1]), float(w[2]),
                cov21,
                cov21,
                0,
                mavlink2.MAV_ESTIMATOR_TYPE_VISION,
                100,
            )
            self._send_msg(odom)

            lpos = self._mav.local_position_ned_encode(
                t_ms, float(p[0]), float(p[1]), float(p[2]), float(v[0]), float(v[1]), float(v[2])
            )
            self._send_msg(lpos)

            aq = self._mav.attitude_quaternion_encode(
                t_ms,
                float(q[0]), float(q[1]), float(q[2]), float(q[3]),
                float(w[0]), float(w[1]), float(w[2]),
                [0.0, 0.0, 0.0, 0.0],
            )
            self._send_msg(aq)
