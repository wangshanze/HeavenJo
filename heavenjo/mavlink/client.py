"""Universal pure-Python pymavlink client (identical code across Virtual PX4, WSL2 SITL, and Real PX4).

Zero ROS dependency, native NED / FRD coordinates end-to-end:
  - Sim (HeavenJo Virtual PX4 or WSL2 PX4 SITL): `HeavenJoMavlinkClient("udpin:0.0.0.0:14540")`
  - Real PX4 Hardware (Jetson Orin / PC serial): `HeavenJoMavlinkClient("/dev/ttyTHS1", baud=921600)`
"""

from __future__ import annotations

import math
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402
from pymavlink.dialects.v20 import common as mavlink2  # noqa: E402

from heavenjo.core.airframes import AirframeSpec, get_airframe_spec
from heavenjo.core.frames import normalize_quat, quat_to_euler
from heavenjo.core.thrust_mapper import ThrustMapper, ThrustMapperConfig
from .protocol import (
    ATT_MASK_ATTITUDE_ONLY,
    ATT_MASK_CTBR,
    MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
    MAV_MODE_FLAG_SAFETY_ARMED,
    POS_MASK_POSITION_ONLY,
    POS_MASK_VELOCITY_ONLY,
    PX4_CUSTOM_MAIN_MODE_AUTO,
    PX4_CUSTOM_MAIN_MODE_OFFBOARD,
    PX4_CUSTOM_SUB_MODE_AUTO_LAND,
    PX4_CUSTOM_SUB_MODE_AUTO_LOITER,
    decode_px4_custom_mode,
)


@dataclass
class GeofenceConfig:
    """Optional safety box in local NED coordinates."""

    enabled: bool = False
    x_range: Tuple[float, float] = (-20.0, 20.0)
    y_range: Tuple[float, float] = (-20.0, 20.0)
    max_alt_m: float = 8.0  # pd >= -max_alt_m


@dataclass
class TelemetrySnapshot:
    """Thread-safe snapshot of latest PX4 telemetry in NED / FRD."""

    pos_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    quat_frd_to_ned: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    omega_frd: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    battery_voltage: float = 0.0
    battery_remaining_pct: float = 100.0
    armed: bool = False
    px4_main_mode: int = 0
    px4_sub_mode: int = 0
    last_odom_wall: float = 0.0
    last_hb_wall: float = 0.0

    @property
    def euler_rpy(self) -> Tuple[float, float, float]:
        return quat_to_euler(self.quat_frd_to_ned)

    def copy(self) -> "TelemetrySnapshot":
        return TelemetrySnapshot(
            pos_ned=self.pos_ned.copy(),
            vel_ned=self.vel_ned.copy(),
            quat_frd_to_ned=self.quat_frd_to_ned.copy(),
            omega_frd=self.omega_frd.copy(),
            battery_voltage=self.battery_voltage,
            battery_remaining_pct=self.battery_remaining_pct,
            armed=self.armed,
            px4_main_mode=self.px4_main_mode,
            px4_sub_mode=self.px4_sub_mode,
            last_odom_wall=self.last_odom_wall,
            last_hb_wall=self.last_hb_wall,
        )


class HeavenJoMavlinkClient:
    """Pure-Python pymavlink offboard controller with background telemetry listener."""

    def __init__(
        self,
        connection_url: str = "udpin:0.0.0.0:14540",
        baud: int = 921600,
        airframe: str | AirframeSpec = "x500",
        thrust_mapper_cfg: Optional[ThrustMapperConfig] = None,
        geofence: Optional[GeofenceConfig] = None,
    ):
        self.connection_url = connection_url
        self.baud = int(baud)
        self.spec = get_airframe_spec(airframe) if isinstance(airframe, str) else airframe
        self.thrust_mapper = ThrustMapper(thrust_mapper_cfg or self.spec.make_thrust_mapper_config())
        self.geofence = geofence or GeofenceConfig()

        self._conn = None
        self._lock = threading.Lock()
        self._telem = TelemetrySnapshot()
        self._params: dict[str, float] = {}
        self._running = False
        self._rx_thread: Optional[threading.Thread] = None
        self._t0 = time.monotonic()

    def connect(self, timeout_s: float = 5.0, odom_hz: float = 50.0) -> bool:
        """Connect to PX4 (Virtual / SITL / Real), wait for heartbeat, and start receiver thread."""
        self._conn = mavutil.mavlink_connection(self.connection_url, baud=self.baud, source_system=255)
        hb = self._conn.wait_heartbeat(timeout=timeout_s)
        if hb is None:
            return False

        self._update_from_msg(hb)
        self._running = True
        self._rx_thread = threading.Thread(target=self._rx_loop, name="heavenjo-mav-rx", daemon=True)
        self._rx_thread.start()

        # Request high-rate ODOMETRY + ATTITUDE_QUATERNION + LOCAL_POSITION_NED streams
        interval_us = int(round(1e6 / max(odom_hz, 10.0)))
        for msg_id in (
            mavlink2.MAVLINK_MSG_ID_ODOMETRY,
            mavlink2.MAVLINK_MSG_ID_LOCAL_POSITION_NED,
            mavlink2.MAVLINK_MSG_ID_ATTITUDE_QUATERNION,
        ):
            self._send_command_long(mavlink2.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, interval_us)

        return True

    def close(self) -> None:
        self._running = False
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.0)
            self._rx_thread = None
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def get_telemetry(self) -> TelemetrySnapshot:
        with self._lock:
            return self._telem.copy()

    def check_geofence(self) -> Tuple[bool, str]:
        if not self.geofence.enabled:
            return True, "ok"
        t = self.get_telemetry()
        pn, pe, pd = t.pos_ned
        if not (self.geofence.x_range[0] <= pn <= self.geofence.x_range[1]):
            return False, f"X geofence breach: pn={pn:.2f}"
        if not (self.geofence.y_range[0] <= pe <= self.geofence.y_range[1]):
            return False, f"Y geofence breach: pe={pe:.2f}"
        if -pd > self.geofence.max_alt_m:
            return False, f"Altitude geofence breach: alt={-pd:.2f}m"
        return True, "ok"

    def _rx_loop(self) -> None:
        while self._running and self._conn is not None:
            try:
                msg = self._conn.recv_match(blocking=True, timeout=0.05)
            except Exception:
                break
            if msg is not None:
                self._update_from_msg(msg)

    def _update_from_msg(self, msg) -> None:
        mtype = msg.get_type()
        now = time.monotonic()
        with self._lock:
            if mtype == "HEARTBEAT":
                self._telem.armed = bool(int(msg.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED)
                self._telem.px4_main_mode, self._telem.px4_sub_mode = decode_px4_custom_mode(msg.custom_mode)
                self._telem.last_hb_wall = now
            elif mtype == "ODOMETRY":
                self._telem.pos_ned = np.array([msg.x, msg.y, msg.z], dtype=np.float64)
                self._telem.vel_ned = np.array([msg.vx, msg.vy, msg.vz], dtype=np.float64)
                self._telem.quat_frd_to_ned = normalize_quat(np.array(msg.q, dtype=np.float64))
                self._telem.omega_frd = np.array([msg.rollspeed, msg.pitchspeed, msg.yawspeed], dtype=np.float64)
                self._telem.last_odom_wall = now
            elif mtype == "LOCAL_POSITION_NED" and (now - self._telem.last_odom_wall) > 0.1:
                self._telem.pos_ned = np.array([msg.x, msg.y, msg.z], dtype=np.float64)
                self._telem.vel_ned = np.array([msg.vx, msg.vy, msg.vz], dtype=np.float64)
            elif mtype == "ATTITUDE_QUATERNION" and (now - self._telem.last_odom_wall) > 0.1:
                self._telem.quat_frd_to_ned = normalize_quat(np.array([msg.q1, msg.q2, msg.q3, msg.q4], dtype=np.float64))
                self._telem.omega_frd = np.array([msg.rollspeed, msg.pitchspeed, msg.yawspeed], dtype=np.float64)
            elif mtype == "SYS_STATUS":
                if msg.voltage_battery > 0 and msg.voltage_battery != 65535:
                    self._telem.battery_voltage = float(msg.voltage_battery) / 1000.0
                if msg.battery_remaining >= 0:
                    self._telem.battery_remaining_pct = float(msg.battery_remaining)
            elif mtype == "PARAM_VALUE":
                raw_id = msg.param_id
                if isinstance(raw_id, bytes):
                    pname = raw_id.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip()
                else:
                    pname = str(raw_id).rstrip("\x00").strip()
                self._params[pname] = float(msg.param_value)

    def query_param(self, name: str, timeout_s: float = 1.5) -> Optional[float]:
        """Request a PX4 parameter via standard MAVLink `PARAM_REQUEST_READ`."""
        if self._conn is None:
            return None
        with self._lock:
            self._params.pop(name, None)
        deadline = time.monotonic() + timeout_s
        last_tx = 0.0
        while time.monotonic() < deadline:
            if time.monotonic() - last_tx >= 0.35:
                last_tx = time.monotonic()
                self._conn.mav.param_request_read_send(
                    self._conn.target_system,
                    self._conn.target_component,
                    name.encode("ascii"),
                    -1,
                )
            with self._lock:
                if name in self._params:
                    return self._params[name]
            time.sleep(0.02)
        return None

    def _boot_ms(self) -> int:
        return int((time.monotonic() - self._t0) * 1000.0) & 0xFFFFFFFF

    def _send_command_long(
        self,
        command: int,
        p1: float = 0.0, p2: float = 0.0, p3: float = 0.0, p4: float = 0.0,
        p5: float = 0.0, p6: float = 0.0, p7: float = 0.0,
    ) -> None:
        if self._conn is None:
            return
        self._conn.mav.command_long_send(
            self._conn.target_system,
            self._conn.target_component,
            command,
            0,
            float(p1), float(p2), float(p3), float(p4), float(p5), float(p6), float(p7),
        )

    # -------------------------------------------------------------------------
    # Mode / Arm / Takeoff / Land Commands
    # -------------------------------------------------------------------------
    def arm(self, force: bool = False) -> None:
        self._send_command_long(mavlink2.MAV_CMD_COMPONENT_ARM_DISARM, 1.0, 21196.0 if force else 0.0)

    def disarm(self, force: bool = False) -> None:
        self._send_command_long(mavlink2.MAV_CMD_COMPONENT_ARM_DISARM, 0.0, 21196.0 if force else 0.0)

    def set_offboard_mode(self) -> None:
        self._send_command_long(
            mavlink2.MAV_CMD_DO_SET_MODE,
            MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            PX4_CUSTOM_MAIN_MODE_OFFBOARD,
            0,
        )

    def set_hold_mode(self) -> None:
        self._send_command_long(
            mavlink2.MAV_CMD_DO_SET_MODE,
            MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            PX4_CUSTOM_MAIN_MODE_AUTO,
            PX4_CUSTOM_SUB_MODE_AUTO_LOITER,
        )

    def land(self) -> None:
        self._send_command_long(
            mavlink2.MAV_CMD_DO_SET_MODE,
            MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            PX4_CUSTOM_MAIN_MODE_AUTO,
            PX4_CUSTOM_SUB_MODE_AUTO_LAND,
        )

    # -------------------------------------------------------------------------
    # High-Rate Offboard Setpoints (Native NED / FRD)
    # -------------------------------------------------------------------------
    def send_position_ned(self, pos_ned: np.ndarray, yaw_rad: float = 0.0) -> None:
        """Send local NED position + yaw setpoint."""
        if self._conn is None:
            return
        self._conn.mav.set_position_target_local_ned_send(
            self._boot_ms(),
            self._conn.target_system,
            self._conn.target_component,
            mavlink2.MAV_FRAME_LOCAL_NED,
            POS_MASK_POSITION_ONLY,
            float(pos_ned[0]), float(pos_ned[1]), float(pos_ned[2]),
            0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
            float(yaw_rad), 0.0,
        )

    def send_velocity_ned(self, vel_ned: np.ndarray, yaw_rate_rad_s: float = 0.0) -> None:
        """Send local NED velocity + FRD yaw rate setpoint."""
        if self._conn is None:
            return
        self._conn.mav.set_position_target_local_ned_send(
            self._boot_ms(),
            self._conn.target_system,
            self._conn.target_component,
            mavlink2.MAV_FRAME_LOCAL_NED,
            POS_MASK_VELOCITY_ONLY,
            0.0, 0.0, 0.0,
            float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2]),
            0.0, 0.0, 0.0,
            0.0, float(yaw_rate_rad_s),
        )

    def send_attitude_frd(self, thrust_norm: float, quat_frd_to_ned: np.ndarray) -> None:
        """Send quaternion attitude + normalized thrust [0, 1]."""
        if self._conn is None:
            return
        q = normalize_quat(quat_frd_to_ned)
        self._conn.mav.set_attitude_target_send(
            self._boot_ms(),
            self._conn.target_system,
            self._conn.target_component,
            ATT_MASK_ATTITUDE_ONLY,
            [float(q[0]), float(q[1]), float(q[2]), float(q[3])],
            0.0, 0.0, 0.0,
            float(np.clip(thrust_norm, 0.0, 1.0)),
        )

    def send_ctbr_norm(self, thrust_norm: float, wx: float, wy: float, wz: float) -> None:
        """Send PX4 normalized collective thrust [0, 1] + FRD body rates (rad/s)."""
        if self._conn is None:
            return
        self._conn.mav.set_attitude_target_send(
            self._boot_ms(),
            self._conn.target_system,
            self._conn.target_component,
            ATT_MASK_CTBR,
            [1.0, 0.0, 0.0, 0.0],
            float(wx), float(wy), float(wz),
            float(np.clip(thrust_norm, 0.0, 1.0)),
        )

    def send_ctbr(self, c_mps2: float, wx: float, wy: float, wz: float) -> None:
        """Send physical CTBR `[c (m/s^2), wx, wy, wz (rad/s)]`.

        Converts physical specific thrust `c` -> motor command `u` (with optional battery sag
        compensation) -> PX4 normalized collective thrust `T_norm` via `THR_MDL_FAC`, then
        transmits `SET_ATTITUDE_TARGET(thrust=T_norm, body_rates=[wx, wy, wz])`.
        """
        v_bat = self.get_telemetry().battery_voltage
        thrust_body_z, r_cmd, p_cmd, y_cmd = self.thrust_mapper.map_ctbr_to_px4(
            c_mps2, wx, wy, wz, voltage=v_bat
        )
        self.send_ctbr_norm(-thrust_body_z, r_cmd, p_cmd, y_cmd)

    def takeoff_and_hover(
        self,
        alt_m: float = 1.5,
        hold_s: float = 1.0,
        rate_hz: float = 30.0,
        timeout_s: float = 12.0,
    ) -> bool:
        """Standard PX4 offboard sequence: stream position setpoint -> Offboard -> Arm -> hover."""
        t0 = self.get_telemetry()
        target = np.array([t0.pos_ned[0], t0.pos_ned[1], -abs(alt_m)], dtype=np.float64)
        yaw = t0.euler_rpy[2]
        dt = 1.0 / rate_hz

        # Pre-stream setpoints (PX4 requires >= 10 setpoints before entering Offboard)
        for _ in range(10):
            self.send_position_ned(target, yaw)
            time.sleep(dt)

        self.set_offboard_mode()
        self.arm()

        start_t = time.monotonic()
        stable_since: Optional[float] = None
        while time.monotonic() - start_t < timeout_s:
            self.send_position_ned(target, yaw)
            st = self.get_telemetry()
            err = float(np.linalg.norm(st.pos_ned - target))
            spd = float(np.linalg.norm(st.vel_ned))
            if err < 0.25 and spd < 0.35:
                if stable_since is None:
                    stable_since = time.monotonic()
                elif time.monotonic() - stable_since >= hold_s:
                    return True
            else:
                stable_since = None
            time.sleep(dt)
        return False
