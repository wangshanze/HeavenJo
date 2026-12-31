"""PX4 Lockstep HIL Bridge — TCP SITL backed directly by Rust Core (`heavenjo_rs`), plus optional USB HITL.

- TCP mode (`transport="tcp"`, default): delegates 100% to `heavenjo_core::mavlink::PX4HilBridge`
  with PID/PGID-owned WSL2 PX4 lifecycle and multi-instance port allocation (`4560 + instance_id`).
- Serial mode (`transport="serial"`): optional direct USB HITL over `pyserial` for hardware-in-the-loop.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from heavenjo._rust_core import rust_core
from heavenjo.core.airframes import AirframeSpec, get_airframe_spec
from heavenjo.core.frames import quat_to_rotmat
from heavenjo.core.quad_6dof import QuadState
from .protocol import MAV_MODE_FLAG_SAFETY_ARMED


DEFAULT_HOME_LAT_DEG = 47.397742
DEFAULT_HOME_LON_DEG = 8.545594
DEFAULT_HOME_ALT_M = 488.0
EARTH_RADIUS_M = 6371000.0
MAG_FIELD_NED_GAUSS = np.array([0.215, 0.010, 0.430], dtype=np.float64)


@dataclass
class PX4HILConfig:
    """Connection configuration for PX4 SITL (TCP) or Real Hardware HITL (Serial)."""

    transport: str = "tcp"
    tcp_host: str = "0.0.0.0"
    tcp_port: int = 4560
    instance_id: Optional[int] = None
    serial_port: str = "COM3"
    serial_baud: int = 921600
    lockstep: bool = True
    step_timeout_s: float = 0.05
    gps_hz: float = 10.0
    # Used until launch or the first state supplies the active motor count.
    num_rotors: int = 4


class PX4HILBridge:
    """Unified PX4 HIL bridge: Rust Core for TCP SITL, optional pyserial for USB HITL."""

    def __init__(self, cfg: Optional[PX4HILConfig] = None):
        self.cfg = cfg or PX4HILConfig()
        self._is_tcp = self.cfg.transport != "serial"
        self._rs = (
            rust_core.RustPX4HilBridge(int(self.cfg.tcp_port), self.cfg.instance_id)
            if self._is_tcp
            else None
        )
        self._serial = None
        self._mav = None
        self._last_gps_sim_t: float = -1.0
        self._serial_connected: bool = False
        self._serial_peer: str = "Disconnected"
        self._num_rotors = 0
        self._set_rotor_count(self.cfg.num_rotors)
        self._serial_armed: bool = False
        self._serial_rx_count: int = 0

    def _set_rotor_count(self, count: int) -> None:
        if not isinstance(count, (int, np.integer)) or not 4 <= count <= 8:
            raise ValueError("HIL requires 4 to 8 rotors")
        if count != self._num_rotors:
            self._num_rotors = int(count)
            self._serial_motor_cmd = np.zeros(count, dtype=np.float64)
            self._serial_armed = False

    @property
    def connected(self) -> bool:
        return bool(self._rs.connected()) if self._rs is not None else self._serial_connected

    @property
    def peer_label(self) -> str:
        return str(self._rs.peer_label()) if self._rs is not None else self._serial_peer

    @property
    def last_motor_cmd(self) -> np.ndarray:
        if self._rs is not None:
            return np.array(self._rs.last_motor_cmd()[:self._num_rotors], dtype=np.float64)
        return self._serial_motor_cmd.copy()

    @property
    def last_armed(self) -> bool:
        return bool(self._rs.last_armed()) if self._rs is not None else self._serial_armed

    @property
    def rx_actuator_count(self) -> int:
        return int(self._rs.rx_count()) if self._rs is not None else self._serial_rx_count

    @property
    def wsl_pid(self) -> Optional[int]:
        return self._rs.wsl_pid() if self._rs is not None else None

    def start(self) -> None:
        if self._rs is not None:
            self._rs.start()
            return
        os.environ.setdefault("MAVLINK20", "1")
        import serial
        from pymavlink.dialects.v20 import common as mavlink2

        self._mav = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        self._mav.robust_parsing = True
        self._serial = serial.Serial(
            self.cfg.serial_port,
            self.cfg.serial_baud,
            timeout=self.cfg.step_timeout_s,
        )
        self._serial_connected = True
        self._serial_peer = f"HITL {self.cfg.serial_port}"

    def stop(self) -> None:
        if self._rs is not None:
            self._rs.stop()
            return
        self._serial_connected = False
        self._serial_motor_cmd.fill(0.0)
        self._serial_armed = False
        self._last_gps_sim_t = -1.0
        self._serial_peer = "Disconnected"
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None

    def accept_if_pending(self) -> bool:
        if self._rs is not None:
            return bool(self._rs.accept_if_pending())
        return self._serial_connected

    def exchange_step(self, state: QuadState, sensors: Optional[dict] = None) -> Tuple[np.ndarray, bool, bool]:
        self._set_rotor_count(len(state.motor_omega))
        if self._rs is not None:
            u, armed, ok = self._rs.exchange_step_state(
                [float(x) for x in state.pos_ned],
                [float(x) for x in state.vel_ned],
                [float(x) for x in state.quat_frd_to_ned],
                [float(x) for x in state.omega_frd],
                [float(x) for x in state.imu_accel_frd],
                float(state.sim_time),
            )
            return np.array(u[:self._num_rotors], dtype=np.float64), bool(armed), bool(ok)

        # Serial USB HITL path
        if self._serial is None or self._mav is None:
            return self._serial_motor_cmd.copy(), False, False
        t_us = int(state.sim_time * 1e6)
        acc = sensors["accel_frd"] if sensors else state.imu_accel_frd
        gyr = sensors["gyro_frd"] if sensors else state.omega_frd
        r_b2n = quat_to_rotmat(state.quat_frd_to_ned)
        mag_frd = r_b2n.T @ MAG_FIELD_NED_GAUSS
        alt_msl = DEFAULT_HOME_ALT_M - float(state.pos_ned[2])
        abs_pressure = 1013.25 * ((1.0 - 2.25577e-5 * alt_msl) ** 5.25588)
        payload = bytearray(
            self._mav.hil_sensor_encode(
                t_us,
                float(acc[0]), float(acc[1]), float(acc[2]),
                float(gyr[0]), float(gyr[1]), float(gyr[2]),
                float(mag_frd[0]), float(mag_frd[1]), float(mag_frd[2]),
                float(abs_pressure), 0.0, float(alt_msl), 25.0, 0x1FFF, 0,
            ).pack(self._mav)
        )
        gps_period = 1.0 / max(self.cfg.gps_hz, 1.0)
        if state.sim_time - self._last_gps_sim_t >= gps_period - 1e-6 or self._last_gps_sim_t < 0.0:
            self._last_gps_sim_t = state.sim_time
            pn, pe, pd = [float(x) for x in state.pos_ned]
            vn, ve, vd = [float(x) for x in state.vel_ned]
            lat_deg = DEFAULT_HOME_LAT_DEG + math.degrees(pn / EARTH_RADIUS_M)
            lon_deg = DEFAULT_HOME_LON_DEG + math.degrees(
                pe / (EARTH_RADIUS_M * math.cos(math.radians(DEFAULT_HOME_LAT_DEG)))
            )
            payload.extend(
                self._mav.hil_gps_encode(
                    t_us, 3, int(round(lat_deg * 1e7)), int(round(lon_deg * 1e7)),
                    int(round((DEFAULT_HOME_ALT_M - pd) * 1000.0)), 30, 40,
                    int(round(math.hypot(vn, ve) * 100.0)),
                    int(round(vn * 100.0)), int(round(ve * 100.0)), int(round(vd * 100.0)),
                    int(round((math.degrees(math.atan2(ve, vn)) % 360.0) * 100.0)), 10, 0, 0,
                ).pack(self._mav)
            )
        self._serial.write(bytes(payload))
        deadline = time.monotonic() + self.cfg.step_timeout_s
        got_reply = False
        while time.monotonic() < deadline:
            data = self._serial.read(max(self._serial.in_waiting, 1))
            if not data:
                continue
            for msg in self._mav.parse_buffer(data) or []:
                if msg.get_type() == "HIL_ACTUATOR_CONTROLS":
                    self._serial_motor_cmd = np.clip(np.array(msg.controls[:self._num_rotors], dtype=np.float64), 0.0, 1.0)
                    self._serial_armed = bool(int(msg.mode) & MAV_MODE_FLAG_SAFETY_ARMED)
                    self._serial_rx_count += 1
                    got_reply = True
            if got_reply:
                break
        return self._serial_motor_cmd.copy(), self._serial_armed, got_reply

    def launch_wsl2_px4_sitl(
        self,
        px4_dir_wsl: str = "~/PX4-Autopilot",
        airframe: str | AirframeSpec = "x500",
    ) -> Tuple[bool, str]:
        """Spawn a strictly PID/PGID-owned headless PX4 SITL instance via Rust Core."""
        if self._rs is None:
            return False, "WSL2 launcher is only supported in TCP SITL mode."
        spec = get_airframe_spec(airframe) if isinstance(airframe, str) else airframe
        try:
            msg = self._rs.launch_wsl2_px4(px4_dir_wsl, spec.to_rust_json())
            self._set_rotor_count(spec.num_rotors)
            return True, str(msg)
        except Exception as exc:
            return False, str(exc)

    def drain_wsl_logs(self) -> list[str]:
        return list(self._rs.drain_wsl_logs()) if self._rs is not None else []
