"""Lightweight PX4 Lockstep HIL Bridge (WSL2/Linux SITL over TCP 4560 + USB Real PX4 HITL).

Channel ① between HeavenJo physics/MuJoCo and real PX4-Autopilot firmware:
  - HeavenJo -> PX4: `HIL_SENSOR` (250 Hz FRD IMU + mag + baro), `HIL_GPS` (10 Hz), `HIL_STATE_QUATERNION`
  - PX4 -> HeavenJo: `HIL_ACTUATOR_CONTROLS` (4 normalized motor commands + armed flag)

Supports:
  1. **WSL2 / Linux PX4 SITL** (TCP server on `0.0.0.0:4560`, zero Gazebo, zero ROS)
  2. **Windows USB Real PX4 HITL** (serial `COMx` port at 921600 baud, zero WSL2 required)
"""

from __future__ import annotations

import math
import os
import socket
import subprocess
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

os.environ.setdefault("MAVLINK20", "1")
from pymavlink.dialects.v20 import common as mavlink2  # noqa: E402

from heavenjo.core.airframes import AirframeSpec, get_airframe_spec
from heavenjo.core.frames import GRAVITY, quat_to_rotmat
from heavenjo.core.quad_6dof import QuadState
from .protocol import MAV_MODE_FLAG_SAFETY_ARMED


# Synthetic Zurich/test-field WGS84 origin for HIL_GPS (matching PX4 SITL defaults)
DEFAULT_HOME_LAT_DEG = 47.397742
DEFAULT_HOME_LON_DEG = 8.545594
DEFAULT_HOME_ALT_M = 488.0
EARTH_RADIUS_M = 6371000.0
# Synthetic NED magnetic field (Gauss, Zurich ~0.215 N, 0.010 E, 0.430 D)
MAG_FIELD_NED_GAUSS = np.array([0.215, 0.010, 0.430], dtype=np.float64)


@dataclass
class PX4HILConfig:
    """Connection configuration for PX4 SITL (TCP) or Real Hardware HITL (Serial)."""

    transport: str = "tcp"          # "tcp" (WSL2/Linux SITL) or "serial" (USB PX4 HITL)
    tcp_host: str = "0.0.0.0"
    tcp_port: int = 4560
    serial_port: str = "COM3"
    serial_baud: int = 921600
    lockstep: bool = True
    step_timeout_s: float = 0.05
    gps_hz: float = 10.0


class PX4HILBridge:
    """Minimal, zero-Gazebo lockstep bridge to real PX4 SITL or USB HITL firmware."""

    def __init__(self, cfg: Optional[PX4HILConfig] = None):
        self.cfg = cfg or PX4HILConfig()
        self._mav = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        self._mav.robust_parsing = True

        self._listen_sock: Optional[socket.socket] = None
        self._conn_sock: Optional[socket.socket] = None
        self._serial = None
        self._wsl_proc: Optional[subprocess.Popen] = None
        self._wsl_pidfile: Optional[str] = None
        self._wsl_workdir: Optional[str] = None
        self._wsl_distro: Optional[str] = None

        self.connected: bool = False
        self.peer_label: str = "Disconnected"
        self.last_motor_cmd = np.zeros(4, dtype=np.float64)
        self.last_armed: bool = False
        self._last_gps_sim_t: float = -1.0
        self.rx_actuator_count: int = 0

    def start(self) -> None:
        """Open TCP 4560 listener (for WSL2 SITL) or serial COM port (for USB HITL)."""
        if self.cfg.transport == "serial":
            import serial

            self._serial = serial.Serial(
                self.cfg.serial_port,
                self.cfg.serial_baud,
                timeout=self.cfg.step_timeout_s,
            )
            self.connected = True
            self.peer_label = f"HITL {self.cfg.serial_port}"
            return

        if self._listen_sock is not None:
            return
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.cfg.tcp_host, int(self.cfg.tcp_port)))
        srv.listen(1)
        srv.setblocking(False)
        self._listen_sock = srv
        self.connected = False
        self.peer_label = f"Waiting TCP :{self.cfg.tcp_port}"

    def stop(self) -> None:
        """Cleanly close sockets, serial handle, and any managed WSL2 PX4 subprocess."""
        self.connected = False
        self.peer_label = "Disconnected"
        for attr in ("_conn_sock", "_listen_sock"):
            s = getattr(self, attr)
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
                setattr(self, attr, None)
        if self._serial is not None:
            try:
                self._serial.close()
            except Exception:
                pass
            self._serial = None
        if self._wsl_pidfile is not None or self._wsl_proc is not None:
            self._stop_owned_wsl_proc()

    def accept_if_pending(self) -> bool:
        """Non-blocking accept check for incoming PX4 SITL TCP connection."""
        if self.connected:
            return True
        if self._listen_sock is None:
            return False
        try:
            conn, addr = self._listen_sock.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(self.cfg.step_timeout_s)
            self._conn_sock = conn
            self.connected = True
            self.peer_label = f"PX4 SITL {addr[0]}:{addr[1]}"
            self._last_gps_sim_t = -1.0
            return True
        except BlockingIOError:
            return False
        except OSError:
            return False

    def _write_bytes(self, raw: bytes) -> bool:
        try:
            if self._serial is not None:
                self._serial.write(raw)
                return True
            if self._conn_sock is not None:
                self._conn_sock.sendall(raw)
                return True
        except OSError:
            self._drop_connection()
        return False

    def _drop_connection(self) -> None:
        self.connected = False
        if self._conn_sock is not None:
            try:
                self._conn_sock.close()
            except OSError:
                pass
            self._conn_sock = None
        if self._listen_sock is not None:
            self.peer_label = f"Waiting TCP :{self.cfg.tcp_port}"

    def _build_hil_sensor(self, state: QuadState, sensors: dict) -> bytes:
        t_us = int(state.sim_time * 1e6)
        acc = sensors["accel_frd"]
        gyr = sensors["gyro_frd"]
        R_b2n = quat_to_rotmat(state.quat_frd_to_ned)
        mag_frd = R_b2n.T @ MAG_FIELD_NED_GAUSS

        alt_msl = DEFAULT_HOME_ALT_M - float(state.pos_ned[2])
        # Standard ISA barometric pressure (hPa / mbar)
        abs_pressure = 1013.25 * ((1.0 - 2.25577e-5 * alt_msl) ** 5.25588)
        msg = self._mav.hil_sensor_encode(
            t_us,
            float(acc[0]), float(acc[1]), float(acc[2]),
            float(gyr[0]), float(gyr[1]), float(gyr[2]),
            float(mag_frd[0]), float(mag_frd[1]), float(mag_frd[2]),
            float(abs_pressure),
            0.0,
            float(alt_msl),
            25.0,
            0x1FFF,  # All fields updated
            0,
        )
        return msg.pack(self._mav)

    def _build_hil_gps(self, state: QuadState) -> bytes:
        t_us = int(state.sim_time * 1e6)
        pn, pe, pd = float(state.pos_ned[0]), float(state.pos_ned[1]), float(state.pos_ned[2])
        vn, ve, vd = float(state.vel_ned[0]), float(state.vel_ned[1]), float(state.vel_ned[2])

        lat_deg = DEFAULT_HOME_LAT_DEG + math.degrees(pn / EARTH_RADIUS_M)
        lon_deg = DEFAULT_HOME_LON_DEG + math.degrees(
            pe / (EARTH_RADIUS_M * math.cos(math.radians(DEFAULT_HOME_LAT_DEG)))
        )
        alt_mm = int(round((DEFAULT_HOME_ALT_M - pd) * 1000.0))
        vn_cm, ve_cm, vd_cm = int(round(vn * 100.0)), int(round(ve * 100.0)), int(round(vd * 100.0))
        vel_cm = int(round(math.hypot(vn, ve) * 100.0))
        cog_cdeg = int(round((math.degrees(math.atan2(ve, vn)) % 360.0) * 100.0))

        msg = self._mav.hil_gps_encode(
            t_us,
            3,  # 3D fix
            int(round(lat_deg * 1e7)),
            int(round(lon_deg * 1e7)),
            alt_mm,
            30,  # eph cm
            40,  # epv cm
            vel_cm,
            vn_cm,
            ve_cm,
            vd_cm,
            cog_cdeg,
            10,  # satellites_visible
            0,   # id
            0,   # yaw
        )
        return msg.pack(self._mav)

    def exchange_step(self, state: QuadState, sensors: dict) -> Tuple[np.ndarray, bool, bool]:
        """Run one PX4 Lockstep HIL tick: send sensor packet(s), receive `HIL_ACTUATOR_CONTROLS`.

        Returns `(motor_cmd_4, armed, got_actuator_reply)`.
        """
        if not self.accept_if_pending():
            return self.last_motor_cmd.copy(), False, False

        # Send HIL_SENSOR (every physics tick) + HIL_GPS (at gps_hz)
        payload = bytearray(self._build_hil_sensor(state, sensors))
        gps_period = 1.0 / max(self.cfg.gps_hz, 1.0)
        if state.sim_time - self._last_gps_sim_t >= gps_period - 1e-6 or self._last_gps_sim_t < 0.0:
            self._last_gps_sim_t = state.sim_time
            payload.extend(self._build_hil_gps(state))

        if not self._write_bytes(bytes(payload)):
            return self.last_motor_cmd.copy(), False, False

        # Receive HIL_ACTUATOR_CONTROLS from PX4
        deadline = time.monotonic() + self.cfg.step_timeout_s
        got_reply = False
        while time.monotonic() < deadline:
            try:
                if self._serial is not None:
                    n_wait = max(self._serial.in_waiting, 1)
                    data = self._serial.read(n_wait)
                elif self._conn_sock is not None:
                    data = self._conn_sock.recv(4096)
                    if not data:
                        self._drop_connection()
                        return self.last_motor_cmd.copy(), False, False
                else:
                    break
            except socket.timeout:
                if not self.cfg.lockstep:
                    break
                continue
            except OSError:
                self._drop_connection()
                return self.last_motor_cmd.copy(), False, False

            if not data:
                continue
            msgs = self._mav.parse_buffer(data) or []
            for msg in msgs:
                if msg.get_type() == "HIL_ACTUATOR_CONTROLS":
                    self.last_motor_cmd = np.clip(np.array(msg.controls[:4], dtype=np.float64), 0.0, 1.0)
                    self.last_armed = bool(int(msg.mode) & MAV_MODE_FLAG_SAFETY_ARMED)
                    self.rx_actuator_count += 1
                    got_reply = True
            if got_reply:
                break

        return self.last_motor_cmd.copy(), self.last_armed, got_reply

    def _stop_owned_wsl_proc(self) -> None:
        """Terminate ONLY the WSL2 PX4 process group owned by this bridge instance."""
        if os.name == "nt" and self._wsl_pidfile:
            import base64

            pidfile = self._wsl_pidfile
            workdir = self._wsl_workdir or ""
            stop_script = (
                f'PID=""\n'
                f'if [ -f "{pidfile}" ]; then PID=$(tr -dc "0-9" < "{pidfile}" 2>/dev/null || true); fi\n'
                'if [ -n "$PID" ] && [ "$PID" -gt 1 ] 2>/dev/null; then\n'
                '  if kill -0 "$PID" 2>/dev/null; then\n'
                '    kill -TERM -- -"$PID" 2>/dev/null || kill -TERM "$PID" 2>/dev/null || true\n'
                '    for _ in 1 2 3 4 5 6 7 8; do kill -0 "$PID" 2>/dev/null || break; sleep 0.1; done\n'
                '    kill -0 "$PID" 2>/dev/null && (kill -KILL -- -"$PID" 2>/dev/null || kill -KILL "$PID" 2>/dev/null || true)\n'
                '  fi\n'
                'fi\n'
                f'rm -f "{pidfile}" 2>/dev/null || true\n'
                f'[ -n "{workdir}" ] && rm -rf "{workdir}" 2>/dev/null || true\n'
            )
            b64 = base64.b64encode(stop_script.encode("utf-8")).decode("ascii")
            cmd = ["wsl.exe"]
            if self._wsl_distro:
                cmd.extend(["-d", self._wsl_distro])
            cmd.extend(["--exec", "bash", "-lc", f"echo {b64} | base64 -d | bash"])
            try:
                subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5.0,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                pass
        if self._wsl_proc is not None:
            try:
                self._wsl_proc.terminate()
                self._wsl_proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._wsl_proc.kill()
                except Exception:
                    pass
            self._wsl_proc = None
        self._wsl_pidfile = None
        self._wsl_workdir = None

    def launch_wsl2_px4_sitl(
        self,
        px4_dir_wsl: str = "~/PX4-Autopilot",
        airframe: str | AirframeSpec = "x500",
        distro: Optional[str] = None,
        instance_id: Optional[int] = None,
    ) -> Tuple[bool, str]:
        """Helper to spawn a PID/PGID-owned headless PX4 SITL (`none_iris`) inside WSL2.

        Automatically exports exact per-airframe `THR_MDL_FAC`, `MPC_THR_HOVER`, and
        `CA_ROTOR0..3_{PX,PY,KM}` parameters matching `AirframeSpec`.
        """
        if os.name != "nt":
            return False, "WSL2 launcher is only applicable on Windows hosts."

        import base64

        self._stop_owned_wsl_proc()
        inst = max(0, int(self.cfg.tcp_port) - 4560) if instance_id is None else int(instance_id)
        token = f"{os.getpid()}_{inst}_{time.time_ns() % 1_000_000_000}"
        pidfile = f"/tmp/heavenjo_py_px4_{token}.pid"
        workdir = f"/tmp/heavenjo_py_px4_work_{token}"

        spec = get_airframe_spec(airframe) if isinstance(airframe, str) else airframe
        cal = spec.hover_calibration()
        thr_mdl_fac = float(np.clip(spec.thr_mdl_fac, 0.0, 1.0))
        hover_thr = float(np.clip(cal.hover_thrust_norm, 0.15, 0.85))
        rotor_lines = "\n".join(
            f"export PX4_PARAM_CA_ROTOR{i}_PX={r.pos_frd[0]:.5f}\n"
            f"export PX4_PARAM_CA_ROTOR{i}_PY={r.pos_frd[1]:.5f}\n"
            f"export PX4_PARAM_CA_ROTOR{i}_KM={r.ca_km:.5f}"
            for i, r in enumerate(spec.rotors)
        )
        script = (
            f"PX4_ROOT=$(cd {px4_dir_wsl.strip()} 2>/dev/null && pwd)\n"
            "if [ -z \"$PX4_ROOT\" ] || [ ! -x \"$PX4_ROOT/build/px4_sitl_default/bin/px4\" ]; then echo 'PX4 binary not built yet' >&2; exit 2; fi\n"
            "NET_MODE=$(wslinfo --networking-mode 2>/dev/null | tr -d '\\r\\n' || echo nat)\n"
            "if [ \"$NET_MODE\" = \"mirrored\" ]; then\n"
            "  SIM_HOST=127.0.0.1\n"
            "else\n"
            "  SIM_HOST=$(ip route show default 2>/dev/null | awk '{print $3; exit}')\n"
            "  [ -z \"$SIM_HOST\" ] && SIM_HOST=127.0.0.1\n"
            "fi\n"
            f"mkdir -p \"{workdir}\"\n"
            "export PX4_ROOT\n"
            f"export HEAVENJO_PIDFILE=\"{pidfile}\"\n"
            f"export HEAVENJO_WORKDIR=\"{workdir}\"\n"
            f"export HEAVENJO_INST=\"{inst}\"\n"
            "export PX4_SIM_MODEL=none_iris\n"
            "export PX4_SIM_HOSTNAME=\"$SIM_HOST\"\n"
            f"export PX4_PARAM_THR_MDL_FAC={thr_mdl_fac:.4f}\n"
            f"export PX4_PARAM_MPC_THR_HOVER={hover_thr:.4f}\n"
            f"export PX4_PARAM_CA_ROTOR_COUNT={spec.num_rotors}\n"
            f"{rotor_lines}\n"
            "export PX4_PARAM_COM_SPOOLUP_TIME=0.4\n"
            "export PX4_PARAM_MPC_TKO_RAMP_T=0.3\n"
            "exec setsid bash -c 'echo $$ > \"$HEAVENJO_PIDFILE\"; exec \"$PX4_ROOT/build/px4_sitl_default/bin/px4\" -d \"$PX4_ROOT/build/px4_sitl_default/etc\" -s etc/init.d-posix/rcS -i \"$HEAVENJO_INST\" -w \"$HEAVENJO_WORKDIR\"'\n"
        )
        b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
        cmd = ["wsl.exe"]
        if distro:
            cmd.extend(["-d", distro])
        cmd.extend(["--exec", "bash", "-lc", f"echo {b64} | base64 -d | bash"])

        try:
            self._wsl_proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._wsl_pidfile = pidfile
            self._wsl_workdir = workdir
            self._wsl_distro = distro
            return (
                True,
                f"Launched WSL2 PX4 SITL ({spec.name}, inst={inst}, THR_MDL_FAC={thr_mdl_fac:.2f}, MPC_THR_HOVER={hover_thr:.4f})",
            )
        except FileNotFoundError:
            return False, "wsl.exe not found on this Windows machine."
        except Exception as exc:
            return False, f"Failed to launch WSL2 PX4 SITL: {exc}"
