"""Built-in Virtual PX4 MAVLink v2 UDP Server — thin wrapper over Rust Core (`heavenjo_rs`).

Delegates all MAVLink v2 framing, UDP I/O, PX4 offboard FSM, `PARAM_REQUEST_READ`, and telemetry
publishing directly to `heavenjo_core::mavlink::VirtualPX4Server`, guaranteeing 1:1 parity with
HeavenJo Studio.
"""

from __future__ import annotations

import enum
from typing import Tuple

import numpy as np

from heavenjo._rust_core import rust_core
from heavenjo.core.airframes import AirframeSpec, make_x500_spec
from heavenjo.core.quad_6dof import QuadState
from heavenjo.core.soft_px4 import ControlMode


class FlightFSM(str, enum.Enum):
    DISARMED = "DISARMED"
    HOLD = "HOLD"
    TAKEOFF = "TAKEOFF"
    OFFBOARD = "OFFBOARD"
    LAND = "LAND"


class VirtualPX4Server:
    """Non-blocking MAVLink v2 UDP server backed directly by Rust `VirtualPX4Server`."""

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
        self._rs = rust_core.RustVirtualPX4Server(int(client_port), int(server_port))
        self._rs.set_spec_json(make_x500_spec().to_rust_json())
        self._hold_pos_ned = np.array([0.0, 0.0, -1.5], dtype=np.float64)
        self._hold_yaw = 0.0

    def set_airframe_params(self, spec: AirframeSpec) -> None:
        self._rs.set_spec_json(spec.to_rust_json())

    @property
    def is_running(self) -> bool:
        return bool(self._rs.is_running())

    @property
    def rx_packet_count(self) -> int:
        return int(self._rs.rx_packets())

    @property
    def mpc_thr_hover(self) -> float:
        return float(self._rs.mpc_thr_hover())

    @property
    def thr_mdl_fac(self) -> float:
        return float(self._rs.thr_mdl_fac())

    @property
    def fsm(self) -> FlightFSM:
        return FlightFSM(self._rs.fsm())

    @fsm.setter
    def fsm(self, value: FlightFSM | str) -> None:
        s = value.value if isinstance(value, FlightFSM) else str(value)
        self._rs.set_fsm(s)

    @property
    def armed(self) -> bool:
        return bool(self._rs.armed())

    @armed.setter
    def armed(self, value: bool) -> None:
        self._rs.set_armed(bool(value))

    @property
    def hold_pos_ned(self) -> np.ndarray:
        return self._hold_pos_ned

    @hold_pos_ned.setter
    def hold_pos_ned(self, pos: np.ndarray) -> None:
        self._hold_pos_ned = np.asarray(pos, dtype=np.float64).copy()
        self._rs.set_hold_pose([float(x) for x in self._hold_pos_ned], float(self._hold_yaw))

    @property
    def hold_yaw(self) -> float:
        return self._hold_yaw

    @hold_yaw.setter
    def hold_yaw(self, yaw: float) -> None:
        self._hold_yaw = float(yaw)
        self._rs.set_hold_pose([float(x) for x in self._hold_pos_ned], float(self._hold_yaw))

    def start(self) -> None:
        self._rs.start()

    def stop(self) -> None:
        self._rs.stop()

    def poll(self, state: QuadState) -> Tuple[ControlMode, np.ndarray, bool]:
        owner = getattr(state, "_rust_owner", None)
        if owner is not None:
            mode_s, act, armed = self._rs.poll_from_dynamics(owner)
        else:
            mode_s, act, armed = self._rs.poll_state(
                [float(x) for x in state.pos_ned],
                [float(x) for x in state.vel_ned],
                [float(x) for x in state.quat_frd_to_ned],
                [float(x) for x in state.omega_frd],
                float(state.battery_soc),
                float(state.battery_voltage),
                float(state.sim_time),
                bool(state.armed),
                bool(state.on_ground),
            )
        mode = ControlMode(mode_s)
        arr = np.array(act, dtype=np.float64)
        if mode != ControlMode.ATTITUDE:
            arr = arr[:4]
        return mode, arr, bool(armed)
