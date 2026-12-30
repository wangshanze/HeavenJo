"""1:1 PX4-Style Cascaded Soft Flight Controller — thin Python wrapper over Rust Core (`heavenjo_rs`).

All POS -> VEL -> ATT -> RATE -> Control Allocation -> Motor Thrust Linearization math executes
directly inside `heavenjo_core::soft_px4`, guaranteeing bit-exact parity across Python and Rust.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from heavenjo._rust_core import rust_core
from .airframes import AirframeSpec
from .quad_6dof import QuadState
from .thrust_mapper import ThrustMapper


class ControlMode(str, enum.Enum):
    """Supported control abstraction levels (identical across Python, Rust, Studio, and MAVLink)."""

    POSITION = "position"    # [px, py, pz, yaw] in NED / rad
    VELOCITY = "velocity"    # [vx, vy, vz, yaw_rate] in NED / rad/s
    ATTITUDE = "attitude"    # [thrust_norm, qw, qx, qy, qz] OR [thrust_norm, roll, pitch, yaw]
    CTBR = "ctbr"            # [c_specific_mps2, wx, wy, wz] in FRD (c = g at hover)
    CTBR_NORM = "ctbr_norm"  # [thrust_norm, wx, wy, wz] in PX4 normalized thrust [0, 1]
    MOTOR = "motor"          # [u0, u1, u2, u3] in [0, 1]


@dataclass
class ControlDebug:
    """Lightweight diagnostic summary container."""

    mode: ControlMode = ControlMode.POSITION
    motor_cmd: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))


class PX4ControlAllocator:
    """Thin wrapper over Rust `heavenjo_core::PX4ControlAllocator`."""

    def __init__(self, spec: AirframeSpec):
        self.spec = spec
        self._rs = rust_core.RustPX4ControlAllocator(spec.to_rust_json())

    def allocate(self, torque_norm: np.ndarray, thrust_norm: float) -> np.ndarray:
        t = [float(torque_norm[0]), float(torque_norm[1]), float(torque_norm[2])]
        out = self._rs.allocate(t, float(thrust_norm))
        return np.array(out, dtype=np.float64)


class SoftPX4Controller:
    """Thin Python wrapper over Rust `heavenjo_core::SoftPX4Controller`."""

    def __init__(self, spec: AirframeSpec):
        self.spec = spec
        self.gains = spec.gains
        self.allocator = PX4ControlAllocator(spec)
        self.thrust_mapper = ThrustMapper(spec.make_thrust_mapper_config())
        self._rs = rust_core.RustSoftPX4Controller(spec.to_rust_json())
        self.last_debug = ControlDebug()

    def reset(self, yaw_init: float = 0.0) -> None:
        self._rs.reset(float(yaw_init))

    def compute_motor_commands(
        self,
        state: QuadState,
        action: np.ndarray,
        mode: ControlMode | str,
        dt: float,
    ) -> np.ndarray:
        mode_enum = ControlMode(mode) if isinstance(mode, str) else mode
        act_list = [float(x) for x in np.asarray(action, dtype=np.float64).ravel()[:5]]
        owner = getattr(state, "_rust_owner", None)
        if owner is not None:
            owner.set_battery_voltage(float(state.battery_voltage))
            u = self._rs.compute_motor_commands_from_dynamics(owner, act_list, mode_enum.value, float(dt))
        else:
            u = self._rs.compute_motor_commands(
                [float(x) for x in state.pos_ned],
                [float(x) for x in state.vel_ned],
                [float(x) for x in state.quat_frd_to_ned],
                [float(x) for x in state.omega_frd],
                float(state.battery_voltage),
                act_list,
                mode_enum.value,
                float(dt),
            )
        out = np.array(u, dtype=np.float64)
        self.last_debug = ControlDebug(mode=mode_enum, motor_cmd=out.copy())
        return out
