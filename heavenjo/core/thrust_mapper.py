"""Unified 3-layer thrust & CTBR conversion model — thin Python wrapper over Rust Core (`heavenjo_rs`).

All numerical conversions execute directly inside `heavenjo_core::thrust_mapper` to guarantee
1:1 parity across Python API, Rust single/batch simulation, HeavenJo Studio, and WSL2 PX4 SITL.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Tuple

from heavenjo._rust_core import rust_core
from .frames import GRAVITY

DEFAULT_THR_MDL_FAC: float = 1.0


def motor_cmd_to_px4_thrust(u: float, thr_mdl_fac: float = DEFAULT_THR_MDL_FAC) -> float:
    """Exact PX4 `FunctionMotors` forward curve: motor command `u` in [0, 1] -> `T_norm` in [0, 1]."""
    return float(rust_core.motor_cmd_to_px4_thrust(float(u), float(thr_mdl_fac)))


def px4_thrust_to_motor_cmd(thrust_norm: float, thr_mdl_fac: float = DEFAULT_THR_MDL_FAC) -> float:
    """Exact PX4 `FunctionMotors` inverse curve: `T_norm` in [0, 1] -> motor command `u` in [0, 1]."""
    return float(rust_core.px4_thrust_to_motor_cmd(float(thrust_norm), float(thr_mdl_fac)))


@dataclass
class HoverCalibration:
    """Analytical hover calibration result for any quadrotor airframe."""

    mass: float
    gravity: float
    num_rotors: int
    motor_constant: float
    idle_rot_velocity: float
    max_rot_velocity: float
    thr_mdl_fac: float
    voltage: float
    voltage_scale: float
    hover_rot_velocity: float
    hover_motor_cmd: float
    hover_thrust_norm: float
    max_specific_thrust: float

    @classmethod
    def from_dict(cls, d: dict) -> "HoverCalibration":
        return cls(
            mass=float(d["mass"]),
            gravity=float(d["gravity"]),
            num_rotors=int(d["num_rotors"]),
            motor_constant=float(d["motor_constant"]),
            idle_rot_velocity=float(d["idle_rot_velocity"]),
            max_rot_velocity=float(d["max_rot_velocity"]),
            thr_mdl_fac=float(d["thr_mdl_fac"]),
            voltage=float(d["voltage"]),
            voltage_scale=float(d["voltage_scale"]),
            hover_rot_velocity=float(d["hover_rot_velocity"]),
            hover_motor_cmd=float(d["hover_motor_cmd"]),
            hover_thrust_norm=float(d["hover_thrust_norm"]),
            max_specific_thrust=float(d["max_specific_thrust"]),
        )


def _curve_mode_to_rust(mode: str) -> str:
    m = mode.strip().lower()
    if m == "blended":
        return "Blended"
    if m == "linear":
        return "Linear"
    return "Quadratic"


def _curve_mode_from_rust(mode: str) -> str:
    return mode.strip().lower()


@dataclass
class ThrustMapperConfig:
    """Serializable configuration mirroring `heavenjo_core::ThrustMapperConfig`."""

    mass: float = 2.0643076923076924
    num_rotors: int = 4
    motor_constant: float = 8.54858e-6
    idle_rot_velocity: float = 150.0
    max_rot_velocity: float = 1000.0
    gravity: float = GRAVITY
    hover_throttle: float = 0.728744
    hover_thrust_norm: float = 0.531068
    curve_mode: str = "quadratic"
    idle_ratio: float = 150.0 / 850.0
    thr_mdl_fac: float = DEFAULT_THR_MDL_FAC
    min_throttle: float = 0.0
    max_throttle: float = 1.0
    max_roll_rate_rad: float = 3.839724354387525
    max_pitch_rate_rad: float = 3.839724354387525
    max_yaw_rate_rad: float = 3.490658503988659
    nominal_voltage: float = 0.0

    @classmethod
    def from_motor_params(
        cls,
        mass: float,
        motor_constant: float,
        idle_rot_velocity: float,
        max_rot_velocity: float,
        max_roll_rate_deg: float = 220.0,
        max_pitch_rate_deg: float = 220.0,
        max_yaw_rate_deg: float = 200.0,
        nominal_voltage: float = 0.0,
        num_rotors: int = 4,
        thr_mdl_fac: float = DEFAULT_THR_MDL_FAC,
        gravity: float = GRAVITY,
    ) -> "ThrustMapperConfig":
        import math

        n = max(int(num_rotors), 1)
        omega_h = math.sqrt(max(mass * gravity / (n * max(motor_constant, 1e-12)), 0.0))
        span = max(max_rot_velocity - idle_rot_velocity, 1e-6)
        u_h = max(0.0, min(1.0, (omega_h - idle_rot_velocity) / span))
        k = max(0.0, min(1.0, float(thr_mdl_fac)))
        t_h = motor_cmd_to_px4_thrust(u_h, k)
        return cls(
            mass=float(mass),
            num_rotors=n,
            motor_constant=float(motor_constant),
            idle_rot_velocity=float(idle_rot_velocity),
            max_rot_velocity=float(max_rot_velocity),
            gravity=float(gravity),
            hover_throttle=u_h,
            hover_thrust_norm=t_h,
            curve_mode="quadratic",
            idle_ratio=idle_rot_velocity / span,
            thr_mdl_fac=k,
            min_throttle=0.0,
            max_throttle=1.0,
            max_roll_rate_rad=math.radians(max_roll_rate_deg),
            max_pitch_rate_rad=math.radians(max_pitch_rate_deg),
            max_yaw_rate_rad=math.radians(max_yaw_rate_deg),
            nominal_voltage=float(nominal_voltage),
        )

    def to_rust_json(self) -> str:
        return json.dumps(
            {
                "mass": float(self.mass),
                "num_rotors": int(self.num_rotors),
                "motor_constant": float(self.motor_constant),
                "idle_rot_velocity": float(self.idle_rot_velocity),
                "max_rot_velocity": float(self.max_rot_velocity),
                "gravity": float(self.gravity),
                "hover_throttle": float(self.hover_throttle),
                "hover_thrust_norm": float(self.hover_thrust_norm),
                "curve_mode": _curve_mode_to_rust(self.curve_mode),
                "idle_ratio": float(self.idle_ratio),
                "thr_mdl_fac": float(self.thr_mdl_fac),
                "min_throttle": float(self.min_throttle),
                "max_throttle": float(self.max_throttle),
                "max_roll_rate_rad": float(self.max_roll_rate_rad),
                "max_pitch_rate_rad": float(self.max_pitch_rate_rad),
                "max_yaw_rate_rad": float(self.max_yaw_rate_rad),
                "nominal_voltage": float(self.nominal_voltage),
            }
        )

    @classmethod
    def from_rust_json(cls, raw_json: str) -> "ThrustMapperConfig":
        d = json.loads(raw_json)
        return cls(
            mass=float(d["mass"]),
            num_rotors=int(d["num_rotors"]),
            motor_constant=float(d["motor_constant"]),
            idle_rot_velocity=float(d["idle_rot_velocity"]),
            max_rot_velocity=float(d["max_rot_velocity"]),
            gravity=float(d["gravity"]),
            hover_throttle=float(d["hover_throttle"]),
            hover_thrust_norm=float(d["hover_thrust_norm"]),
            curve_mode=_curve_mode_from_rust(str(d["curve_mode"])),
            idle_ratio=float(d["idle_ratio"]),
            thr_mdl_fac=float(d["thr_mdl_fac"]),
            min_throttle=float(d["min_throttle"]),
            max_throttle=float(d["max_throttle"]),
            max_roll_rate_rad=float(d["max_roll_rate_rad"]),
            max_pitch_rate_rad=float(d["max_pitch_rate_rad"]),
            max_yaw_rate_rad=float(d["max_yaw_rate_rad"]),
            nominal_voltage=float(d["nominal_voltage"]),
        )


class ThrustMapper:
    """Thin Python wrapper delegating all 3-layer CTBR math directly to Rust `ThrustMapper`."""

    def __init__(self, cfg: ThrustMapperConfig):
        self.cfg = cfg
        self._rs = rust_core.RustThrustMapper(cfg.to_rust_json())

    def voltage_scale(self, voltage: float = 0.0) -> float:
        return float(self._rs.voltage_scale(float(voltage)))

    def specific_thrust_to_motor_cmd(self, c_mps2: float, voltage: float = 0.0) -> float:
        return float(self._rs.specific_thrust_to_motor_cmd(float(c_mps2), float(voltage)))

    def specific_thrust_to_throttle(self, c_mps2: float, voltage: float = 0.0) -> float:
        return float(self._rs.specific_thrust_to_throttle(float(c_mps2), float(voltage)))

    def motor_cmd_to_specific_thrust(self, u: float, voltage: float = 0.0) -> float:
        return float(self._rs.motor_cmd_to_specific_thrust(float(u), float(voltage)))

    def throttle_to_specific_thrust(self, u: float, voltage: float = 0.0) -> float:
        return float(self._rs.throttle_to_specific_thrust(float(u), float(voltage)))

    def motor_cmd_to_px4_thrust(self, u: float) -> float:
        return motor_cmd_to_px4_thrust(u, self.cfg.thr_mdl_fac)

    def px4_thrust_to_motor_cmd(self, thrust_norm: float) -> float:
        return px4_thrust_to_motor_cmd(thrust_norm, self.cfg.thr_mdl_fac)

    def specific_thrust_to_px4_thrust(self, c_mps2: float, voltage: float = 0.0) -> float:
        return float(self._rs.specific_thrust_to_px4_thrust(float(c_mps2), float(voltage)))

    def px4_thrust_to_specific_thrust(self, thrust_norm: float, voltage: float = 0.0) -> float:
        return float(self._rs.px4_thrust_to_specific_thrust(float(thrust_norm), float(voltage)))

    def map_ctbr_to_px4(
        self, c_mps2: float, wx: float, wy: float, wz: float, voltage: float = 0.0
    ) -> Tuple[float, float, float, float]:
        t = self._rs.map_ctbr_to_px4(float(c_mps2), float(wx), float(wy), float(wz), float(voltage))
        return (float(t[0]), float(t[1]), float(t[2]), float(t[3]))

    def hover_calibration(self, voltage: float = 0.0) -> HoverCalibration:
        return HoverCalibration.from_dict(json.loads(self._rs.hover_calibration_json(float(voltage))))
