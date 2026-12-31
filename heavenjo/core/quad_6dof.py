"""6-DoF Quadrotor Rigid-Body & Motor Dynamics — thin Python wrapper over Rust Core (`heavenjo_rs`).

All RK4 integration, aerodynamic drag, motor lag, battery sag, compliant landing-gear contact,
collision impulses, and hardware-realistic IMU/sensor simulation execute inside Rust Core.
Zero duplicate Python physics code remains in the production execution path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from heavenjo._rust_core import rust_core
from .airframes import AirframeSpec, CrashConfig, get_airframe_spec
from .frames import GRAVITY, quat_to_euler


@dataclass
class QuadState:
    """Full physical state of the quadrotor in PX4 NED / FRD frames."""

    pos_ned: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -1.5], dtype=np.float64))
    vel_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    quat_frd_to_ned: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64))
    omega_frd: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    motor_omega: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    acc_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    imu_accel_frd: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, -GRAVITY], dtype=np.float64))
    battery_soc: float = 1.0
    battery_voltage: float = 14.8
    sim_time: float = 0.0
    armed: bool = True
    on_ground: bool = False
    crashed: bool = False
    last_impact_speed_mps: float = 0.0
    _rust_owner: Optional[object] = field(default=None, repr=False, compare=False)

    @property
    def euler_rpy(self) -> Tuple[float, float, float]:
        return quat_to_euler(self.quat_frd_to_ned)

    def copy(self) -> "QuadState":
        return QuadState(
            pos_ned=self.pos_ned.copy(),
            vel_ned=self.vel_ned.copy(),
            quat_frd_to_ned=self.quat_frd_to_ned.copy(),
            omega_frd=self.omega_frd.copy(),
            motor_omega=self.motor_omega.copy(),
            acc_ned=self.acc_ned.copy(),
            imu_accel_frd=self.imu_accel_frd.copy(),
            battery_soc=self.battery_soc,
            battery_voltage=self.battery_voltage,
            sim_time=self.sim_time,
            armed=self.armed,
            on_ground=self.on_ground,
            crashed=self.crashed,
            last_impact_speed_mps=self.last_impact_speed_mps,
        )

    @classmethod
    def from_rust_dict(cls, d: dict, owner: Optional[object] = None) -> "QuadState":
        return cls(
            pos_ned=np.array(d["pos_ned"], dtype=np.float64),
            vel_ned=np.array(d["vel_ned"], dtype=np.float64),
            quat_frd_to_ned=np.array(d["quat_frd_to_ned"], dtype=np.float64),
            omega_frd=np.array(d["omega_frd"], dtype=np.float64),
            motor_omega=np.array(d["motor_omega"], dtype=np.float64),
            acc_ned=np.array(d["acc_ned"], dtype=np.float64),
            imu_accel_frd=np.array(d["imu_accel_frd"], dtype=np.float64),
            battery_soc=float(d["battery_soc"]),
            battery_voltage=float(d["battery_voltage"]),
            sim_time=float(d["sim_time"]),
            armed=bool(d["armed"]),
            on_ground=bool(d["on_ground"]),
            crashed=bool(d["crashed"]),
            last_impact_speed_mps=float(d.get("last_impact_speed_mps", 0.0)),
            _rust_owner=owner,
        )


class Quad6DoF:
    """Rust-backed 6-DoF quadrotor physics engine with full Python API compatibility."""

    def __init__(
        self,
        spec: str | AirframeSpec = "x500",
        seed: Optional[int] = None,
        crash_cfg: Optional[CrashConfig] = None,
    ):
        self.spec: AirframeSpec = get_airframe_spec(spec) if isinstance(spec, str) else spec
        self.crash_cfg: CrashConfig = crash_cfg or CrashConfig()
        self._rs = rust_core.RustQuadDynamics(
            self.spec.to_rust_json(),
            self.spec.sensor_noise.to_rust_json(),
            self.crash_cfg.to_rust_json(),
            int(seed or 0),
        )
        self.state: QuadState = QuadState.from_rust_dict(self._rs.state_dict(), owner=self._rs)

    def _sync_mutable_fields_to_rust(self) -> None:
        self._rs.set_armed(bool(self.state.armed))
        self._rs.set_battery_voltage(float(self.state.battery_voltage))

    def _pull_state(self) -> QuadState:
        self.state = QuadState.from_rust_dict(self._rs.state_dict(), owner=self._rs)
        return self.state

    def reseed(self, seed: int) -> None:
        """Deterministically reseed the Rust sensor PRNG."""
        self._rs.reseed(int(seed) & 0xFFFFFFFFFFFFFFFF)

    def reset(
        self,
        pos_ned: Optional[np.ndarray] = None,
        vel_ned: Optional[np.ndarray] = None,
        quat_frd_to_ned: Optional[np.ndarray] = None,
        hover_init: bool = True,
        armed: bool = True,
        battery_soc: float = 1.0,
    ) -> QuadState:
        p = [0.0, 0.0, -1.5] if pos_ned is None else [float(x) for x in pos_ned]
        v = [0.0, 0.0, 0.0] if vel_ned is None else [float(x) for x in vel_ned]
        q = [1.0, 0.0, 0.0, 0.0] if quat_frd_to_ned is None else [float(x) for x in quat_frd_to_ned]
        self._rs.reset(p, v, q, bool(hover_init), bool(armed), float(battery_soc))
        return self._pull_state()

    def step(
        self,
        motor_cmd: np.ndarray,
        dt: float,
        wind_ned: Optional[np.ndarray] = None,
    ) -> QuadState:
        self._sync_mutable_fields_to_rust()
        u = [float(x) for x in np.asarray(motor_cmd, dtype=np.float64).ravel()[: self.spec.num_rotors]]
        w = None if wind_ned is None else [float(wind_ned[0]), float(wind_ned[1]), float(wind_ned[2])]
        self._rs.step(u, float(dt), w)
        return self._pull_state()

    def motor_commands_to_target_omega(self, motor_cmd: np.ndarray, armed: bool = True) -> np.ndarray:
        self._sync_mutable_fields_to_rust()
        u = [float(x) for x in np.asarray(motor_cmd, dtype=np.float64).ravel()[: self.spec.num_rotors]]
        return np.array(self._rs.motor_cmd_to_target_omega(u, bool(armed)), dtype=np.float64)

    def apply_collision_impulse(
        self,
        normal_ned: np.ndarray,
        penetration_m: float = 0.0,
        restitution: float = 0.35,
        crash_disarm: bool = True,
    ) -> QuadState:
        n = [float(normal_ned[0]), float(normal_ned[1]), float(normal_ned[2])]
        self._rs.apply_collision_impulse(n, float(penetration_m), float(restitution), bool(crash_disarm))
        return self._pull_state()

    def get_noisy_sensors(self) -> Dict[str, object]:
        """Sample hardware-realistic sensor measurements (strictly separated from ground-truth state)."""
        d = self._rs.sample_sensors()
        return {
            "accel_frd": np.array(d["accel_frd"], dtype=np.float64),
            "gyro_frd": np.array(d["gyro_frd"], dtype=np.float64),
            "mag_frd": np.array(d["mag_frd"], dtype=np.float64),
            "baro_pressure_hpa": float(d["baro_pressure_hpa"]),
            "baro_alt_msl_m": float(d["baro_alt_msl_m"]),
            "pos_ned": np.array(d["pos_ned"], dtype=np.float64),
            "vel_ned": np.array(d["vel_ned"], dtype=np.float64),
            "quat_frd_to_ned": np.array(d["quat_frd_to_ned"], dtype=np.float64),
            "accel_saturated": bool(d["accel_saturated"]),
            "gyro_saturated": bool(d["gyro_saturated"]),
        }
