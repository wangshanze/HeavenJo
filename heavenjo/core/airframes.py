"""Official PX4-Autopilot airframe specifications — Single Source of Truth in Rust Core (`heavenjo_rs`).

Builtin airframe parameters (`x500`, `iris`, `px4vision`, `typhoon_h480`, `qav250`) are loaded
directly from `heavenjo_rs` (Rust Core) with ZERO duplicate hardcoded constants in Python. Users
may still customize fields or load YAML profiles and serialize them back into Rust Core via
`to_rust_json()`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from heavenjo._rust_core import rust_core
from .frames import GRAVITY
from .thrust_mapper import (
    DEFAULT_THR_MDL_FAC,
    HoverCalibration,
    ThrustMapperConfig,
)


@dataclass
class RotorSpec:
    """Single rotor geometry and spin direction in PX4 FRD body frame."""

    pos_frd: Tuple[float, float, float]
    spin_dir: int
    ca_km: float
    allocation: Optional[Tuple[float, float]] = None


@dataclass
class SensorNoiseConfig:
    """Hardware-realistic IMU, Mag, Baro & Odometry sensor config (mirrors Rust `SensorConfig`)."""

    enabled: bool = False
    clip_imu: bool = True
    accel_range_mps2: float = 16.0 * GRAVITY
    gyro_range_rad_s: float = 34.90658503988659  # 2000 deg/s
    accel_noise_std: float = 0.02
    gyro_noise_std: float = 0.002
    mag_noise_std: float = 0.002
    baro_noise_std: float = 0.015
    pos_noise_std: float = 0.005
    vel_noise_std: float = 0.01
    att_noise_rad: float = 0.002
    accel_bias_frd: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    gyro_bias_frd: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_rust_json(self) -> str:
        return json.dumps(
            {
                "enabled": bool(self.enabled),
                "clip_imu": bool(self.clip_imu),
                "accel_range_mps2": float(self.accel_range_mps2),
                "gyro_range_rad_s": float(self.gyro_range_rad_s),
                "accel_noise_std": float(self.accel_noise_std),
                "gyro_noise_std": float(self.gyro_noise_std),
                "mag_noise_std": float(self.mag_noise_std),
                "baro_noise_std": float(self.baro_noise_std),
                "pos_noise_std": float(self.pos_noise_std),
                "vel_noise_std": float(self.vel_noise_std),
                "att_noise_rad": float(self.att_noise_rad),
                "accel_bias_frd": [float(x) for x in self.accel_bias_frd],
                "gyro_bias_frd": [float(x) for x in self.gyro_bias_frd],
            }
        )


@dataclass
class CrashConfig:
    """Ground-contact crash detection config (mirrors Rust `CrashConfig`)."""

    enabled: bool = True
    max_landing_speed_mps: float = 2.5
    max_landing_tilt_deg: float = 60.0
    disarm_on_crash: bool = False

    def to_rust_json(self) -> str:
        return json.dumps(asdict(self))


@dataclass
class DomainRandConfig:
    """Unified Sim-to-Real domain randomization config (mirrors Rust `DomainRandConfig`)."""

    enabled: bool = False
    mass_scale_range: Tuple[float, float] = (1.0, 1.0)
    inertia_scale_range: Tuple[float, float] = (1.0, 1.0)
    motor_constant_scale_range: Tuple[float, float] = (1.0, 1.0)
    motor_tau_scale_range: Tuple[float, float] = (1.0, 1.0)
    drag_scale_range: Tuple[float, float] = (1.0, 1.0)
    wind_ned_min: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_ned_max: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    battery_soc_range: Tuple[float, float] = (1.0, 1.0)
    enable_battery_sag: Optional[bool] = None
    sensor_noise_scale_range: Tuple[float, float] = (1.0, 1.0)
    action_delay_steps_range: Tuple[int, int] = (0, 0)
    obs_delay_steps_range: Tuple[int, int] = (0, 0)
    expose_randomized_params_to_controller: bool = False

    def to_rust_json(self) -> str:
        return json.dumps(
            {
                "enabled": bool(self.enabled),
                "mass_scale_range": [float(self.mass_scale_range[0]), float(self.mass_scale_range[1])],
                "inertia_scale_range": [float(self.inertia_scale_range[0]), float(self.inertia_scale_range[1])],
                "motor_constant_scale_range": [
                    float(self.motor_constant_scale_range[0]),
                    float(self.motor_constant_scale_range[1]),
                ],
                "motor_tau_scale_range": [
                    float(self.motor_tau_scale_range[0]),
                    float(self.motor_tau_scale_range[1]),
                ],
                "drag_scale_range": [float(self.drag_scale_range[0]), float(self.drag_scale_range[1])],
                "wind_ned_min": [float(x) for x in self.wind_ned_min],
                "wind_ned_max": [float(x) for x in self.wind_ned_max],
                "battery_soc_range": [float(self.battery_soc_range[0]), float(self.battery_soc_range[1])],
                "enable_battery_sag": self.enable_battery_sag,
                "sensor_noise_scale_range": [
                    float(self.sensor_noise_scale_range[0]),
                    float(self.sensor_noise_scale_range[1]),
                ],
                "action_delay_steps_range": [int(self.action_delay_steps_range[0]), int(self.action_delay_steps_range[1])],
                "obs_delay_steps_range": [int(self.obs_delay_steps_range[0]), int(self.obs_delay_steps_range[1])],
                "expose_randomized_params_to_controller": bool(self.expose_randomized_params_to_controller),
            }
        )


@dataclass
class BatteryConfig:
    """LiPo discharge + internal-resistance voltage sag model (mirrors Rust `BatteryConfig`)."""

    enabled: bool = False
    cells: int = 4
    full_voltage: float = 16.8
    nominal_voltage: float = 14.8
    empty_voltage: float = 14.0
    capacity_mah: float = 4300.0
    internal_resistance_ohm: float = 0.025
    hover_current_a: float = 20.0


@dataclass
class PX4Gains:
    """Official PX4 cascaded multicopter controller gains (mirrors Rust `PX4Gains`)."""

    mpc_xy_p: float = 0.95
    mpc_z_p: float = 1.0
    mpc_xy_vel_max: float = 12.0
    mpc_z_vel_max_up: float = 3.0
    mpc_z_vel_max_dn: float = 1.5
    mpc_xy_vel_p_acc: float = 1.8
    mpc_xy_vel_i_acc: float = 0.4
    mpc_xy_vel_d_acc: float = 0.2
    mpc_z_vel_p_acc: float = 4.0
    mpc_z_vel_i_acc: float = 2.0
    mpc_z_vel_d_acc: float = 0.0
    mpc_tiltmax_air_deg: float = 45.0
    mpc_thr_min: float = 0.12
    mpc_thr_max: float = 1.0
    mc_roll_p: float = 6.5
    mc_pitch_p: float = 6.5
    mc_yaw_p: float = 2.8
    mc_yaw_weight: float = 0.4
    mc_rollrate_max_deg: float = 220.0
    mc_pitchrate_max_deg: float = 220.0
    mc_yawrate_max_deg: float = 200.0
    mc_rollrate_p: float = 0.15
    mc_rollrate_i: float = 0.20
    mc_rollrate_d: float = 0.003
    mc_rr_int_lim: float = 0.30
    mc_pitchrate_p: float = 0.15
    mc_pitchrate_i: float = 0.20
    mc_pitchrate_d: float = 0.003
    mc_pr_int_lim: float = 0.30
    mc_yawrate_p: float = 0.20
    mc_yawrate_i: float = 0.10
    mc_yawrate_d: float = 0.0
    mc_yr_int_lim: float = 0.30
    dgyro_cutoff_hz: float = 30.0
    gyro_cutoff_hz: float = 40.0


@dataclass
class AirframeSpec:
    """Complete PX4 quadrotor physical & controller specification (canonical defaults from Rust Core)."""

    name: str
    px4_airframe_id: str
    description: str
    mass: float
    inertia_diag: Tuple[float, float, float]
    motor_constant: float
    moment_constant: float
    max_rot_velocity: float
    idle_rot_velocity: float
    time_constant_up: float
    time_constant_down: float
    rotor_drag_coeff: float
    rolling_moment_coeff: float
    linear_drag_coeff: Tuple[float, float, float] = (0.05, 0.05, 0.08)
    quad_drag_coeff: Tuple[float, float, float] = (0.02, 0.02, 0.04)
    collision_radius: float = 0.34
    input_scaling: Optional[float] = None
    classic: bool = False
    provenance: dict = field(default_factory=dict)
    provider: str = "local"
    firmware_hover: Optional[float] = None
    collision_half_height: float = 0.14
    landing_gear_height: float = 0.08
    rotors: List[RotorSpec] = field(default_factory=list)
    thr_mdl_fac: float = DEFAULT_THR_MDL_FAC
    gains: PX4Gains = field(default_factory=PX4Gains)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    sensor_noise: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)

    inertia_offdiag: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    @property
    def num_rotors(self) -> int:
        return len(self.rotors)

    def to_rust_json(self) -> str:
        """Serialize into the exact JSON schema accepted by Rust `heavenjo_core::AirframeSpec`."""
        return json.dumps(
            {
                "name": str(self.name),
                "px4_airframe_id": str(self.px4_airframe_id),
                "input_scaling": self.input_scaling, "classic": self.classic,
                "provenance": self.provenance,
                "provider": self.provider, "firmware_hover": self.firmware_hover,
                "mass": float(self.mass),
                "inertia_offdiag": list(self.inertia_offdiag),
                "inertia_diag": [float(x) for x in self.inertia_diag],
                "motor_constant": float(self.motor_constant),
                "moment_constant": float(self.moment_constant),
                "max_rot_velocity": float(self.max_rot_velocity),
                "idle_rot_velocity": float(self.idle_rot_velocity),
                "time_constant_up": float(self.time_constant_up),
                "time_constant_down": float(self.time_constant_down),
                "rotor_drag_coeff": float(self.rotor_drag_coeff),
                "rolling_moment_coeff": float(self.rolling_moment_coeff),
                "linear_drag_coeff": [float(x) for x in self.linear_drag_coeff],
                "quad_drag_coeff": [float(x) for x in self.quad_drag_coeff],
                "collision_radius": float(self.collision_radius),
                "landing_gear_height": float(self.landing_gear_height),
                "rotors": [
                    {
                        "pos_frd": [float(x) for x in r.pos_frd],
                        "spin_dir": float(r.spin_dir),
                        "ca_km": float(r.ca_km), "allocation": r.allocation,
                    }
                    for r in self.rotors
                ],
                "thr_mdl_fac": float(self.thr_mdl_fac),
                "gains": asdict(self.gains),
                "battery": {
                    "enabled": bool(self.battery.enabled),
                    "cells": int(self.battery.cells),
                    "full_voltage": float(self.battery.full_voltage),
                    "nominal_voltage": float(self.battery.nominal_voltage),
                    "empty_voltage": float(self.battery.empty_voltage),
                    "capacity_mah": float(self.battery.capacity_mah),
                    "internal_resistance_ohm": float(self.battery.internal_resistance_ohm),
                    "hover_current_a": float(self.battery.hover_current_a),
                },
            }
        )

    @classmethod
    def from_rust_json(cls, raw_json: str, description: str = "") -> "AirframeSpec":
        d = json.loads(raw_json)
        return cls(
            name=str(d["name"]),
            px4_airframe_id=str(d["px4_airframe_id"]),
            description=description or f"PX4 {d['px4_airframe_id']} (Rust Core canonical spec)",
            input_scaling=d.get("input_scaling"), classic=d.get("classic", False),
            provenance=d.get("provenance") or {},
            provider=d.get("provider", "local"), firmware_hover=d.get("firmware_hover"),
            mass=float(d["mass"]),
            inertia_offdiag=tuple(float(x) for x in d.get("inertia_offdiag", (0, 0, 0))),
            inertia_diag=tuple(float(x) for x in d["inertia_diag"]),
            motor_constant=float(d["motor_constant"]),
            moment_constant=float(d["moment_constant"]),
            max_rot_velocity=float(d["max_rot_velocity"]),
            idle_rot_velocity=float(d["idle_rot_velocity"]),
            time_constant_up=float(d["time_constant_up"]),
            time_constant_down=float(d["time_constant_down"]),
            rotor_drag_coeff=float(d["rotor_drag_coeff"]),
            rolling_moment_coeff=float(d["rolling_moment_coeff"]),
            linear_drag_coeff=tuple(float(x) for x in d["linear_drag_coeff"]),
            quad_drag_coeff=tuple(float(x) for x in d["quad_drag_coeff"]),
            collision_radius=float(d["collision_radius"]),
            landing_gear_height=float(d["landing_gear_height"]),
            rotors=[
                RotorSpec(
                    pos_frd=tuple(float(x) for x in r["pos_frd"]),
                    spin_dir=int(round(float(r["spin_dir"]))),
                    ca_km=float(r["ca_km"]), allocation=r.get("allocation"),
                )
                for r in d["rotors"]
            ],
            thr_mdl_fac=float(d["thr_mdl_fac"]),
            gains=PX4Gains(**d["gains"]),
            battery=BatteryConfig(**d["battery"]),
        )

    def hover_calibration(self, voltage: Optional[float] = None) -> HoverCalibration:
        """Compute exact analytical hover calibration directly in Rust Core."""
        raw = rust_core.airframe_hover_calibration_json(self.to_rust_json(), voltage)
        return HoverCalibration.from_dict(json.loads(raw))

    @property
    def max_specific_thrust(self) -> float:
        return self.hover_calibration().max_specific_thrust

    @property
    def hover_rot_velocity(self) -> float:
        return self.hover_calibration().hover_rot_velocity

    @property
    def hover_motor_cmd(self) -> float:
        return self.hover_calibration().hover_motor_cmd

    @property
    def hover_throttle(self) -> float:
        return self.hover_motor_cmd

    @property
    def hover_thrust_norm(self) -> float:
        return self.hover_calibration().hover_thrust_norm

    def make_thrust_mapper_config(self) -> ThrustMapperConfig:
        """Build Rust-derived ThrustMapperConfig for this airframe."""
        tm = rust_core.RustThrustMapper.from_spec_json(self.to_rust_json())
        return ThrustMapperConfig.from_rust_json(tm.config_json())

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: str | Path) -> "AirframeSpec":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        data["rotors"] = [RotorSpec(**r) for r in data["rotors"]]
        data["gains"] = PX4Gains(**data["gains"])
        data["battery"] = BatteryConfig(**data["battery"])
        data["sensor_noise"] = SensorNoiseConfig(**data.get("sensor_noise", {}))
        return cls(**data)


def make_x500_spec() -> AirframeSpec:
    """Load canonical Holybro X500 v2 (`4001_gz_x500`) spec directly from Rust Core."""
    return AirframeSpec.from_rust_json(
        rust_core.get_airframe_spec_json("x500"),
        description="Holybro X500 v2 (PX4 4001_gz_x500, canonical Rust Core spec)",
    )


def make_iris_spec() -> AirframeSpec:
    """Load canonical 3DR Iris (`10015_gazebo-classic_iris`) spec directly from Rust Core."""
    return AirframeSpec.from_rust_json(
        rust_core.get_airframe_spec_json("iris"),
        description="3DR Iris Quadrotor (PX4 10015_gazebo-classic_iris, canonical Rust Core spec)",
    )


def make_px4vision_spec() -> AirframeSpec:
    """Load canonical Holybro PX4Vision (`4006_gz_px4vision`) spec directly from Rust Core."""
    return AirframeSpec.from_rust_json(
        rust_core.get_airframe_spec_json("px4vision"),
        description="Holybro PX4Vision Autonomy Dev Kit (PX4 4006_gz_px4vision, canonical Rust Core spec)",
    )


def make_typhoon_h480_spec() -> AirframeSpec:
    """Load canonical Yuneec Typhoon H480 6-rotor hexarotor (`6011_gazebo-classic_typhoon_h480`) spec."""
    return AirframeSpec.from_rust_json(
        rust_core.get_airframe_spec_json("typhoon_h480"),
        description="Yuneec Typhoon H480 Hexarotor-X (PX4 6011_gazebo-classic_typhoon_h480, canonical Rust Core spec)",
    )


def make_qav250_spec() -> AirframeSpec:
    """Load canonical Holybro QAV250 agile FPV quadrotor (`4052_holybro_qav250`) spec."""
    return AirframeSpec.from_rust_json(
        rust_core.get_airframe_spec_json("qav250"),
        description="Holybro QAV250 250mm FPV Racer (PX4 4052_holybro_qav250, canonical Rust Core spec)",
    )


BUILTIN_AIRFRAMES: Dict[str, callable] = {
    key: (lambda k=key: AirframeSpec.from_rust_json(rust_core.get_airframe_spec_json(k)))
    for key in rust_core.list_builtin_airframes()
}


def get_airframe_spec(name_or_path: str | Path) -> AirframeSpec:
    """Load a built-in airframe from Rust Core or a custom YAML airframe profile."""
    key = str(name_or_path).strip().lower()
    if key in BUILTIN_AIRFRAMES:
        return BUILTIN_AIRFRAMES[key]()
    p = Path(name_or_path)
    if p.exists() and p.suffix.lower() in (".yaml", ".yml"):
        return AirframeSpec.from_yaml(p)
    raise KeyError(
        f"Unknown airframe '{name_or_path}'. Available built-ins: {list(BUILTIN_AIRFRAMES.keys())}"
    )
