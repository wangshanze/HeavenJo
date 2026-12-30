"""Official PX4-Autopilot airframe specifications and parameter registry.

All default parameters are sourced directly from official PX4-Autopilot repositories:
  1. `x500` — Holybro X500 v2 (`4001_gz_x500` + `PX4-gazebo-models/models/x500_base/model.sdf` + `x500/model.sdf`)
  2. `iris` — 3DR Iris Quadrotor (`10015_gazebo-classic_iris` + `PX4-SITL_gazebo-classic/models/iris/iris.sdf.jinja`)

Coordinate convention for rotor positions: PX4 FRD body frame (+X forward, +Y right, +Z down).
Spin direction: +1 = CCW viewed from above (produces +Z FRD yaw reaction torque),
                -1 = CW viewed from above (produces -Z FRD yaw reaction torque).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from .frames import GRAVITY
from .thrust_mapper import (
    DEFAULT_THR_MDL_FAC,
    HoverCalibration,
    ThrustMapper,
    ThrustMapperConfig,
    motor_cmd_to_px4_thrust,
)


@dataclass
class RotorSpec:
    """Single rotor geometry and spin direction in PX4 FRD body frame."""

    pos_frd: Tuple[float, float, float]  # (px, py, pz) in meters
    spin_dir: int  # +1 (CCW -> +Z FRD yaw reaction) or -1 (CW -> -Z FRD yaw reaction)
    ca_km: float  # PX4 Control Allocation KM parameter sign/value (e.g., +0.05 / -0.05)


@dataclass
class SensorNoiseConfig:
    """Configurable IMU and odometry measurement noise (zero by default for deterministic RL)."""

    enabled: bool = False
    accel_noise_std: float = 0.05       # m/s^2 (white noise)
    gyro_noise_std: float = 0.005       # rad/s
    pos_noise_std: float = 0.005        # m
    vel_noise_std: float = 0.01         # m/s
    att_noise_rad: float = 0.002        # rad


@dataclass
class BatteryConfig:
    """Simple LiPo discharge + internal-resistance voltage sag model."""

    enabled: bool = False
    cells: int = 4                      # 4S default
    full_voltage: float = 16.8          # 4.2 V/cell
    nominal_voltage: float = 14.8       # 3.7 V/cell
    empty_voltage: float = 14.0         # 3.5 V/cell
    capacity_mah: float = 4000.0
    internal_resistance_ohm: float = 0.025
    hover_current_a: float = 18.0


@dataclass
class PX4Gains:
    """Official PX4 cascaded multicopter controller gains (serializable for SITL calibration)."""

    # Position loop (mc_pos_control)
    mpc_xy_p: float = 0.95
    mpc_z_p: float = 1.0
    mpc_xy_vel_max: float = 12.0
    mpc_z_vel_max_up: float = 3.0
    mpc_z_vel_max_dn: float = 1.5

    # Velocity loop (mc_pos_control)
    mpc_xy_vel_p_acc: float = 1.8
    mpc_xy_vel_i_acc: float = 0.4
    mpc_xy_vel_d_acc: float = 0.2
    mpc_z_vel_p_acc: float = 4.0
    mpc_z_vel_i_acc: float = 2.0
    mpc_z_vel_d_acc: float = 0.0
    mpc_tiltmax_air_deg: float = 45.0
    mpc_thr_min: float = 0.12
    mpc_thr_max: float = 1.0

    # Attitude loop (mc_att_control)
    mc_roll_p: float = 6.5
    mc_pitch_p: float = 6.5
    mc_yaw_p: float = 2.8
    mc_yaw_weight: float = 0.4
    mc_rollrate_max_deg: float = 220.0
    mc_pitchrate_max_deg: float = 220.0
    mc_yawrate_max_deg: float = 200.0

    # Rate loop (mc_rate_control)
    mc_rollrate_k: float = 1.0
    mc_rollrate_p: float = 0.15
    mc_rollrate_i: float = 0.20
    mc_rollrate_d: float = 0.003
    mc_rollrate_ff: float = 0.0
    mc_rr_int_lim: float = 0.30

    mc_pitchrate_k: float = 1.0
    mc_pitchrate_p: float = 0.15
    mc_pitchrate_i: float = 0.20
    mc_pitchrate_d: float = 0.003
    mc_pitchrate_ff: float = 0.0
    mc_pr_int_lim: float = 0.30

    mc_yawrate_k: float = 1.0
    mc_yawrate_p: float = 0.20
    mc_yawrate_i: float = 0.10
    mc_yawrate_d: float = 0.0
    mc_yawrate_ff: float = 0.0
    mc_yr_int_lim: float = 0.30

    # Derivative low-pass cutoff (Hz) matching IMU_DGYRO_CUTOFF
    dgyro_cutoff_hz: float = 30.0


@dataclass
class AirframeSpec:
    """Complete official PX4 quadrotor physical & controller specification."""

    name: str
    px4_airframe_id: str
    description: str

    # Mass & Inertia (FRD principal frame, base_link + rotors combined)
    mass: float
    inertia_diag: Tuple[float, float, float]  # (Ixx, Iyy, Izz) kg*m^2

    # Official Gazebo MulticopterMotorModel parameters
    motor_constant: float           # k_f [N / (rad/s)^2]
    moment_constant: float          # k_m [m], tau_z = spin_dir * k_m * F
    max_rot_velocity: float         # omega_max [rad/s]
    idle_rot_velocity: float        # omega_min [rad/s] (when armed at u=0)
    time_constant_up: float         # tau_up [s]
    time_constant_down: float       # tau_down [s]
    rotor_drag_coeff: float         # k_drag [N*s/rad / (m/s)]
    rolling_moment_coeff: float     # k_roll

    # Body aerodynamic drag (linear + quadratic in body FRD frame)
    linear_drag_coeff: Tuple[float, float, float] = (0.05, 0.05, 0.08)
    quad_drag_coeff: Tuple[float, float, float] = (0.02, 0.02, 0.04)

    # Collision & landing geometry
    collision_radius: float = 0.34
    collision_half_height: float = 0.14
    landing_gear_height: float = 0.24  # CoM height above ground when landed (m)

    # Rotor layout in PX4 FRD
    rotors: List[RotorSpec] = field(default_factory=list)
    thr_mdl_fac: float = DEFAULT_THR_MDL_FAC

    # Controller, battery, noise, and calibration metadata
    gains: PX4Gains = field(default_factory=PX4Gains)
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    noise: SensorNoiseConfig = field(default_factory=SensorNoiseConfig)
    mjcf_rel_path: Optional[str] = None
    calibration_source: str = "px4_official_defaults"

    @property
    def num_rotors(self) -> int:
        return len(self.rotors)

    @property
    def max_thrust_per_rotor(self) -> float:
        return self.motor_constant * (self.max_rot_velocity ** 2)

    @property
    def max_total_thrust(self) -> float:
        return self.num_rotors * self.max_thrust_per_rotor

    @property
    def max_specific_thrust(self) -> float:
        return self.max_total_thrust / self.mass

    @property
    def hover_rot_velocity(self) -> float:
        t_hover = (self.mass * GRAVITY) / self.num_rotors
        return math.sqrt(max(t_hover / self.motor_constant, 0.0))

    @property
    def hover_motor_cmd(self) -> float:
        span = max(self.max_rot_velocity - self.idle_rot_velocity, 1e-6)
        return float(np.clip((self.hover_rot_velocity - self.idle_rot_velocity) / span, 0.05, 0.95))

    @property
    def hover_throttle(self) -> float:
        return self.hover_motor_cmd

    @property
    def hover_thrust_norm(self) -> float:
        return motor_cmd_to_px4_thrust(self.hover_motor_cmd, self.thr_mdl_fac)

    def hover_calibration(self, voltage: Optional[float] = None) -> HoverCalibration:
        """Compute full analytical hover calibration (works for built-in and custom airframes)."""
        mapper = ThrustMapper(self.make_thrust_mapper_config())
        v = (self.battery.nominal_voltage if self.battery.enabled else 0.0) if voltage is None else float(voltage)
        return mapper.hover_calibration(voltage=v)

    def make_thrust_mapper_config(self) -> ThrustMapperConfig:
        """Build analytically matched ThrustMapperConfig for this airframe."""
        nom_v = self.battery.nominal_voltage if self.battery.enabled else 0.0
        return ThrustMapperConfig.from_motor_params(
            mass=self.mass,
            motor_constant=self.motor_constant,
            idle_rot_velocity=self.idle_rot_velocity,
            max_rot_velocity=self.max_rot_velocity,
            num_rotors=self.num_rotors,
            thr_mdl_fac=self.thr_mdl_fac,
            max_roll_rate_deg=self.gains.mc_rollrate_max_deg,
            max_pitch_rate_deg=self.gains.mc_pitchrate_max_deg,
            max_yaw_rate_deg=self.gains.mc_yawrate_max_deg,
            nominal_voltage=nom_v,
            gravity=GRAVITY,
        )

    def to_yaml(self, path: Path) -> None:
        """Save airframe spec (including calibrated gains) to YAML."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            yaml.safe_dump(asdict(self), f, sort_keys=False, allow_unicode=True)


def make_x500_spec() -> AirframeSpec:
    """Official PX4 Holybro X500 v2 (`4001_gz_x500` + `x500_base/model.sdf`).

    Mass: base_link (2.0 kg) + 4 * rotor (0.016076923076923075 kg) = 2.0643076923076923 kg
    Inertia (parallel-axis combined with 4 rotors at (+-0.174, +-0.174, -0.06)):
      Ixx = 0.0216667 + 0.0021790 = 0.0238457
      Iyy = 0.0216667 + 0.0021790 = 0.0238457
      Izz = 0.0400000 + 0.0038939 = 0.0438939
    Rotor order matches PX4 `4001_gz_x500` (FRD):
      0: Front-Right (+0.174, +0.174, -0.06), CCW (+1)
      1: Rear-Left   (-0.174, -0.174, -0.06), CCW (+1)
      2: Front-Left  (+0.174, -0.174, -0.06), CW  (-1)
      3: Rear-Right  (-0.174, +0.174, -0.06), CW  (-1)
    """
    m_base = 2.0
    m_rotor = 0.016076923076923075
    mass = m_base + 4.0 * m_rotor
    ixx = 0.02166666666666667 + 4.0 * m_rotor * (0.174 ** 2 + 0.06 ** 2)
    iyy = 0.02166666666666667 + 4.0 * m_rotor * (0.174 ** 2 + 0.06 ** 2)
    izz = 0.04000000000000001 + 4.0 * m_rotor * (0.174 ** 2 + 0.174 ** 2)

    return AirframeSpec(
        name="x500",
        px4_airframe_id="4001_gz_x500",
        description="Official PX4 Holybro X500 v2 Quadrotor (Gazebo x500_base + x500)",
        mass=mass,
        inertia_diag=(ixx, iyy, izz),
        motor_constant=8.54858e-6,
        moment_constant=0.016,
        max_rot_velocity=1000.0,
        idle_rot_velocity=150.0,
        time_constant_up=0.0125,
        time_constant_down=0.025,
        rotor_drag_coeff=8.06428e-5,
        rolling_moment_coeff=1.0e-6,
        linear_drag_coeff=(0.05, 0.05, 0.08),
        quad_drag_coeff=(0.02, 0.02, 0.04),
        collision_radius=0.34,
        collision_half_height=0.14,
        landing_gear_height=0.08,  # Matches hb_x500_leg.stl visual bottom (-0.0788m below CoM)
        rotors=[
            RotorSpec(pos_frd=(+0.174, +0.174, -0.06), spin_dir=+1, ca_km=+0.05),
            RotorSpec(pos_frd=(-0.174, -0.174, -0.06), spin_dir=+1, ca_km=+0.05),
            RotorSpec(pos_frd=(+0.174, -0.174, -0.06), spin_dir=-1, ca_km=-0.05),
            RotorSpec(pos_frd=(-0.174, +0.174, -0.06), spin_dir=-1, ca_km=-0.05),
        ],
        gains=PX4Gains(),
        battery=BatteryConfig(
            enabled=False,
            cells=4,
            full_voltage=16.8,
            nominal_voltage=14.8,
            empty_voltage=14.0,
            capacity_mah=4300.0,
            internal_resistance_ohm=0.025,
            hover_current_a=20.0,
        ),
        mjcf_rel_path="assets/drones/x500/x500.xml",
        calibration_source="PX4-Autopilot/4001_gz_x500 + PX4-gazebo-models/x500",
    )


def make_iris_spec() -> AirframeSpec:
    """Official PX4 3DR Iris Wide-X Quadrotor (`10015_gazebo-classic_iris` + `iris.sdf.jinja`).

    Mass: base_link (1.5 kg) + imu_link (0.015 kg) + 4 * rotor (0.005 kg) = 1.535 kg
    Inertia (parallel-axis combined with 4 rotors):
      base_link: Ixx=0.029125, Iyy=0.029125, Izz=0.055225
    Asymmetric Wide-X rotor layout in PX4 FRD (from iris.sdf FLU -> FRD):
      0: Front-Right (+0.13, +0.22, -0.023), CCW (+1)
      1: Rear-Left   (-0.13, -0.20, -0.023), CCW (+1)
      2: Front-Left  (+0.13, -0.22, -0.023), CW  (-1)
      3: Rear-Right  (-0.13, +0.20, -0.023), CW  (-1)
    """
    m_base = 1.5
    m_imu = 0.015
    m_rotor = 0.005
    mass = m_base + m_imu + 4.0 * m_rotor

    rotor_pts = [
        (+0.13, +0.22, -0.023),
        (-0.13, -0.20, -0.023),
        (+0.13, -0.22, -0.023),
        (-0.13, +0.20, -0.023),
    ]
    ixx = 0.029125 + sum(m_rotor * (y * y + z * z) for _, y, z in rotor_pts)
    iyy = 0.029125 + sum(m_rotor * (x * x + z * z) for x, _, z in rotor_pts)
    izz = 0.055225 + sum(m_rotor * (x * x + y * y) for x, y, _ in rotor_pts)

    return AirframeSpec(
        name="iris",
        px4_airframe_id="10015_gazebo-classic_iris",
        description="Official PX4 3DR Iris Wide-X Quadrotor (gazebo-classic iris.sdf)",
        mass=mass,
        inertia_diag=(ixx, iyy, izz),
        motor_constant=5.84e-6,
        moment_constant=0.06,
        max_rot_velocity=1100.0,
        idle_rot_velocity=100.0,
        time_constant_up=0.0125,
        time_constant_down=0.025,
        rotor_drag_coeff=1.75e-4,
        rolling_moment_coeff=1.0e-6,
        linear_drag_coeff=(0.04, 0.04, 0.06),
        quad_drag_coeff=(0.015, 0.015, 0.03),
        collision_radius=0.31,
        collision_half_height=0.11,
        landing_gear_height=0.12,
        rotors=[
            RotorSpec(pos_frd=(+0.13, +0.22, -0.023), spin_dir=+1, ca_km=+0.05),
            RotorSpec(pos_frd=(-0.13, -0.20, -0.023), spin_dir=+1, ca_km=+0.05),
            RotorSpec(pos_frd=(+0.13, -0.22, -0.023), spin_dir=-1, ca_km=-0.05),
            RotorSpec(pos_frd=(-0.13, +0.20, -0.023), spin_dir=-1, ca_km=-0.05),
        ],
        gains=PX4Gains(),
        battery=BatteryConfig(
            enabled=False,
            cells=3,
            full_voltage=12.6,
            nominal_voltage=11.1,
            empty_voltage=10.5,
            capacity_mah=3500.0,
            internal_resistance_ohm=0.020,
            hover_current_a=15.0,
        ),
        mjcf_rel_path="assets/drones/iris/iris.xml",
        calibration_source="PX4-Autopilot/10015_gazebo-classic_iris + PX4-SITL_gazebo-classic/iris",
    )


BUILTIN_AIRFRAMES: Dict[str, callable] = {
    "x500": make_x500_spec,
    "iris": make_iris_spec,
}


def get_airframe_spec(name: str) -> AirframeSpec:
    """Return a fresh copy of a built-in official PX4 AirframeSpec."""
    key = name.lower().strip()
    if key not in BUILTIN_AIRFRAMES:
        raise ValueError(f"Unknown airframe '{name}'. Built-in options: {list(BUILTIN_AIRFRAMES.keys())}")
    return BUILTIN_AIRFRAMES[key]()
