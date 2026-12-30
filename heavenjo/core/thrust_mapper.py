"""Unified 3-layer thrust & CTBR conversion model aligned 1:1 with official PX4-Autopilot.

Three strictly distinct physical quantities are maintained across the entire stack:
  1. **Physical specific thrust** `c` [m/s^2] (`ControlMode.CTBR`: `[c, wx, wy, wz]`):
       Hover equilibrium is always `c = g = 9.80665 m/s^2`.
       Required rotor angular speed: `omega_req = sqrt(m * c / (N * k_f))`.
  2. **Motor command (throttle)** `u` in `[0, 1]` (`ControlMode.MOTOR` / `HIL_ACTUATOR_CONTROLS`):
       Input to `Quad6DoF` motor dynamics:
         `omega_cmd(u, V) = (omega_idle + u * (omega_max - omega_idle)) * s_V`
       Exact inverse:
         `u(c, V) = clip((omega_req(c) / s_V - omega_idle) / (omega_max - omega_idle), 0, 1)`
  3. **PX4 normalized collective thrust** `T_norm` in `[0, 1]` (`ControlMode.CTBR_NORM`,
     `ControlMode.ATTITUDE`, `SET_ATTITUDE_TARGET.thrust`, `MPC_THR_HOVER`):
       Matches `PX4-Autopilot/src/lib/mixer_module/functions/FunctionMotors.hpp` (`THR_MDL_FAC = k`):
         Forward:  `T_norm(u; k) = k * u^2 + (1 - k) * u`
         Inverse:  `u(T_norm; k) = T_norm` if `k == 0`, else
                   `(-(1 - k) + sqrt((1 - k)^2 + 4 * k * T_norm)) / (2 * k)`

At `k = THR_MDL_FAC = 1.0` (standard across HeavenJo SoftPX4 & WSL2 PX4 SITL):
  - X500: `omega_hover = 769.4324 rad/s`, `u_hover = 0.728744`, `T_hover = 0.531068`
  - Iris: `omega_hover = 802.7460 rad/s`, `u_hover = 0.702746`, `T_hover = 0.493852`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .frames import GRAVITY

# Default PX4 THR_MDL_FAC shared across SoftPX4 and WSL2 PX4 SITL.
DEFAULT_THR_MDL_FAC: float = 1.0


def motor_cmd_to_px4_thrust(u: float, thr_mdl_fac: float = DEFAULT_THR_MDL_FAC) -> float:
    """Exact PX4 `FunctionMotors` forward curve: motor command `u` in [0, 1] -> `T_norm` in [0, 1]."""
    u_c = float(np.clip(u, 0.0, 1.0))
    k = float(np.clip(thr_mdl_fac, 0.0, 1.0))
    return float(np.clip(k * u_c * u_c + (1.0 - k) * u_c, 0.0, 1.0))


def px4_thrust_to_motor_cmd(thrust_norm: float, thr_mdl_fac: float = DEFAULT_THR_MDL_FAC) -> float:
    """Exact PX4 `FunctionMotors::updateValues` inverse: `T_norm` in [0, 1] -> motor command `u` in [0, 1]."""
    t = float(np.clip(thrust_norm, 0.0, 1.0))
    k = float(np.clip(thr_mdl_fac, 0.0, 1.0))
    if k <= 1e-6:
        return t
    b = 1.0 - k
    tmp1 = b / (2.0 * k)
    tmp2 = (b * b) / (4.0 * k * k)
    return float(np.clip(-tmp1 + math.sqrt(max(tmp2 + t / k, 0.0)), 0.0, 1.0))


@dataclass(frozen=True)
class HoverCalibration:
    """Analytical hover calibration result for any quadrotor / custom airframe."""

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


@dataclass
class ThrustMapperConfig:
    """Calibrated thrust curve and rate safety clamps (shared across Sim, SITL, and Real PX4)."""

    mass: float = 2.0643076923076923
    num_rotors: int = 4
    motor_constant: float = 8.54858e-6
    idle_rot_velocity: float = 150.0
    max_rot_velocity: float = 1000.0
    gravity: float = GRAVITY
    hover_throttle: float = 0.728744  # u_hover in [0, 1] at nominal voltage
    hover_thrust_norm: float = 0.531068  # T_hover = k * u_hover^2 + (1 - k) * u_hover
    curve_mode: str = "quadratic"  # "quadratic" | "blended" | "linear"
    idle_ratio: float = 0.17647058823529413  # omega_idle / (omega_max - omega_idle)
    thr_mdl_fac: float = DEFAULT_THR_MDL_FAC
    min_throttle: float = 0.0
    max_throttle: float = 1.0
    max_roll_rate_deg: float = 220.0
    max_pitch_rate_deg: float = 220.0
    max_yaw_rate_deg: float = 200.0
    # Battery voltage sag compensation (disabled when nominal_voltage <= 0)
    nominal_voltage: float = 0.0

    @classmethod
    def from_motor_params(
        cls,
        mass: float,
        motor_constant: float,
        idle_rot_velocity: float,
        max_rot_velocity: float,
        num_rotors: int = 4,
        thr_mdl_fac: float = DEFAULT_THR_MDL_FAC,
        max_roll_rate_deg: float = 220.0,
        max_pitch_rate_deg: float = 220.0,
        max_yaw_rate_deg: float = 200.0,
        nominal_voltage: float = 0.0,
        gravity: float = GRAVITY,
    ) -> "ThrustMapperConfig":
        """Analytically derive exact 3-layer ThrustMapperConfig from physical motor constants."""
        n = max(int(num_rotors), 1)
        hover_thrust_per_rotor = (mass * gravity) / float(n)
        omega_hover = math.sqrt(max(hover_thrust_per_rotor / max(motor_constant, 1e-12), 0.0))
        span = max(max_rot_velocity - idle_rot_velocity, 1e-6)
        u_hover = float(np.clip((omega_hover - idle_rot_velocity) / span, 0.0, 1.0))
        idle_ratio = idle_rot_velocity / span
        k = float(np.clip(thr_mdl_fac, 0.0, 1.0))
        t_hover = motor_cmd_to_px4_thrust(u_hover, k)
        return cls(
            mass=float(mass),
            num_rotors=n,
            motor_constant=float(motor_constant),
            idle_rot_velocity=float(idle_rot_velocity),
            max_rot_velocity=float(max_rot_velocity),
            gravity=float(gravity),
            hover_throttle=u_hover,
            hover_thrust_norm=t_hover,
            curve_mode="quadratic",
            idle_ratio=float(idle_ratio),
            thr_mdl_fac=k,
            min_throttle=0.0,
            max_throttle=1.0,
            max_roll_rate_deg=max_roll_rate_deg,
            max_pitch_rate_deg=max_pitch_rate_deg,
            max_yaw_rate_deg=max_yaw_rate_deg,
            nominal_voltage=nominal_voltage,
        )


class ThrustMapper:
    """Unified bidirectional mapper across physical thrust `c`, motor command `u`, and PX4 `T_norm`."""

    def __init__(self, cfg: ThrustMapperConfig):
        self.cfg = cfg
        self._wx_max = math.radians(cfg.max_roll_rate_deg)
        self._wy_max = math.radians(cfg.max_pitch_rate_deg)
        self._wz_max = math.radians(cfg.max_yaw_rate_deg)

    def voltage_scale(self, voltage: float = 0.0) -> float:
        """Voltage scale matching `Quad6DoF` (`1.0` when battery compensation is disabled)."""
        if self.cfg.nominal_voltage > 1.0 and voltage > 1.0:
            return float(np.clip(voltage / self.cfg.nominal_voltage, 0.75, 1.15))
        return 1.0

    def hover_calibration(self, voltage: float = 0.0) -> HoverCalibration:
        """Compute full analytical hover calibration at the given battery voltage (or nominal if <= 0)."""
        s_v = self.voltage_scale(voltage)
        omega_hover = math.sqrt(
            max((self.cfg.mass * self.cfg.gravity) / (self.cfg.num_rotors * max(self.cfg.motor_constant, 1e-12)), 0.0)
        )
        u_hover = self.specific_thrust_to_motor_cmd(self.cfg.gravity, voltage=voltage)
        t_hover = self.motor_cmd_to_px4_thrust(u_hover)
        max_omega = self.cfg.max_rot_velocity * s_v
        max_c = self.cfg.num_rotors * self.cfg.motor_constant * (max_omega ** 2) / max(self.cfg.mass, 1e-9)
        return HoverCalibration(
            mass=self.cfg.mass,
            gravity=self.cfg.gravity,
            num_rotors=self.cfg.num_rotors,
            motor_constant=self.cfg.motor_constant,
            idle_rot_velocity=self.cfg.idle_rot_velocity,
            max_rot_velocity=self.cfg.max_rot_velocity,
            thr_mdl_fac=self.cfg.thr_mdl_fac,
            voltage=float(voltage if voltage > 1.0 else self.cfg.nominal_voltage),
            voltage_scale=s_v,
            hover_rot_velocity=omega_hover,
            hover_motor_cmd=u_hover,
            hover_thrust_norm=t_hover,
            max_specific_thrust=max_c,
        )

    # ------------------------------------------------------------------
    # Layer 1: Physical specific thrust c [m/s^2] <-> motor command u [0, 1]
    # ------------------------------------------------------------------
    def specific_thrust_to_motor_cmd(self, c_mps2: float, voltage: float = 0.0) -> float:
        """Convert physical specific thrust `c = F/m` (m/s^2) -> motor command `u` in [0, 1]."""
        ratio = max(float(c_mps2) / self.cfg.gravity, 0.0)
        h = float(self.cfg.hover_throttle)
        s_v = self.voltage_scale(voltage)

        if self.cfg.curve_mode == "linear":
            u = (h * ratio) / s_v
        elif self.cfg.curve_mode == "blended":
            fac = float(np.clip(self.cfg.thr_mdl_fac, 0.0, 1.0))
            hover_force = fac * (h * h) + (1.0 - fac) * h
            target_force = hover_force * ratio
            if fac < 1e-6:
                u_nom = target_force
            else:
                disc = (1.0 - fac) ** 2 + 4.0 * fac * target_force
                u_nom = (-(1.0 - fac) + math.sqrt(max(disc, 0.0))) / (2.0 * fac)
            u = u_nom / s_v
        else:
            alpha = max(float(self.cfg.idle_ratio), 0.0)
            u = ((h + alpha) * math.sqrt(ratio)) / s_v - alpha

        return float(np.clip(u, self.cfg.min_throttle, self.cfg.max_throttle))

    def motor_cmd_to_specific_thrust(self, motor_cmd: float, voltage: float = 0.0) -> float:
        """Convert motor command `u` in [0, 1] -> physical specific thrust `c` (m/s^2)."""
        u = float(np.clip(motor_cmd, 0.0, 1.0))
        h = float(self.cfg.hover_throttle)
        s_v = self.voltage_scale(voltage)

        if self.cfg.curve_mode == "linear":
            ratio = (u * s_v) / max(h, 1e-6)
        elif self.cfg.curve_mode == "blended":
            fac = float(np.clip(self.cfg.thr_mdl_fac, 0.0, 1.0))
            u_eff = u * s_v
            hover_force = fac * (h * h) + (1.0 - fac) * h
            cur_force = fac * (u_eff * u_eff) + (1.0 - fac) * u_eff
            ratio = cur_force / max(hover_force, 1e-6)
        else:
            alpha = max(float(self.cfg.idle_ratio), 0.0)
            ratio = (((u + alpha) * s_v) / max(h + alpha, 1e-6)) ** 2

        return float(max(ratio, 0.0) * self.cfg.gravity)

    # ------------------------------------------------------------------
    # Layer 2: Motor command u [0, 1] <-> PX4 normalized thrust T_norm [0, 1]
    # ------------------------------------------------------------------
    def motor_cmd_to_px4_thrust(self, motor_cmd: float) -> float:
        """Convert motor command `u` in [0, 1] -> PX4 normalized thrust `T_norm` in [0, 1]."""
        return motor_cmd_to_px4_thrust(motor_cmd, self.cfg.thr_mdl_fac)

    def px4_thrust_to_motor_cmd(self, thrust_norm: float) -> float:
        """Convert PX4 normalized thrust `T_norm` in [0, 1] -> motor command `u` in [0, 1]."""
        return px4_thrust_to_motor_cmd(thrust_norm, self.cfg.thr_mdl_fac)

    # ------------------------------------------------------------------
    # Composite: Physical specific thrust c [m/s^2] <-> PX4 T_norm [0, 1]
    # ------------------------------------------------------------------
    def specific_thrust_to_px4_thrust(self, c_mps2: float, voltage: float = 0.0) -> float:
        """Convert physical specific thrust `c` (m/s^2) -> PX4 MAVLink normalized thrust `T_norm` in [0, 1]."""
        u = self.specific_thrust_to_motor_cmd(c_mps2, voltage=voltage)
        return self.motor_cmd_to_px4_thrust(u)

    def px4_thrust_to_specific_thrust(self, thrust_norm: float, voltage: float = 0.0) -> float:
        """Convert PX4 MAVLink normalized thrust `T_norm` in [0, 1] -> physical specific thrust `c` (m/s^2)."""
        u = self.px4_thrust_to_motor_cmd(thrust_norm)
        return self.motor_cmd_to_specific_thrust(u, voltage=voltage)

    # Backward-compatible aliases explicitly mapped to Layer 1 (motor command u)
    def specific_thrust_to_throttle(self, c_mps2: float, voltage: float = 0.0) -> float:
        """Alias for `specific_thrust_to_motor_cmd` (returns motor command `u` in [0, 1])."""
        return self.specific_thrust_to_motor_cmd(c_mps2, voltage=voltage)

    def throttle_to_specific_thrust(self, throttle: float, voltage: float = 0.0) -> float:
        """Alias for `motor_cmd_to_specific_thrust` (takes motor command `u` in [0, 1])."""
        return self.motor_cmd_to_specific_thrust(throttle, voltage=voltage)

    def map_ctbr_to_px4(
        self, c_mps2: float, wx: float, wy: float, wz: float, voltage: float = 0.0
    ) -> Tuple[float, float, float, float]:
        """Return `(-T_norm, roll_rate, pitch_rate, yaw_rate)` in PX4 FRD normalized thrust space.

        Note: FRD +Z points down, so upward collective thrust is `-T_norm` in `[-1, 0]`.
        Negate the first element (`+T_norm`) for MAVLink `SET_ATTITUDE_TARGET.thrust`.
        """
        t_norm = self.specific_thrust_to_px4_thrust(c_mps2, voltage=voltage)
        thrust_body_z = -t_norm
        r_cmd = float(np.clip(wx, -self._wx_max, self._wx_max))
        p_cmd = float(np.clip(wy, -self._wy_max, self._wy_max))
        y_cmd = float(np.clip(wz, -self._wz_max, self._wz_max))
        return thrust_body_z, r_cmd, p_cmd, y_cmd
