"""Thrust and body-rate mapping between CTBR commands and PX4 normalized thrust.

Supports three standard PX4 thrust curve parameterizations:
  1. "quadratic" (default, exact for PX4 Gazebo MulticopterMotorModel):
       omega(u) = omega_min + u * (omega_max - omega_min)
       F(u)     = 4 * k_f * omega(u)^2
       => u(c)  = (u_hover + alpha) * sqrt(c / g) - alpha,  alpha = omega_min / (omega_max - omega_min)
  2. "blended" (PX4 THR_MDL_FAC model):
       rel_F(u) = fac * u^2 + (1 - fac) * u
  3. "linear":
       u(c)     = u_hover * (c / g)

Also supports bidirectional conversion (c <-> u) and battery voltage sag compensation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np

from .frames import GRAVITY


@dataclass
class ThrustMapperConfig:
    """Calibrated thrust curve and rate safety clamps (shared across Sim and Real)."""

    hover_throttle: float = 0.7287
    curve_mode: str = "quadratic"  # "quadratic" | "blended" | "linear"
    idle_ratio: float = 0.17647058823529413  # omega_min / (omega_max - omega_min), x500: 150/850
    thr_mdl_fac: float = 0.0
    min_throttle: float = 0.0
    max_throttle: float = 1.0
    max_roll_rate_deg: float = 220.0
    max_pitch_rate_deg: float = 220.0
    max_yaw_rate_deg: float = 200.0
    # Battery voltage sag compensation (disabled when nominal_voltage <= 0)
    nominal_voltage: float = 0.0
    gravity: float = GRAVITY

    @classmethod
    def from_motor_params(
        cls,
        mass: float,
        motor_constant: float,
        idle_rot_velocity: float,
        max_rot_velocity: float,
        num_rotors: int = 4,
        max_roll_rate_deg: float = 220.0,
        max_pitch_rate_deg: float = 220.0,
        max_yaw_rate_deg: float = 200.0,
        nominal_voltage: float = 0.0,
        gravity: float = GRAVITY,
    ) -> "ThrustMapperConfig":
        """Analytically derive exact quadratic ThrustMapperConfig from physical motor constants."""
        hover_thrust_per_rotor = (mass * gravity) / float(num_rotors)
        omega_hover = math.sqrt(max(hover_thrust_per_rotor / motor_constant, 0.0))
        span = max(max_rot_velocity - idle_rot_velocity, 1e-6)
        u_hover = (omega_hover - idle_rot_velocity) / span
        idle_ratio = idle_rot_velocity / span
        return cls(
            hover_throttle=float(np.clip(u_hover, 0.05, 0.95)),
            curve_mode="quadratic",
            idle_ratio=float(idle_ratio),
            thr_mdl_fac=0.0,
            min_throttle=0.0,
            max_throttle=1.0,
            max_roll_rate_deg=max_roll_rate_deg,
            max_pitch_rate_deg=max_pitch_rate_deg,
            max_yaw_rate_deg=max_yaw_rate_deg,
            nominal_voltage=nominal_voltage,
            gravity=gravity,
        )


class ThrustMapper:
    """Bidirectional mapper between specific thrust c (m/s^2) and PX4 throttle u in [0, 1]."""

    def __init__(self, cfg: ThrustMapperConfig):
        self.cfg = cfg
        self._wx_max = math.radians(cfg.max_roll_rate_deg)
        self._wy_max = math.radians(cfg.max_pitch_rate_deg)
        self._wz_max = math.radians(cfg.max_yaw_rate_deg)

    def specific_thrust_to_throttle(self, c_mps2: float, voltage: float = 0.0) -> float:
        """Convert specific thrust c = F/m (m/s^2) to positive throttle u in [min, max]."""
        ratio = max(float(c_mps2) / self.cfg.gravity, 0.0)
        h = float(self.cfg.hover_throttle)

        if self.cfg.curve_mode == "linear":
            thr = h * ratio
        elif self.cfg.curve_mode == "blended":
            fac = float(np.clip(self.cfg.thr_mdl_fac, 0.0, 1.0))
            hover_force = fac * (h * h) + (1.0 - fac) * h
            target_force = hover_force * ratio
            if fac < 1e-6:
                thr = target_force
            else:
                disc = (1.0 - fac) ** 2 + 4.0 * fac * target_force
                thr = (-(1.0 - fac) + math.sqrt(max(disc, 0.0))) / (2.0 * fac)
        else:
            alpha = max(float(self.cfg.idle_ratio), 0.0)
            thr = (h + alpha) * math.sqrt(ratio) - alpha

        # Battery voltage sag compensation (F ~ V^2 * omega^2 -> scale throttle by V_nom / V)
        if self.cfg.nominal_voltage > 1.0 and voltage > 1.0:
            v_scale = float(np.clip(self.cfg.nominal_voltage / voltage, 0.85, 1.25))
            if self.cfg.curve_mode == "quadratic":
                alpha = max(float(self.cfg.idle_ratio), 0.0)
                thr = (thr + alpha) * v_scale - alpha
            else:
                thr *= v_scale

        return float(np.clip(thr, self.cfg.min_throttle, self.cfg.max_throttle))

    def throttle_to_specific_thrust(self, throttle: float, voltage: float = 0.0) -> float:
        """Inverse mapping: convert positive throttle u in [0, 1] back to specific thrust c (m/s^2)."""
        u = float(np.clip(throttle, 0.0, 1.0))
        h = float(self.cfg.hover_throttle)

        v_factor = 1.0
        if self.cfg.nominal_voltage > 1.0 and voltage > 1.0:
            v_factor = float(np.clip(voltage / self.cfg.nominal_voltage, 0.80, 1.18))

        if self.cfg.curve_mode == "linear":
            ratio = (u * v_factor) / max(h, 1e-6)
        elif self.cfg.curve_mode == "blended":
            fac = float(np.clip(self.cfg.thr_mdl_fac, 0.0, 1.0))
            u_eff = u * v_factor
            hover_force = fac * (h * h) + (1.0 - fac) * h
            cur_force = fac * (u_eff * u_eff) + (1.0 - fac) * u_eff
            ratio = cur_force / max(hover_force, 1e-6)
        else:
            alpha = max(float(self.cfg.idle_ratio), 0.0)
            ratio = (((u + alpha) * v_factor) / max(h + alpha, 1e-6)) ** 2

        return float(max(ratio, 0.0) * self.cfg.gravity)

    def map_ctbr_to_px4(
        self, c_mps2: float, wx: float, wy: float, wz: float, voltage: float = 0.0
    ) -> Tuple[float, float, float, float]:
        """Return (thrust_body_z_frd, roll_rate, pitch_rate, yaw_rate) for PX4.

        Note: FRD +Z points down, so upward collective thrust is negative in [-1, 0].
        """
        thr = self.specific_thrust_to_throttle(c_mps2, voltage=voltage)
        thrust_body_z = -thr
        r_cmd = float(np.clip(wx, -self._wx_max, self._wx_max))
        p_cmd = float(np.clip(wy, -self._wy_max, self._wy_max))
        y_cmd = float(np.clip(wz, -self._wz_max, self._wz_max))
        return thrust_body_z, r_cmd, p_cmd, y_cmd
