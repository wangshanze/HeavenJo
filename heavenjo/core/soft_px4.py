"""1:1 PX4-style cascaded multicopter flight controller & control allocator.

Faithfully mirrors the official PX4-Autopilot multicopter control pipeline:
    POSITION (mc_pos_control P)
      -> VELOCITY (mc_pos_control PID + tilt-limited bodyzToAttitude)
        -> ATTITUDE (mc_att_control canonical reduced-attitude + yaw split quaternion P)
          -> RATE (mc_rate_control PID + filtered D-on-measurement + anti-windup)
            -> CONTROL ALLOCATION (PX4 normalized effectiveness pseudo-inverse + desaturation)
              -> MOTOR commands u in [0, 1]^4

Supported Control Modes:
  - ControlMode.POSITION:  [pn, pe, pd, yaw] (NED meters, rad)
  - ControlMode.VELOCITY:  [vn, ve, vd, yaw_rate] (NED m/s, FRD rad/s)
  - ControlMode.ATTITUDE:  [thrust_norm (or c_mps2), qw, qx, qy, qz] OR [thrust_norm, roll, pitch, yaw]
  - ControlMode.CTBR:      [c_mps2, wx, wy, wz] (specific thrust m/s^2 + FRD body rates rad/s)
  - ControlMode.CTBR_NORM: [thrust_norm, wx, wy, wz] (PX4 normalized thrust in [0, 1] + FRD rad/s)
  - ControlMode.MOTOR:     [u0, u1, u2, u3] (direct normalized motor commands in [0, 1])
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np

from .airframes import AirframeSpec
from .frames import (
    GRAVITY,
    euler_to_quat,
    normalize_quat,
    quat_conjugate,
    quat_multiply,
    quat_to_rotmat,
    rotmat_to_quat,
    wrap_pi,
)
from .quad_6dof import QuadState
from .thrust_mapper import ThrustMapper


class ControlMode(str, enum.Enum):
    """Unified control interface shared by Headless Gym, Soft PX4, SITL, and Real PX4."""

    POSITION = "position"       # [pn, pe, pd, yaw]
    VELOCITY = "velocity"       # [vn, ve, vd, yaw_rate]
    ATTITUDE = "attitude"       # [thrust_norm, roll, pitch, yaw] (4D) or [thrust_norm, qw, qx, qy, qz] (5D)
    CTBR = "ctbr"               # [c_mps2, wx, wy, wz] (physical specific thrust + FRD rates)
    CTBR_NORM = "ctbr_norm"     # [thrust_norm, wx, wy, wz] (PX4 normalized thrust [0..1] + FRD rates)
    MOTOR = "motor"             # [u0, u1, u2, u3] (normalized motor speeds [0..1])


@dataclass
class ControlDebug:
    """Intermediate setpoints exposed for telemetry plots & SITL calibration."""

    vel_sp_ned: np.ndarray
    acc_sp_ned: np.ndarray
    quat_sp: np.ndarray
    rate_sp_frd: np.ndarray
    torque_norm_frd: np.ndarray
    thrust_norm: float
    motor_cmd: np.ndarray


class PX4ControlAllocator:
    """PX4 Control Allocation pseudo-inverse mixer supporting symmetric & asymmetric quadrotors.

    Constructs the effectiveness matrix B matching PX4 `ActuatorEffectivenessRotors`
    and `ControlAllocationPseudoInverse::normalizeControlAllocationMatrix`:
      - Row 0 (roll):   -py_i
      - Row 1 (pitch):  +px_i
      - Row 2 (yaw):    +ca_km_i (sign matches spin_dir)
      - Row 3 (thrust): +1.0
    Normalized so unit torque command (+-1.0) maps to +-0.5 actuator swing (full differential
    authority across [0, 1]) and unit thrust command (1.0) maps to +1.0 on all rotors.
    """

    def __init__(self, spec: AirframeSpec):
        self.n_rotors = spec.num_rotors
        B = np.zeros((4, self.n_rotors), dtype=np.float64)
        for i, r in enumerate(spec.rotors):
            px, py, _ = r.pos_frd
            B[0, i] = -py           # Roll effectiveness (FRD)
            B[1, i] = +px           # Pitch effectiveness (FRD)
            B[2, i] = r.ca_km       # Yaw effectiveness (FRD)
            B[3, i] = 1.0           # Collective thrust effectiveness

        # Moore-Penrose pseudo-inverse maps [tau_x, tau_y, tau_z, thrust] -> raw motor delta
        B_pinv = np.linalg.pinv(B)  # (N, 4)

        # Normalize columns matching PX4 normalizeControlAllocationMatrix:
        # - Thrust column scaled so thrust_norm=1 gives mean actuator = 1.0
        # - Roll, pitch, yaw columns scaled so max|delta_u| = 0.5 at command = 1.0
        M = B_pinv.copy()
        for col in range(3):
            max_abs = float(np.max(np.abs(M[:, col])))
            if max_abs > 1e-9:
                M[:, col] *= 0.5 / max_abs

        mean_thr = float(np.mean(M[:, 3]))
        if abs(mean_thr) > 1e-9:
            M[:, 3] /= mean_thr

        self.mix_matrix = M  # (N, 4): u = M @ [tau_x, tau_y, tau_z, thrust_norm]

    def allocate(self, torque_norm: np.ndarray, thrust_norm: float) -> np.ndarray:
        """Mix normalized [tau_x, tau_y, tau_z] in [-1, 1] and thrust_norm in [0, 1] to u in [0, 1]^N.

        Implements PX4-style priority desaturation:
          1. Apply roll + pitch + thrust first; shift collective thrust if needed to preserve roll/pitch.
          2. Add yaw within remaining headroom so yaw never destabilizes roll/pitch.
        """
        t_rp = self.mix_matrix[:, 0] * torque_norm[0] + self.mix_matrix[:, 1] * torque_norm[1]
        t_yaw = self.mix_matrix[:, 2] * torque_norm[2]
        u_thr = self.mix_matrix[:, 3] * float(np.clip(thrust_norm, 0.0, 1.0))

        u_base = u_thr + t_rp

        # Desaturate collective thrust to preserve roll/pitch differential authority
        u_max = float(np.max(u_base))
        u_min = float(np.min(u_base))
        if u_max > 1.0:
            u_base -= (u_max - 1.0)
        elif u_min < 0.0:
            u_base -= u_min
        u_base = np.clip(u_base, 0.0, 1.0)

        # Scale yaw component if it would saturate any motor
        u_full = u_base + t_yaw
        if float(np.max(u_full)) > 1.0 or float(np.min(u_full)) < 0.0:
            # Find largest yaw scale alpha in [0, 1] keeping u_base + alpha * t_yaw in [0, 1]
            alpha = 1.0
            for i in range(self.n_rotors):
                if t_yaw[i] > 1e-9:
                    alpha = min(alpha, (1.0 - u_base[i]) / t_yaw[i])
                elif t_yaw[i] < -1e-9:
                    alpha = min(alpha, -u_base[i] / t_yaw[i])
            alpha = float(np.clip(alpha, 0.0, 1.0))
            u_full = u_base + alpha * t_yaw

        return np.clip(u_full, 0.0, 1.0)


class SoftPX4Controller:
    """1:1 PX4 cascaded multicopter flight controller."""

    def __init__(self, spec: AirframeSpec):
        self.spec = spec
        self.gains = spec.gains
        self.allocator = PX4ControlAllocator(spec)
        self.thrust_mapper = ThrustMapper(spec.make_thrust_mapper_config())

        # Internal controller states
        self._vel_int = np.zeros(3, dtype=np.float64)
        self._vel_prev: Optional[np.ndarray] = None
        self._vel_d_filt = np.zeros(3, dtype=np.float64)

        self._rate_int = np.zeros(3, dtype=np.float64)
        self._rate_prev: Optional[np.ndarray] = None
        self._rate_d_filt = np.zeros(3, dtype=np.float64)

        self._yaw_sp: float = 0.0
        self.last_debug: Optional[ControlDebug] = None

    def reset(self, yaw_init: float = 0.0) -> None:
        """Reset all integrators and derivative filter states."""
        self._vel_int[:] = 0.0
        self._vel_prev = None
        self._vel_d_filt[:] = 0.0
        self._rate_int[:] = 0.0
        self._rate_prev = None
        self._rate_d_filt[:] = 0.0
        self._yaw_sp = float(yaw_init)
        self.last_debug = None

    # -------------------------------------------------------------------------
    # Loop 1: Position -> Velocity Setpoint (PX4 mc_pos_control)
    # -------------------------------------------------------------------------
    def position_control(
        self,
        pos_ned: np.ndarray,
        pos_sp_ned: np.ndarray,
        vel_ff_ned: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        g = self.gains
        err = pos_sp_ned - pos_ned
        v_sp = np.array(
            [g.mpc_xy_p * err[0], g.mpc_xy_p * err[1], g.mpc_z_p * err[2]],
            dtype=np.float64,
        )
        if vel_ff_ned is not None:
            v_sp += vel_ff_ned

        # Saturate horizontal and vertical velocity setpoints
        v_xy_norm = float(math.hypot(v_sp[0], v_sp[1]))
        if v_xy_norm > g.mpc_xy_vel_max:
            scale = g.mpc_xy_vel_max / v_xy_norm
            v_sp[0] *= scale
            v_sp[1] *= scale
        # NED: negative Z velocity is climbing UP, positive Z velocity is descending DOWN
        v_sp[2] = float(np.clip(v_sp[2], -g.mpc_z_vel_max_up, g.mpc_z_vel_max_dn))
        return v_sp

    # -------------------------------------------------------------------------
    # Loop 2: Velocity -> Attitude Quaternion + Normalized Thrust (PX4 mc_pos_control)
    # -------------------------------------------------------------------------
    def velocity_control(
        self,
        vel_ned: np.ndarray,
        vel_sp_ned: np.ndarray,
        yaw_sp: float,
        dt: float,
        acc_ff_ned: Optional[np.ndarray] = None,
        voltage: float = 0.0,
    ) -> Tuple[np.ndarray, float, np.ndarray]:
        g = self.gains
        vel_err = vel_sp_ned - vel_ned

        # Filtered velocity derivative on measurement (avoids derivative kick)
        if self._vel_prev is None or dt <= 1e-6:
            vel_dot = np.zeros(3, dtype=np.float64)
        else:
            raw_d = (vel_ned - self._vel_prev) / dt
            alpha_d = dt / (dt + 1.0 / (2.0 * math.pi * 15.0))
            self._vel_d_filt += alpha_d * (raw_d - self._vel_d_filt)
            vel_dot = self._vel_d_filt
        self._vel_prev = vel_ned.copy()

        kp = np.array([g.mpc_xy_vel_p_acc, g.mpc_xy_vel_p_acc, g.mpc_z_vel_p_acc], dtype=np.float64)
        ki = np.array([g.mpc_xy_vel_i_acc, g.mpc_xy_vel_i_acc, g.mpc_z_vel_i_acc], dtype=np.float64)
        kd = np.array([g.mpc_xy_vel_d_acc, g.mpc_xy_vel_d_acc, g.mpc_z_vel_d_acc], dtype=np.float64)

        # Desired acceleration in NED
        acc_sp = kp * vel_err + self._vel_int - kd * vel_dot
        if acc_ff_ned is not None:
            acc_sp += acc_ff_ned

        # Specific thrust vector in NED: f_sp = a_sp - [0, 0, g]
        # Hover: a_sp = 0 => f_sp = [0, 0, -g] (upward)
        f_sp = acc_sp - np.array([0.0, 0.0, GRAVITY], dtype=np.float64)

        # Enforce minimum upward thrust (f_sp[2] must stay strictly negative)
        c_min_z = self.thrust_mapper.px4_thrust_to_specific_thrust(g.mpc_thr_min, voltage=voltage)
        c_max = self.spec.max_specific_thrust * 0.98
        f_z = float(np.clip(f_sp[2], -c_max, -max(c_min_z, 0.5)))

        # Tilt angle limit: ||f_xy|| <= |f_z| * tan(tilt_max)
        tilt_max_rad = math.radians(g.mpc_tiltmax_air_deg)
        f_xy_max = min(
            abs(f_z) * math.tan(tilt_max_rad),
            math.sqrt(max(c_max * c_max - f_z * f_z, 0.0)),
        )
        f_xy_norm = float(math.hypot(f_sp[0], f_sp[1]))
        saturated_xy = False
        if f_xy_norm > f_xy_max and f_xy_norm > 1e-6:
            scale = f_xy_max / f_xy_norm
            f_sp[0] *= scale
            f_sp[1] *= scale
            saturated_xy = True
        f_sp[2] = f_z

        # Anti-windup integrator update
        saturated_z = (acc_sp[2] - GRAVITY != f_z)
        if not saturated_xy:
            self._vel_int[0:2] = np.clip(self._vel_int[0:2] + ki[0:2] * vel_err[0:2] * dt, -4.0, 4.0)
        if not saturated_z:
            self._vel_int[2] = float(np.clip(self._vel_int[2] + ki[2] * vel_err[2] * dt, -4.0, 4.0))

        # Specific thrust magnitude & body-Z desired direction
        # In FRD, thrust acts along -body_z, so body_z_des = -f_sp / ||f_sp||
        c_des = float(np.linalg.norm(f_sp))
        body_z = -f_sp / max(c_des, 1e-6)
        quat_sp = self._bodyz_to_attitude(body_z, yaw_sp)

        thrust_norm = self.thrust_mapper.specific_thrust_to_px4_thrust(c_des, voltage=voltage)
        thrust_norm = float(np.clip(thrust_norm, g.mpc_thr_min, g.mpc_thr_max))
        return quat_sp, thrust_norm, acc_sp

    @staticmethod
    def _bodyz_to_attitude(body_z: np.ndarray, yaw_sp: float) -> np.ndarray:
        """Exact PX4 ControlMath::bodyzToAttitude: construct FRD->NED quaternion from body_z and yaw."""
        bz = body_z / max(float(np.linalg.norm(body_z)), 1e-9)
        # Desired Y-axis projection in horizontal plane perpendicular to yaw heading
        y_c = np.array([-math.sin(yaw_sp), math.cos(yaw_sp), 0.0], dtype=np.float64)
        bx = np.cross(y_c, bz)
        bx_norm = float(np.linalg.norm(bx))
        if bx_norm < 1e-6:
            # Degenerate 90-deg roll case fallback
            bx = np.array([math.cos(yaw_sp), math.sin(yaw_sp), 0.0], dtype=np.float64)
            bx = bx - np.dot(bx, bz) * bz
            bx_norm = max(float(np.linalg.norm(bx)), 1e-9)
        bx /= bx_norm
        by = np.cross(bz, bx)
        R = np.column_stack([bx, by, bz])
        return rotmat_to_quat(R)

    # -------------------------------------------------------------------------
    # Loop 3: Attitude -> Body Rate Setpoint (PX4 mc_att_control canonical algorithm)
    # -------------------------------------------------------------------------
    def attitude_control(
        self,
        quat: np.ndarray,
        quat_sp: np.ndarray,
        yaw_rate_ff: float = 0.0,
    ) -> np.ndarray:
        """PX4 canonical tilt-prioritized quaternion attitude controller (Brescianini / PX4)."""
        g = self.gains
        q = normalize_quat(quat)
        qd = normalize_quat(quat_sp)

        # Body Z axes in NED
        R = quat_to_rotmat(q)
        Rd = quat_to_rotmat(qd)
        e_z = R[:, 2]
        e_z_d = Rd[:, 2]

        # Shortest-arc reduced quaternion aligning e_z to e_z_d (in world frame)
        dot_z = float(np.clip(np.dot(e_z, e_z_d), -1.0, 1.0))
        cross_z = np.cross(e_z, e_z_d)
        if dot_z < -0.99999:
            # 180-deg flip: pick orthogonal axis
            axis = R[:, 0]
            qd_red = np.array([0.0, axis[0], axis[1], axis[2]], dtype=np.float64)
        else:
            qd_red = normalize_quat(np.array([1.0 + dot_z, cross_z[0], cross_z[1], cross_z[2]]))

        # World-frame reduced target attitude: q_target_red = qd_red * q
        q_red = normalize_quat(quat_multiply(qd_red, q))

        # Mix full yaw target with tilt-prioritized reduced target using MC_YAW_WEIGHT
        q_mix = quat_multiply(quat_conjugate(q_red), qd)
        if q_mix[0] < 0.0:
            q_mix = -q_mix
        q_mix[0] = float(np.clip(q_mix[0], -1.0, 1.0))
        q_mix[3] = float(np.clip(q_mix[3], -1.0, 1.0))

        yaw_w = float(np.clip(g.mc_yaw_weight, 0.0, 1.0))
        half_yaw_err = math.atan2(q_mix[3], q_mix[0])
        q_yaw_scaled = np.array([math.cos(yaw_w * half_yaw_err), 0.0, 0.0, math.sin(yaw_w * half_yaw_err)])
        qd_eff = normalize_quat(quat_multiply(q_red, q_yaw_scaled))

        # Attitude error in body frame: q_e = q^-1 * qd_eff
        q_e = quat_multiply(quat_conjugate(q), qd_eff)
        if q_e[0] < 0.0:
            q_e = -q_e

        k_att = np.array([g.mc_roll_p, g.mc_pitch_p, g.mc_yaw_p], dtype=np.float64)
        rate_sp = 2.0 * k_att * q_e[1:4]

        # Feedforward yaw rate projected into body frame
        if abs(yaw_rate_ff) > 1e-9:
            rate_sp += R.T @ np.array([0.0, 0.0, yaw_rate_ff], dtype=np.float64)

        rate_lim = np.array(
            [
                math.radians(g.mc_rollrate_max_deg),
                math.radians(g.mc_pitchrate_max_deg),
                math.radians(g.mc_yawrate_max_deg),
            ],
            dtype=np.float64,
        )
        return np.clip(rate_sp, -rate_lim, rate_lim)

    # -------------------------------------------------------------------------
    # Loop 4: Body Rate -> Normalized Torques (PX4 mc_rate_control)
    # -------------------------------------------------------------------------
    def rate_control(
        self,
        omega_frd: np.ndarray,
        rate_sp_frd: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        g = self.gains
        rate_err = rate_sp_frd - omega_frd

        # Low-pass filtered derivative on gyro measurement (avoids setpoint kick)
        if self._rate_prev is None or dt <= 1e-6:
            rate_dot = np.zeros(3, dtype=np.float64)
        else:
            raw_d = (omega_frd - self._rate_prev) / dt
            rc = 1.0 / (2.0 * math.pi * max(g.dgyro_cutoff_hz, 1.0))
            alpha = dt / (dt + rc)
            self._rate_d_filt += alpha * (raw_d - self._rate_d_filt)
            rate_dot = self._rate_d_filt
        self._rate_prev = omega_frd.copy()

        gain_k = np.array([g.mc_rollrate_k, g.mc_pitchrate_k, g.mc_yawrate_k], dtype=np.float64)
        kp = gain_k * np.array([g.mc_rollrate_p, g.mc_pitchrate_p, g.mc_yawrate_p], dtype=np.float64)
        ki = gain_k * np.array([g.mc_rollrate_i, g.mc_pitchrate_i, g.mc_yawrate_i], dtype=np.float64)
        kd = gain_k * np.array([g.mc_rollrate_d, g.mc_pitchrate_d, g.mc_yawrate_d], dtype=np.float64)
        kff = np.array([g.mc_rollrate_ff, g.mc_pitchrate_ff, g.mc_yawrate_ff], dtype=np.float64)
        int_lim = np.array([g.mc_rr_int_lim, g.mc_pr_int_lim, g.mc_yr_int_lim], dtype=np.float64)

        torque = kp * rate_err + self._rate_int - kd * rate_dot + kff * rate_sp_frd

        # Anti-windup: only integrate when torque is not saturated in the same direction
        for i in range(3):
            if not ((torque[i] >= 1.0 and rate_err[i] > 0.0) or (torque[i] <= -1.0 and rate_err[i] < 0.0)):
                self._rate_int[i] = float(np.clip(self._rate_int[i] + ki[i] * rate_err[i] * dt, -int_lim[i], int_lim[i]))

        return np.clip(torque, -1.0, 1.0)

    def allocate_to_motor_commands(self, torque_norm: np.ndarray, thrust_norm: float) -> np.ndarray:
        """Allocate normalized torque & thrust `T_norm` in [0, 1], then apply PX4 `THR_MDL_FAC` inverse ONCE."""
        rotor_thrusts = self.allocator.allocate(torque_norm, thrust_norm)
        return np.array(
            [self.thrust_mapper.px4_thrust_to_motor_cmd(float(t)) for t in rotor_thrusts],
            dtype=np.float64,
        )

    # -------------------------------------------------------------------------
    # Unified Step Dispatcher
    # -------------------------------------------------------------------------
    def compute_motor_commands(
        self,
        state: QuadState,
        action: np.ndarray,
        mode: ControlMode,
        dt: float,
    ) -> np.ndarray:
        """Compute normalized motor commands u in [0, 1]^4 for the given ControlMode."""
        act = np.asarray(action, dtype=np.float64)
        vel_sp = state.vel_ned.copy()
        acc_sp = np.zeros(3, dtype=np.float64)
        quat_sp = state.quat_frd_to_ned.copy()
        rate_sp = np.zeros(3, dtype=np.float64)
        torque_norm = np.zeros(3, dtype=np.float64)
        thrust_norm = 0.0

        if mode == ControlMode.MOTOR:
            u = np.clip(act[: self.spec.num_rotors], 0.0, 1.0)
            self.last_debug = ControlDebug(vel_sp, acc_sp, quat_sp, rate_sp, torque_norm, float(np.mean(u)), u)
            return u

        if mode == ControlMode.POSITION:
            pos_sp = act[0:3]
            yaw_sp = float(act[3]) if len(act) >= 4 else self._yaw_sp
            self._yaw_sp = yaw_sp
            vel_sp = self.position_control(state.pos_ned, pos_sp)
            quat_sp, thrust_norm, acc_sp = self.velocity_control(
                state.vel_ned, vel_sp, yaw_sp, dt, voltage=state.battery_voltage
            )
            rate_sp = self.attitude_control(state.quat_frd_to_ned, quat_sp)
            torque_norm = self.rate_control(state.omega_frd, rate_sp, dt)

        elif mode == ControlMode.VELOCITY:
            vel_sp = act[0:3]
            yaw_rate_cmd = float(act[3]) if len(act) >= 4 else 0.0
            self._yaw_sp = wrap_pi(self._yaw_sp + yaw_rate_cmd * dt)
            quat_sp, thrust_norm, acc_sp = self.velocity_control(
                state.vel_ned, vel_sp, self._yaw_sp, dt, voltage=state.battery_voltage
            )
            rate_sp = self.attitude_control(state.quat_frd_to_ned, quat_sp, yaw_rate_ff=yaw_rate_cmd)
            torque_norm = self.rate_control(state.omega_frd, rate_sp, dt)

        elif mode == ControlMode.ATTITUDE:
            thrust_norm = float(np.clip(act[0], 0.0, 1.0))
            if len(act) >= 5:
                quat_sp = normalize_quat(act[1:5])
            else:
                quat_sp = euler_to_quat(float(act[1]), float(act[2]), float(act[3]))
            rate_sp = self.attitude_control(state.quat_frd_to_ned, quat_sp)
            torque_norm = self.rate_control(state.omega_frd, rate_sp, dt)

        elif mode == ControlMode.CTBR:
            # Physical CTBR [c_mps2, wx, wy, wz]
            thrust_body_z, wx, wy, wz = self.thrust_mapper.map_ctbr_to_px4(
                act[0], act[1], act[2], act[3], voltage=state.battery_voltage
            )
            thrust_norm = -thrust_body_z
            rate_sp = np.array([wx, wy, wz], dtype=np.float64)
            torque_norm = self.rate_control(state.omega_frd, rate_sp, dt)

        elif mode == ControlMode.CTBR_NORM:
            # PX4 normalized CTBR [thrust_norm in 0..1, wx, wy, wz]
            thrust_norm = float(np.clip(act[0], 0.0, 1.0))
            rate_lim = np.array(
                [
                    math.radians(self.gains.mc_rollrate_max_deg),
                    math.radians(self.gains.mc_pitchrate_max_deg),
                    math.radians(self.gains.mc_yawrate_max_deg),
                ],
                dtype=np.float64,
            )
            rate_sp = np.clip(act[1:4], -rate_lim, rate_lim)
            torque_norm = self.rate_control(state.omega_frd, rate_sp, dt)

        else:
            raise ValueError(f"Unsupported ControlMode: {mode}")

        u = self.allocate_to_motor_commands(torque_norm, thrust_norm)
        self.last_debug = ControlDebug(vel_sp, acc_sp, quat_sp, rate_sp, torque_norm, thrust_norm, u)
        return u
