"""Official PX4-aligned 6-DoF quadrotor rigid-body & motor dynamics engine.

Implements the exact physics of PX4 Gazebo `MulticopterMotorModel` in NED / FRD:
  - 6-DoF rigid-body Newton-Euler equations integrated via 4th-order Runge-Kutta (RK4)
  - Asymmetric first-order motor lag: tau_up (spool-up) and tau_down (spool-down)
  - Quadratic propeller thrust F_i = k_f * omega_i^2 and reactive yaw torque tau_z = s_i * k_m * F_i
  - Rotor H-force aerodynamic drag and rolling moment (matching Gazebo rotors plugin)
  - Linear + quadratic body aerodynamic drag
  - Optional LiPo battery discharge + internal resistance voltage sag
  - Optional IMU specific-force & odometry measurement noise (ready for PX4 HIL_SENSOR)
  - Soft ground contact constraint (enables realistic takeoff/landing from ground z_ned = 0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .airframes import AirframeSpec
from .frames import (
    GRAVITY,
    normalize_quat,
    quat_derivative,
    quat_to_euler,
    quat_to_rotmat,
)


@dataclass
class QuadState:
    """Complete 6-DoF quadrotor physical state in PX4 NED / FRD."""

    pos_ned: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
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
        )

    @property
    def euler_rpy(self) -> Tuple[float, float, float]:
        return quat_to_euler(self.quat_frd_to_ned)

    @property
    def vel_frd(self) -> np.ndarray:
        R_b2n = quat_to_rotmat(self.quat_frd_to_ned)
        return R_b2n.T @ self.vel_ned

    @property
    def x_ctbr_10d(self) -> np.ndarray:
        """10D CTBR state [pn, pe, pd, qw, qx, qy, qz, vn, ve, vd] (compatible with VLM_DiffMPC)."""
        return np.concatenate([self.pos_ned, self.quat_frd_to_ned, self.vel_ned])


class Quad6DoF:
    """High-speed, PX4-calibrated 6-DoF quadrotor dynamics simulator."""

    def __init__(self, spec: AirframeSpec, seed: Optional[int] = None):
        self.spec = spec
        self.rng = np.random.default_rng(seed)

        self.mass = float(spec.mass)
        self.inertia = np.array(spec.inertia_diag, dtype=np.float64)
        self.inertia_inv = 1.0 / self.inertia
        self.n_rotors = spec.num_rotors

        # Precompute rotor geometry arrays (N, 3) and spin signs (N,)
        self.rotor_pos = np.array([r.pos_frd for r in spec.rotors], dtype=np.float64)
        self.rotor_spin = np.array([float(r.spin_dir) for r in spec.rotors], dtype=np.float64)
        self._rx = tuple(float(r.pos_frd[0]) for r in spec.rotors)
        self._ry = tuple(float(r.pos_frd[1]) for r in spec.rotors)
        self._rz = tuple(float(r.pos_frd[2]) for r in spec.rotors)
        self._rspin = tuple(float(r.spin_dir) for r in spec.rotors)
        self.lin_drag = np.array(spec.linear_drag_coeff, dtype=np.float64)
        self.quad_drag = np.array(spec.quad_drag_coeff, dtype=np.float64)
        self._ldx, self._ldy, self._ldz = (float(x) for x in spec.linear_drag_coeff)
        self._qdx, self._qdy, self._qdz = (float(x) for x in spec.quad_drag_coeff)
        self._ix, self._iy, self._iz = (float(x) for x in spec.inertia_diag)
        self._ix_inv, self._iy_inv, self._iz_inv = 1.0 / self._ix, 1.0 / self._iy, 1.0 / self._iz
        self._mass_inv = 1.0 / self.mass

        self.state = QuadState(battery_voltage=spec.battery.nominal_voltage)
        self.reset()

    def reset(
        self,
        pos_ned: Optional[np.ndarray] = None,
        vel_ned: Optional[np.ndarray] = None,
        quat_frd_to_ned: Optional[np.ndarray] = None,
        omega_frd: Optional[np.ndarray] = None,
        hover_init: bool = True,
        armed: bool = True,
        battery_soc: float = 1.0,
    ) -> QuadState:
        """Reset quadrotor state.

        If `hover_init=True` and drone starts airborne, initializes rotor speeds to exact
        analytical hover speed so the vehicle starts in smooth trim without an initial drop.
        """
        p0 = np.array([0.0, 0.0, -1.5], dtype=np.float64) if pos_ned is None else np.asarray(pos_ned, dtype=np.float64).copy()
        v0 = np.zeros(3, dtype=np.float64) if vel_ned is None else np.asarray(vel_ned, dtype=np.float64).copy()
        q0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64) if quat_frd_to_ned is None else normalize_quat(quat_frd_to_ned)
        w0 = np.zeros(3, dtype=np.float64) if omega_frd is None else np.asarray(omega_frd, dtype=np.float64).copy()

        ground_pd = -self.spec.landing_gear_height
        on_ground = bool(p0[2] >= ground_pd - 1e-4)
        if on_ground:
            p0[2] = ground_pd

        if hover_init and armed and not on_ground:
            m_omega = np.full(self.n_rotors, self.spec.hover_rot_velocity, dtype=np.float64)
        elif armed:
            m_omega = np.full(self.n_rotors, self.spec.idle_rot_velocity, dtype=np.float64)
        else:
            m_omega = np.zeros(self.n_rotors, dtype=np.float64)

        bat_v = self._compute_battery_voltage(battery_soc, current_a=0.0)
        self.state = QuadState(
            pos_ned=p0,
            vel_ned=v0,
            quat_frd_to_ned=q0,
            omega_frd=w0,
            motor_omega=m_omega,
            acc_ned=np.zeros(3, dtype=np.float64),
            imu_accel_frd=np.array([0.0, 0.0, -GRAVITY], dtype=np.float64),
            battery_soc=float(np.clip(battery_soc, 0.0, 1.0)),
            battery_voltage=bat_v,
            sim_time=0.0,
            armed=armed,
            on_ground=on_ground,
        )
        return self.state.copy()

    def _compute_battery_voltage(self, soc: float, current_a: float) -> float:
        bat = self.spec.battery
        if not bat.enabled:
            return float(bat.nominal_voltage)
        # Piecewise-smooth LiPo open-circuit curve: empty -> nominal -> full
        s = float(np.clip(soc, 0.0, 1.0))
        v_oc = bat.empty_voltage + (bat.full_voltage - bat.empty_voltage) * (0.15 * s + 0.85 * (s ** 0.7))
        v_load = v_oc - current_a * bat.internal_resistance_ohm
        return float(max(v_load, bat.empty_voltage * 0.85))

    def _voltage_scale(self) -> float:
        if not self.spec.battery.enabled:
            return 1.0
        return float(np.clip(self.state.battery_voltage / self.spec.battery.nominal_voltage, 0.75, 1.15))

    def motor_commands_to_target_omega(self, motor_cmd: np.ndarray, armed: bool) -> np.ndarray:
        """Map normalized motor commands u in [0, 1]^4 to target rotor speeds (rad/s)."""
        if not armed:
            return np.zeros(self.n_rotors, dtype=np.float64)
        u = np.clip(np.asarray(motor_cmd, dtype=np.float64), 0.0, 1.0)
        omega_min = self.spec.idle_rot_velocity
        omega_max = self.spec.max_rot_velocity
        omega_cmd = omega_min + u * (omega_max - omega_min)
        return omega_cmd * self._voltage_scale()

    def _compute_forces_torques_scalar(
        self,
        vx: float, vy: float, vz: float,
        r00: float, r01: float, r02: float,
        r10: float, r11: float, r12: float,
        r20: float, r21: float, r22: float,
        wx: float, wy: float, wz: float,
        mw: np.ndarray,
    ) -> Tuple[float, float, float, float, float, float]:
        # Body-frame airspeed v_air_b = R^T @ v_rel_ned
        vbx = r00 * vx + r10 * vy + r20 * vz
        vby = r01 * vx + r11 * vy + r21 * vz
        vbz = r02 * vx + r12 * vy + r22 * vz

        kf = self.spec.motor_constant
        km = self.spec.moment_constant
        k_drag = self.spec.rotor_drag_coeff
        k_roll = self.spec.rolling_moment_coeff

        fx = 0.0
        fy = 0.0
        fz = 0.0
        tx = 0.0
        ty = 0.0
        tz = 0.0

        rx_t, ry_t, rz_t, sp_t = self._rx, self._ry, self._rz, self._rspin
        for i in range(self.n_rotors):
            wi = float(mw[i])
            w_abs = wi if wi >= 0.0 else -wi
            ti = kf * wi * wi
            rx = rx_t[i]
            ry = ry_t[i]
            rz = rz_t[i]
            sp = sp_t[i]

            fz -= ti
            tx -= ry * ti
            ty += rx * ti
            tz += sp * km * ti

            if k_drag > 0.0 or k_roll > 0.0:
                # Rotor hub velocity projected onto FRD X-Y disk plane: (v_b + w x r)_xy
                vrx = vbx + (wy * rz - wz * ry)
                vry = vby + (wz * rx - wx * rz)
                if k_drag > 0.0:
                    c_d = -w_abs * k_drag
                    dfx = c_d * vrx
                    dfy = c_d * vry
                    fx += dfx
                    fy += dfy
                    # r x [dfx, dfy, 0] = [-rz*dfy, rz*dfx, rx*dfy - ry*dfx]
                    tx -= rz * dfy
                    ty += rz * dfx
                    tz += rx * dfy - ry * dfx
                if k_roll > 0.0:
                    c_r = -sp * w_abs * k_roll
                    tx += c_r * vrx
                    ty += c_r * vry

        fx -= self._ldx * vbx + self._qdx * abs(vbx) * vbx
        fy -= self._ldy * vby + self._qdy * abs(vby) * vby
        fz -= self._ldz * vbz + self._qdz * abs(vbz) * vbz
        return fx, fy, fz, tx, ty, tz

    def compute_forces_and_torques_frd(
        self,
        vel_ned: np.ndarray,
        quat: np.ndarray,
        omega_frd: np.ndarray,
        motor_omega: np.ndarray,
        wind_ned: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute total aerodynamic + thrust force & torque in body FRD frame."""
        R = quat_to_rotmat(quat)
        v_rel = vel_ned if wind_ned is None else (vel_ned - wind_ned)
        fx, fy, fz, tx, ty, tz = self._compute_forces_torques_scalar(
            float(v_rel[0]), float(v_rel[1]), float(v_rel[2]),
            float(R[0, 0]), float(R[0, 1]), float(R[0, 2]),
            float(R[1, 0]), float(R[1, 1]), float(R[1, 2]),
            float(R[2, 0]), float(R[2, 1]), float(R[2, 2]),
            float(omega_frd[0]), float(omega_frd[1]), float(omega_frd[2]),
            motor_omega,
        )
        return np.array([fx, fy, fz], dtype=np.float64), np.array([tx, ty, tz], dtype=np.float64)

    def _ground_contact_forces(
        self,
        pos_z: float,
        vel: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        armed: bool,
        crashed: bool,
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float], bool]:
        """Compliant critically-damped landing-gear contact model (matches Rust Quad6DoF 1:1)."""
        wn = 55.0
        zeta = 1.0
        k_acc = wn * wn
        c_acc = 2.0 * zeta * wn
        delta_eq = GRAVITY / k_acc
        ground_pd = -self.spec.landing_gear_height
        z_contact = ground_pd - delta_eq

        delta = pos_z - z_contact
        if delta <= 0.0:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), False

        a_n_up = max(0.0, k_acc * delta + c_acc * float(vel[2]))
        if a_n_up <= 0.0:
            return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), False

        contact_scale = min(2.5, max(0.15, a_n_up / GRAVITY))
        c_xy = 14.0 * contact_scale
        acc_g = (-c_xy * float(vel[0]), -c_xy * float(vel[1]), -a_n_up)

        c_w = 18.0 * contact_scale
        ax = -c_w * float(omega[0])
        ay = -c_w * float(omega[1])
        az = -c_w * float(omega[2])
        if not crashed and not armed:
            r_g, p_g, _ = quat_to_euler(quat)
            k_skid = 80.0 * contact_scale
            ax -= k_skid * r_g
            ay -= k_skid * p_g
        return acc_g, (ax, ay, az), True

    def _derivatives(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        quat: np.ndarray,
        omega: np.ndarray,
        m_omega: np.ndarray,
        m_omega_cmd: np.ndarray,
        wind_ned: Optional[np.ndarray] = None,
        armed: bool = True,
        crashed: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        qw, qx, qy, qz = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
        qn = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if qn > 1e-12:
            inv_q = 1.0 / qn
            qw *= inv_q; qx *= inv_q; qy *= inv_q; qz *= inv_q
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0

        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wx_q, wy_q, wz_q = qw * qx, qw * qy, qw * qz
        r00 = 1.0 - 2.0 * (yy + zz); r01 = 2.0 * (xy - wz_q); r02 = 2.0 * (xz + wy_q)
        r10 = 2.0 * (xy + wz_q); r11 = 1.0 - 2.0 * (xx + zz); r12 = 2.0 * (yz - wx_q)
        r20 = 2.0 * (xz - wy_q); r21 = 2.0 * (yz + wx_q); r22 = 1.0 - 2.0 * (xx + yy)

        vx, vy, vz = float(vel[0]), float(vel[1]), float(vel[2])
        if wind_ned is not None:
            rvx, rvy, rvz = vx - float(wind_ned[0]), vy - float(wind_ned[1]), vz - float(wind_ned[2])
        else:
            rvx, rvy, rvz = vx, vy, vz

        ox, oy, oz = float(omega[0]), float(omega[1]), float(omega[2])
        fx, fy, fz, tx, ty, tz = self._compute_forces_torques_scalar(
            rvx, rvy, rvz, r00, r01, r02, r10, r11, r12, r20, r21, r22, ox, oy, oz, m_omega
        )
        acc_g, alpha_g, _ = self._ground_contact_forces(float(pos[2]), vel, quat, omega, armed, crashed)

        mi = self._mass_inv
        acc_ned = np.array(
            [
                (r00 * fx + r01 * fy + r02 * fz) * mi + acc_g[0],
                (r10 * fx + r11 * fy + r12 * fz) * mi + acc_g[1],
                (r20 * fx + r21 * fy + r22 * fz) * mi + GRAVITY + acc_g[2],
            ],
            dtype=np.float64,
        )

        # I * dw/dt = tau - w x (I * w) + ground contact torque
        ix_ox, iy_oy, iz_oz = self._ix * ox, self._iy * oy, self._iz * oz
        alpha_frd = np.array(
            [
                (tx - (oy * iz_oz - oz * iy_oy)) * self._ix_inv + alpha_g[0],
                (ty - (oz * ix_ox - ox * iz_oz)) * self._iy_inv + alpha_g[1],
                (tz - (ox * iy_oy - oy * ix_ox)) * self._iz_inv + alpha_g[2],
            ],
            dtype=np.float64,
        )

        q_dot = np.array(
            [
                0.5 * (-qx * ox - qy * oy - qz * oz),
                0.5 * (qw * ox + qy * oz - qz * oy),
                0.5 * (qw * oy - qx * oz + qz * ox),
                0.5 * (qw * oz + qx * oy - qy * ox),
            ],
            dtype=np.float64,
        )

        tau_up = self.spec.time_constant_up
        tau_dn = self.spec.time_constant_down
        m_dot = np.empty(self.n_rotors, dtype=np.float64)
        for i in range(self.n_rotors):
            diff = float(m_omega_cmd[i] - m_omega[i])
            tau = tau_up if diff >= 0.0 else tau_dn
            m_dot[i] = diff / (tau if tau > 1e-4 else 1e-4)

        return vel, acc_ned, q_dot, alpha_frd, m_dot

    def step(
        self,
        motor_cmd: np.ndarray,
        dt: float = 0.004,
        wind_ned: Optional[np.ndarray] = None,
    ) -> QuadState:
        """Advance 6-DoF quadrotor state by `dt` seconds using RK4 integration."""
        s = self.state
        m_cmd = self.motor_commands_to_target_omega(motor_cmd, armed=s.armed)

        p, v, q, w, mw = s.pos_ned, s.vel_ned, s.quat_frd_to_ned, s.omega_frd, s.motor_omega

        k1_p, k1_v, k1_q, k1_w, k1_m = self._derivatives(p, v, q, w, mw, m_cmd, wind_ned, s.armed, s.crashed)
        k2_p, k2_v, k2_q, k2_w, k2_m = self._derivatives(
            p + 0.5 * dt * k1_p,
            v + 0.5 * dt * k1_v,
            q + 0.5 * dt * k1_q,
            w + 0.5 * dt * k1_w,
            np.maximum(mw + 0.5 * dt * k1_m, 0.0),
            m_cmd,
            wind_ned,
            s.armed,
            s.crashed,
        )
        k3_p, k3_v, k3_q, k3_w, k3_m = self._derivatives(
            p + 0.5 * dt * k2_p,
            v + 0.5 * dt * k2_v,
            q + 0.5 * dt * k2_q,
            w + 0.5 * dt * k2_w,
            np.maximum(mw + 0.5 * dt * k2_m, 0.0),
            m_cmd,
            wind_ned,
            s.armed,
            s.crashed,
        )
        k4_p, k4_v, k4_q, k4_w, k4_m = self._derivatives(
            p + dt * k3_p,
            v + dt * k3_v,
            q + dt * k3_q,
            w + dt * k3_w,
            np.maximum(mw + dt * k3_m, 0.0),
            m_cmd,
            wind_ned,
            s.armed,
            s.crashed,
        )

        p_new = p + (dt / 6.0) * (k1_p + 2.0 * k2_p + 2.0 * k3_p + k4_p)
        v_new = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
        q_new = normalize_quat(q + (dt / 6.0) * (k1_q + 2.0 * k2_q + 2.0 * k3_q + k4_q))
        w_new = w + (dt / 6.0) * (k1_w + 2.0 * k2_w + 2.0 * k3_w + k4_w)
        mw_new = np.clip(
            mw + (dt / 6.0) * (k1_m + 2.0 * k2_m + 2.0 * k3_m + k4_m),
            0.0,
            self.spec.max_rot_velocity * 1.15,
        )

        # Safety floor clamp only for extreme high-speed crashes (>8cm below landing gear)
        ground_pd = -self.spec.landing_gear_height
        deep_floor_pd = ground_pd + 0.08
        if p_new[2] > deep_floor_pd:
            p_new[2] = deep_floor_pd
            if v_new[2] > 0.0:
                v_new[2] = -0.18 * v_new[2] if (s.crashed and v_new[2] > 1.2) else 0.0

        _, _, on_ground = self._ground_contact_forces(float(p_new[2]), v_new, q_new, w_new, s.armed, s.crashed)

        # Discrete-impulse-consistent acceleration & IMU specific force (for EKF2)
        acc_ned = (v_new - v) / max(dt, 1e-9)
        R_b2n = quat_to_rotmat(q_new)
        imu_accel_frd = R_b2n.T @ (acc_ned - np.array([0.0, 0.0, GRAVITY], dtype=np.float64))

        # Battery discharge update (current scales approximately with collective thrust^1.5)
        soc_new = s.battery_soc
        if self.spec.battery.enabled and s.armed:
            hover_t = self.mass * GRAVITY
            cur_t = float(np.sum(self.spec.motor_constant * (mw_new ** 2)))
            current_a = self.spec.battery.hover_current_a * ((max(cur_t, 0.0) / max(hover_t, 1e-6)) ** 1.5)
            cap_as = self.spec.battery.capacity_mah * 3.6  # mAh -> A*s
            soc_new = max(0.0, soc_new - (current_a * dt) / max(cap_as, 1.0))
            v_bat = self._compute_battery_voltage(soc_new, current_a)
        else:
            v_bat = self._compute_battery_voltage(soc_new, 0.0)

        self.state = QuadState(
            pos_ned=p_new,
            vel_ned=v_new,
            quat_frd_to_ned=q_new,
            omega_frd=w_new,
            motor_omega=mw_new,
            acc_ned=acc_ned,
            imu_accel_frd=imu_accel_frd,
            battery_soc=soc_new,
            battery_voltage=v_bat,
            sim_time=s.sim_time + dt,
            armed=s.armed,
            on_ground=on_ground,
            crashed=s.crashed,
        )
        return self.state.copy()

    def apply_collision_impulse(
        self,
        normal_ned: np.ndarray,
        penetration_m: float = 0.02,
        restitution: float = 0.35,
        crash_disarm: bool = True,
    ) -> None:
        """Apply realistic physical collision bounce, tumble spin, and optional crash disarm."""
        s = self.state
        n = np.asarray(normal_ned, dtype=np.float64)
        norm = float(np.linalg.norm(n))
        if norm < 1e-9:
            n = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
        else:
            n = n / norm

        # 1. Push drone cleanly outside the obstacle surface (prevents tunneling)
        s.pos_ned = s.pos_ned + n * (max(float(penetration_m), 0.0) + 0.02)

        # 2. Reflect inward velocity with restitution and tangential friction
        v_n = float(np.dot(s.vel_ned, n))
        impact_speed = max(-v_n, float(np.linalg.norm(s.vel_ned)), 0.8)
        if v_n < 0.0:
            v_tang = s.vel_ned - v_n * n
            s.vel_ned = 0.55 * v_tang - (restitution * v_n) * n
        else:
            # Ensure gentle outward separation impulse even at low hover brush speed
            s.vel_ned = 0.6 * s.vel_ned + 0.5 * n

        # 3. Inject realistic off-center prop-strike tumble angular velocity
        if not s.crashed:
            R_b2n = quat_to_rotmat(s.quat_frd_to_ned)
            n_body = R_b2n.T @ n
            # Cross impact normal with body Z + slight asymmetry -> natural flip away from obstacle
            tumble_axis = np.cross(n_body, np.array([0.0, 0.0, 1.0]))
            tn = float(np.linalg.norm(tumble_axis))
            if tn > 1e-6:
                tumble_axis /= tn
            else:
                tumble_axis = np.array([1.0, 0.5, 0.0]) / math.sqrt(1.25)
            spin_mag = float(np.clip(2.2 * impact_speed, 3.0, 10.0))
            s.omega_frd = s.omega_frd + spin_mag * tumble_axis + np.array([0.0, 0.0, 1.5])

        # 4. Crash disarm cuts motor commands so drone tumbles & falls realistically
        if crash_disarm:
            s.armed = False
            s.crashed = True

    def get_noisy_sensors(self) -> Dict[str, np.ndarray]:
        """Return IMU + Odometry measurements (adds configured Gaussian noise if enabled)."""
        s = self.state
        nc = self.spec.noise
        if not nc.enabled:
            return {
                "pos_ned": s.pos_ned.copy(),
                "vel_ned": s.vel_ned.copy(),
                "quat_frd_to_ned": s.quat_frd_to_ned.copy(),
                "gyro_frd": s.omega_frd.copy(),
                "accel_frd": s.imu_accel_frd.copy(),
            }

        pos = s.pos_ned + self.rng.normal(0.0, nc.pos_noise_std, size=3)
        vel = s.vel_ned + self.rng.normal(0.0, nc.vel_noise_std, size=3)
        gyro = s.omega_frd + self.rng.normal(0.0, nc.gyro_noise_std, size=3)
        accel = s.imu_accel_frd + self.rng.normal(0.0, nc.accel_noise_std, size=3)

        # Small attitude perturbation
        d_ang = self.rng.normal(0.0, nc.att_noise_rad, size=3)
        dq = normalize_quat(np.array([1.0, 0.5 * d_ang[0], 0.5 * d_ang[1], 0.5 * d_ang[2]]))
        from .frames import quat_multiply

        q_noisy = normalize_quat(quat_multiply(s.quat_frd_to_ned, dq))
        return {
            "pos_ned": pos,
            "vel_ned": vel,
            "quat_frd_to_ned": q_noisy,
            "gyro_frd": gyro,
            "accel_frd": accel,
        }
