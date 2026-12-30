"""Coordinate frame conversions and quaternion math for HeavenJo.

Convention (100% aligned with PX4 & MAVLink):
- World frame: NED (North +X, East +Y, Down +Z)
- Body frame:  FRD (Forward +X, Right +Y, Down +Z)
- MuJoCo world: NWU (North +X, West +Y, Up +Z)
- MuJoCo body:  FLU (Forward +X, Left +Y, Up +Z)
- Quaternions:  scalar-first [qw, qx, qy, qz], representing body -> world rotation.

Exact conjugation S = diag(1, -1, -1) flips NED <-> NWU and FRD <-> FLU simultaneously:
    pos_mj  = [pn, -pe, -pd]
    quat_mj = [qw, +qx, -qy, -qz]
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np

GRAVITY = 9.80665  # Standard gravity (m/s^2), matches PX4 CONSTANTS_ONE_G


def normalize_quat(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion [qw, qx, qy, qz] with positive scalar convention optional."""
    q = np.asarray(q, dtype=np.float64)
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    """Return quaternion conjugate (inverse for unit quaternion)."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2 for scalar-first quaternions [w, x, y, z]."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert unit quaternion [qw, qx, qy, qz] to 3x3 rotation matrix (body -> world)."""
    w, x, y, z = normalize_quat(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [qw, qx, qy, qz] (Shepperd method)."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = normalize_quat(np.array([w, x, y, z], dtype=np.float64))
    if q[0] < 0.0:
        q = -q
    return q


def quat_to_euler(q: np.ndarray) -> Tuple[float, float, float]:
    """Convert NED/FRD quaternion to intrinsic ZYX Euler angles (roll, pitch, yaw) in rad."""
    w, x, y, z = normalize_quat(q)
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def euler_to_quat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert intrinsic ZYX Euler angles (roll, pitch, yaw) in rad to [qw, qx, qy, qz]."""
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return normalize_quat(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


def quat_derivative(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Time derivative dq/dt = 0.5 * q * [0, wx, wy, wz] for body-frame angular velocity."""
    w_quat = np.array([0.0, omega_body[0], omega_body[1], omega_body[2]], dtype=np.float64)
    return 0.5 * quat_multiply(q, w_quat)


def body_rate_to_delta_quat(omega_body: np.ndarray, dt: float) -> np.ndarray:
    """Exact exponential map dq = exp(0.5 * omega * dt), numerically smooth near ||omega||=0."""
    theta_vec = np.asarray(omega_body, dtype=np.float64) * dt
    theta = float(np.linalg.norm(theta_vec))
    half = 0.5 * theta
    if theta < 1e-6:
        # Taylor expansion: cos(half) ~ 1 - half^2/2, sin(half)/theta ~ 0.5 - theta^2/48
        w = 1.0 - 0.5 * half * half
        scale = 0.5 - (theta * theta) / 48.0
    else:
        w = math.cos(half)
        scale = math.sin(half) / theta
    return normalize_quat(np.array([w, scale * theta_vec[0], scale * theta_vec[1], scale * theta_vec[2]]))


def wrap_pi(angle: float) -> float:
    """Wrap angle in radians to (-pi, pi]."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


# =============================================================================
# NED/FRD <-> MuJoCo NWU/FLU Conversions
# =============================================================================
def ned_to_mujoco_pos(pos_ned: np.ndarray) -> np.ndarray:
    """Convert world position NED [pn, pe, pd] -> MuJoCo NWU [pn, -pe, -pd]."""
    p = np.asarray(pos_ned, dtype=np.float64)
    return np.array([p[0], -p[1], -p[2]], dtype=np.float64)


def mujoco_to_ned_pos(pos_mj: np.ndarray) -> np.ndarray:
    """Convert MuJoCo NWU [x, y, z] -> world position NED [x, -y, -z]."""
    p = np.asarray(pos_mj, dtype=np.float64)
    return np.array([p[0], -p[1], -p[2]], dtype=np.float64)


def ned_to_mujoco_quat(q_frd_to_ned: np.ndarray) -> np.ndarray:
    """Convert FRD->NED quaternion [qw, qx, qy, qz] -> FLU->NWU [qw, qx, -qy, -qz]."""
    q = normalize_quat(q_frd_to_ned)
    return np.array([q[0], q[1], -q[2], -q[3]], dtype=np.float64)


def mujoco_to_ned_quat(q_flu_to_nwu: np.ndarray) -> np.ndarray:
    """Convert FLU->NWU quaternion [qw, qx, qy, qz] -> FRD->NED [qw, qx, -qy, -qz]."""
    q = normalize_quat(q_flu_to_nwu)
    return np.array([q[0], q[1], -q[2], -q[3]], dtype=np.float64)


def ned_to_mujoco_pose(pos_ned: np.ndarray, q_frd_to_ned: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Convert NED/FRD pose to MuJoCo NWU/FLU (pos, quat)."""
    return ned_to_mujoco_pos(pos_ned), ned_to_mujoco_quat(q_frd_to_ned)


def frd_to_flu_vec(v_frd: np.ndarray) -> np.ndarray:
    """Convert vector from FRD [x, y, z] to FLU [x, -y, -z] (involution)."""
    v = np.asarray(v_frd, dtype=np.float64)
    return np.array([v[0], -v[1], -v[2]], dtype=np.float64)


flu_to_frd_vec = frd_to_flu_vec


def enu_to_ned_vec(v_enu: np.ndarray) -> np.ndarray:
    """Convert vector from ENU [e, n, u] to NED [n, e, -u]."""
    v = np.asarray(v_enu, dtype=np.float64)
    return np.array([v[1], v[0], -v[2]], dtype=np.float64)


def ned_to_enu_vec(v_ned: np.ndarray) -> np.ndarray:
    """Convert vector from NED [n, e, d] to ENU [e, n, -d]."""
    v = np.asarray(v_ned, dtype=np.float64)
    return np.array([v[1], v[0], -v[2]], dtype=np.float64)
