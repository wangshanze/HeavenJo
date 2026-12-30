"""HeavenJo Pure-pymavlink Offboard Demo (ZERO heavenjo import required!).

100% standard MAVLink v2 via `pymavlink` — identical code works unchanged against:
  1. HeavenJo Studio (MAV mode, Virtual PX4 UDP :14540)
  2. WSL2 / Linux PX4 SITL (UDP :14540)
  3. Real PX4 Flight Controller (e.g. `--url /dev/ttyTHS1` or `COM3`)

Install dependency:
    pip install pymavlink

Usage:
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540
"""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil
from pymavlink.dialects.v20 import common as mavlink2


POS_MASK_XYZ_YAW = 0b0000_1001_1111_1000  # use x, y, z, yaw
VEL_MASK_VXYZ_YR = 0b0000_0101_1100_0111  # use vx, vy, vz, yaw_rate
ATT_MASK_CTBR    = 0b1000_0000            # ignore quaternion, use body rates + collective thrust

PX4_MAIN_AUTO     = 4
PX4_MAIN_OFFBOARD = 6
PX4_SUB_LOITER    = 3
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1


def send_pos(conn, t0: float, x: float, y: float, z: float, yaw: float = 0.0) -> None:
    ms = int((time.monotonic() - t0) * 1000.0) & 0xFFFFFFFF
    conn.mav.set_position_target_local_ned_send(
        ms, conn.target_system, conn.target_component,
        mavlink2.MAV_FRAME_LOCAL_NED, POS_MASK_XYZ_YAW,
        x, y, z, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, yaw, 0.0,
    )


def send_vel(conn, t0: float, vx: float, vy: float, vz: float, yaw_rate: float = 0.0) -> None:
    ms = int((time.monotonic() - t0) * 1000.0) & 0xFFFFFFFF
    conn.mav.set_position_target_local_ned_send(
        ms, conn.target_system, conn.target_component,
        mavlink2.MAV_FRAME_LOCAL_NED, VEL_MASK_VXYZ_YR,
        0.0, 0.0, 0.0, vx, vy, vz, 0.0, 0.0, 0.0, 0.0, yaw_rate,
    )


def send_ctbr(conn, t0: float, thrust_norm: float, wx: float, wy: float, wz: float) -> None:
    ms = int((time.monotonic() - t0) * 1000.0) & 0xFFFFFFFF
    conn.mav.set_attitude_target_send(
        ms, conn.target_system, conn.target_component,
        ATT_MASK_CTBR, [1.0, 0.0, 0.0, 0.0], wx, wy, wz, thrust_norm,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="HeavenJo pure-pymavlink offboard demo")
    parser.add_argument("--url", default="udpin:0.0.0.0:14540", help="MAVLink endpoint (UDP or serial)")
    args = parser.parse_args()

    print(f"[pymavlink] Connecting to {args.url} ...")
    conn = mavutil.mavlink_connection(args.url, source_system=255)
    hb = conn.wait_heartbeat(timeout=10.0)
    if hb is None:
        raise SystemExit("Timed out waiting for PX4 heartbeat on " + args.url)
    print(f"[pymavlink] Connected to sys={conn.target_system} comp={conn.target_component}")

    t0 = time.monotonic()

    # 1. Pre-stream 15 position setpoints (standard PX4 Offboard requirement)
    for _ in range(15):
        send_pos(conn, t0, 1.0, 0.0, -1.5, 0.0)
        time.sleep(0.03)

    # 2. Switch to PX4 OFFBOARD mode & ARM
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavlink2.MAV_CMD_DO_SET_MODE, 0,
        MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_MAIN_OFFBOARD, 0, 0, 0, 0, 0,
    )
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavlink2.MAV_CMD_COMPONENT_ARM_DISARM, 0,
        1.0, 0.0, 0, 0, 0, 0, 0,
    )
    print("[pymavlink] Armed & OFFBOARD — taking off to [1.0, 0.0, -1.5] m ...")
    for _ in range(90):
        send_pos(conn, t0, 1.0, 0.0, -1.5, 0.0)
        time.sleep(0.02)

    # 3. Position waypoint forward
    print("[pymavlink] Flying POSITION -> [2.8, 0.0, -1.5] m ...")
    for _ in range(110):
        send_pos(conn, t0, 2.8, 0.0, -1.5, 0.0)
        time.sleep(0.02)

    # 4. Velocity lateral + yaw rate
    print("[pymavlink] Flying VELOCITY [0.0, 0.8, 0.0] m/s ...")
    for _ in range(70):
        send_vel(conn, t0, 0.0, 0.8, 0.0, yaw_rate=0.25)
        time.sleep(0.02)

    # 5. Brief CTBR (normalized thrust + roll rate)
    print("[pymavlink] Testing CTBR (thrust=0.73, roll_rate=+0.15 rad/s) ...")
    for _ in range(30):
        send_ctbr(conn, t0, 0.73, 0.15, 0.0, 0.0)
        time.sleep(0.02)

    # 6. Return to HOLD mode
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavlink2.MAV_CMD_DO_SET_MODE, 0,
        MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_MAIN_AUTO, PX4_SUB_LOITER, 0, 0, 0, 0,
    )
    print("[pymavlink] Switched to HOLD. Done!")
    time.sleep(0.3)
    conn.close()


if __name__ == "__main__":
    main()
