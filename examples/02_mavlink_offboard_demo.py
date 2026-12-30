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
MAV_MODE_FLAG_SAFETY_ARMED        = 128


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


def drain_state(conn, state: dict) -> None:
    # Bound per-tick drain count: PX4 SITL Onboard streams >500 msgs/s, so an unbounded
    # `while True` loop would starve the control loop and never send ARM/setpoints!
    for _ in range(40):
        msg = conn.recv_match(blocking=False)
        if msg is None:
            break
        mtype = msg.get_type()
        if mtype == "HEARTBEAT" and msg.get_srcSystem() == conn.target_system:
            state["armed"] = bool(int(msg.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED)
        elif mtype == "LOCAL_POSITION_NED":
            state["pos"] = (float(msg.x), float(msg.y), float(msg.z))
        elif mtype == "ODOMETRY":
            state["pos"] = (float(msg.x), float(msg.y), float(msg.z))
        elif mtype == "STATUSTEXT":
            print(f"[PX4] {msg.text}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="HeavenJo pure-pymavlink offboard demo")
    parser.add_argument("--url", default="udpin:0.0.0.0:14540", help="MAVLink endpoint (UDP or serial)")
    args = parser.parse_args()

    print(f"[pymavlink] Connecting to {args.url} ...", flush=True)
    conn = mavutil.mavlink_connection(args.url, source_system=255)
    hb = conn.wait_heartbeat(timeout=15.0)
    if hb is None:
        raise SystemExit("Timed out waiting for PX4 heartbeat on " + args.url)
    print(f"[pymavlink] Connected to sys={conn.target_system} comp={conn.target_component}", flush=True)

    t0 = time.monotonic()
    state = {"armed": bool(int(hb.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED), "pos": (0.0, 0.0, 0.0)}

    # Capture current local XY so takeoff lifts straight up from spawn position
    for _ in range(15):
        drain_state(conn, state)
        x0, y0, _ = state["pos"]
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        time.sleep(0.03)
    x0, y0, _ = state["pos"]

    # 1. Switch to OFFBOARD & ARM (retry every 0.5s up to 10s until PX4 confirms ARMED)
    print(f"[pymavlink] Requesting OFFBOARD + ARM (target=[{x0:.2f}, {y0:.2f}, -1.50] m) ...", flush=True)
    arm_deadline = time.monotonic() + 10.0
    last_req = 0.0
    while time.monotonic() < arm_deadline and not state["armed"]:
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        if time.monotonic() - last_req >= 0.5:
            last_req = time.monotonic()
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
        drain_state(conn, state)
        time.sleep(0.025)

    if not state["armed"]:
        raise SystemExit("[pymavlink] Failed to arm within 10s (ensure PX4 prints 'Ready for takeoff!').")

    # 2. Climb to 1.5m and stabilize (wait for real altitude climb — works for both SoftPX4 & real PX4 SITL!)
    print("[pymavlink] ARMED! Climbing to 1.5m ...", flush=True)
    climb_deadline = time.monotonic() + 8.0
    reached_since = None
    while time.monotonic() < climb_deadline:
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        drain_state(conn, state)
        alt = -state["pos"][2]
        if alt >= 1.25:
            if reached_since is None:
                reached_since = time.monotonic()
                print(f"[pymavlink] Reached altitude {alt:.2f}m, stabilizing ...", flush=True)
            elif time.monotonic() - reached_since >= 0.8:
                break
        time.sleep(0.025)

    # 3. Position waypoint forward (+1.8m North)
    tx = x0 + 1.8
    print(f"[pymavlink] Flying POSITION -> [{tx:.2f}, {y0:.2f}, -1.50] m ...", flush=True)
    for _ in range(120):
        send_pos(conn, t0, tx, y0, -1.5, 0.0)
        drain_state(conn, state)
        time.sleep(0.025)

    # 4. Velocity lateral + yaw rate
    print("[pymavlink] Flying VELOCITY [0.0, 0.8, 0.0] m/s ...", flush=True)
    for _ in range(70):
        send_vel(conn, t0, 0.0, 0.8, 0.0, yaw_rate=0.25)
        drain_state(conn, state)
        time.sleep(0.025)

    # 5. Brief CTBR (PX4 THR_MDL_FAC=1.0 linear thrust 0.53 -> sqrt(0.53)=0.728 hover + gentle roll rate)
    print("[pymavlink] Testing CTBR (thrust=0.53, roll_rate=+0.15 rad/s) ...", flush=True)
    for _ in range(25):
        send_ctbr(conn, t0, 0.53, 0.15, 0.0, 0.0)
        drain_state(conn, state)
        time.sleep(0.025)

    # 6. Return to HOLD mode
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavlink2.MAV_CMD_DO_SET_MODE, 0,
        MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_MAIN_AUTO, PX4_SUB_LOITER, 0, 0, 0, 0,
    )
    print(f"[pymavlink] Switched to HOLD at pos={tuple(round(v, 2) for v in state['pos'])}. Done!", flush=True)
    time.sleep(0.3)
    conn.close()


if __name__ == "__main__":
    main()
