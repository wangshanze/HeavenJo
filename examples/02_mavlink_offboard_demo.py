"""HeavenJo Pure-pymavlink Offboard Demo (ZERO heavenjo import required!).

100% standard MAVLink v2 via `pymavlink` — identical code works unchanged against:
  1. HeavenJo Studio (MAV mode, Virtual PX4 UDP :14540)
  2. WSL2 / Linux PX4 SITL (UDP :14540)
  3. Real PX4 Flight Controller (e.g. `--url /dev/ttyTHS1` or `COM3`)

Hover thrust for CTBR is automatically queried from the flight controller via standard
MAVLink `PARAM_REQUEST_READ("MPC_THR_HOVER")` (supporting X500, Iris, and custom airframes),
or can be explicitly overridden via `--hover-thrust <float>` or `--airframe <x500|iris>`.

Strict closed-loop verification (zero false-positive passes):
  - Verifies BOTH `ARMED` and `OFFBOARD` mode via HEARTBEAT custom_mode.
  - Verifies live position telemetry and real altitude climb to >= 1.25 m before flying.
  - Verifies `AUTO / LOITER (HOLD)` mode confirmation via HEARTBEAT before exiting 0.

Install dependency:
    pip install pymavlink

Usage:
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540 --airframe iris
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540 --hover-thrust 0.4939
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Optional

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

# Analytical fallback normalized hover thrusts at THR_MDL_FAC = 1.0
AIRFRAME_FALLBACK_HOVER = {
    "x500": 0.531068,
    "iris": 0.493852,
}


def decode_px4_mode(custom_mode: int) -> tuple[int, int]:
    cm = int(custom_mode)
    return (cm >> 16) & 0xFF, (cm >> 24) & 0xFF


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
    now = time.monotonic()
    for _ in range(40):
        msg = conn.recv_match(blocking=False)
        if msg is None:
            break
        mtype = msg.get_type()
        if mtype == "HEARTBEAT" and msg.get_srcSystem() == conn.target_system:
            state["armed"] = bool(int(msg.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED)
            state["main_mode"], state["sub_mode"] = decode_px4_mode(msg.custom_mode)
            state["last_hb_t"] = now
        elif mtype == "LOCAL_POSITION_NED":
            state["pos"] = (float(msg.x), float(msg.y), float(msg.z))
            state["pos_updates"] += 1
            state["last_pos_t"] = now
        elif mtype == "ODOMETRY":
            state["pos"] = (float(msg.x), float(msg.y), float(msg.z))
            state["pos_updates"] += 1
            state["last_pos_t"] = now
        elif mtype == "STATUSTEXT":
            print(f"[PX4] {msg.text}", flush=True)


def query_px4_param(conn, name: str, timeout_s: float = 1.5) -> Optional[float]:
    """Query a float parameter from PX4 / Virtual PX4 via standard MAVLink PARAM_REQUEST_READ."""
    deadline = time.monotonic() + timeout_s
    last_tx = 0.0
    while time.monotonic() < deadline:
        if time.monotonic() - last_tx >= 0.4:
            last_tx = time.monotonic()
            conn.mav.param_request_read_send(
                conn.target_system, conn.target_component, name.encode("ascii"), -1
            )
        for _ in range(50):
            msg = conn.recv_match(blocking=False)
            if msg is None:
                break
            if msg.get_type() == "PARAM_VALUE":
                raw = msg.param_id
                pid = raw.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip() if isinstance(raw, bytes) else str(raw).rstrip("\x00").strip()
                if pid == name:
                    return float(msg.param_value)
        time.sleep(0.02)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="HeavenJo pure-pymavlink offboard demo")
    parser.add_argument("--url", default="udpin:0.0.0.0:14540", help="MAVLink endpoint (UDP or serial)")
    parser.add_argument("--airframe", default="x500", help="Fallback airframe preset if MPC_THR_HOVER query unavailable")
    parser.add_argument("--hover-thrust", type=float, default=None, help="Explicit normalized CTBR hover thrust override [0..1]")
    args = parser.parse_args()

    print(f"[pymavlink] Connecting to {args.url} ...", flush=True)
    conn = mavutil.mavlink_connection(args.url, source_system=255)
    hb = conn.wait_heartbeat(timeout=15.0)
    if hb is None:
        raise SystemExit("Timed out waiting for PX4 heartbeat on " + args.url)
    print(f"[pymavlink] Connected to sys={conn.target_system} comp={conn.target_component}", flush=True)

    # Resolve calibrated normalized hover thrust for CTBR
    if args.hover_thrust is not None:
        hover_thrust = max(0.1, min(0.9, float(args.hover_thrust)))
        hover_src = "CLI --hover-thrust"
    else:
        queried = query_px4_param(conn, "MPC_THR_HOVER", timeout_s=1.5)
        if queried is not None and 0.1 < queried < 0.9:
            hover_thrust = queried
            hover_src = "MAVLink MPC_THR_HOVER"
        else:
            hover_thrust = AIRFRAME_FALLBACK_HOVER.get(args.airframe.lower().strip(), 0.531068)
            hover_src = f"preset({args.airframe})"
    print(f"[pymavlink] Calibrated CTBR hover thrust = {hover_thrust:.4f} (source: {hover_src})", flush=True)

    t0 = time.monotonic()
    m_init, s_init = decode_px4_mode(hb.custom_mode)
    state = {
        "armed": bool(int(hb.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED),
        "main_mode": m_init,
        "sub_mode": s_init,
        "pos": (0.0, 0.0, 0.0),
        "pos_updates": 0,
        "last_pos_t": 0.0,
        "last_hb_t": t0,
    }

    # Capture current local XY so takeoff lifts straight up from spawn position
    for _ in range(15):
        drain_state(conn, state)
        x0, y0, _ = state["pos"]
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        time.sleep(0.03)
    if state["pos_updates"] == 0:
        conn.close()
        raise SystemExit("[pymavlink] Failed: no LOCAL_POSITION_NED / ODOMETRY telemetry received.")
    x0, y0, _ = state["pos"]

    # 1. Switch to OFFBOARD & ARM — require BOTH armed==True AND main_mode==OFFBOARD!
    print(f"[pymavlink] Requesting OFFBOARD + ARM (target=[{x0:.2f}, {y0:.2f}, -1.50] m) ...", flush=True)
    arm_deadline = time.monotonic() + 10.0
    last_req = 0.0
    while time.monotonic() < arm_deadline and not (state["armed"] and state["main_mode"] == PX4_MAIN_OFFBOARD):
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        if time.monotonic() - last_req >= 0.5:
            last_req = time.monotonic()
            if state["main_mode"] != PX4_MAIN_OFFBOARD:
                conn.mav.command_long_send(
                    conn.target_system, conn.target_component,
                    mavlink2.MAV_CMD_DO_SET_MODE, 0,
                    MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_MAIN_OFFBOARD, 0, 0, 0, 0, 0,
                )
            if not state["armed"]:
                conn.mav.command_long_send(
                    conn.target_system, conn.target_component,
                    mavlink2.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                    1.0, 0.0, 0, 0, 0, 0, 0,
                )
        drain_state(conn, state)
        time.sleep(0.025)

    if not (state["armed"] and state["main_mode"] == PX4_MAIN_OFFBOARD):
        conn.close()
        raise SystemExit(
            f"[pymavlink] Failed to enter OFFBOARD + ARMED within 10s "
            f"(armed={state['armed']}, main_mode={state['main_mode']}, sub_mode={state['sub_mode']})."
        )

    # 2. Climb to 1.5m and verify real altitude climb (fail fast on timeout!)
    print("[pymavlink] ARMED in OFFBOARD! Climbing to 1.5m ...", flush=True)
    climb_deadline = time.monotonic() + 8.0
    reached_since = None
    climb_ok = False
    pos_updates_at_climb_start = state["pos_updates"]
    while time.monotonic() < climb_deadline:
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        drain_state(conn, state)
        alt = -state["pos"][2]
        if state["pos_updates"] > pos_updates_at_climb_start and alt >= 1.25:
            if reached_since is None:
                reached_since = time.monotonic()
                print(f"[pymavlink] Reached altitude {alt:.2f}m, stabilizing ...", flush=True)
            elif time.monotonic() - reached_since >= 0.8:
                climb_ok = True
                break
        time.sleep(0.025)

    if not climb_ok:
        conn.close()
        raise SystemExit(
            f"[pymavlink] Failed: did not reach stable >=1.25m takeoff altitude within 8s "
            f"(alt={-state['pos'][2]:.2f}m, pos_updates={state['pos_updates'] - pos_updates_at_climb_start})."
        )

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

    # 5. Brief CTBR using auto-calibrated hover thrust + gentle roll rate
    print(f"[pymavlink] Testing CTBR (thrust={hover_thrust:.4f}, roll_rate=+0.15 rad/s) ...", flush=True)
    for _ in range(25):
        send_ctbr(conn, t0, hover_thrust, 0.15, 0.0, 0.0)
        drain_state(conn, state)
        time.sleep(0.025)

    # 6. Switch to HOLD mode and wait for explicit HEARTBEAT confirmation
    hold_deadline = time.monotonic() + 3.0
    last_hold_req = 0.0
    hold_ok = False
    while time.monotonic() < hold_deadline:
        if time.monotonic() - last_hold_req >= 0.4:
            last_hold_req = time.monotonic()
            conn.mav.command_long_send(
                conn.target_system, conn.target_component,
                mavlink2.MAV_CMD_DO_SET_MODE, 0,
                MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_MAIN_AUTO, PX4_SUB_LOITER, 0, 0, 0, 0,
            )
        drain_state(conn, state)
        if state["main_mode"] == PX4_MAIN_AUTO and state["sub_mode"] == PX4_SUB_LOITER:
            hold_ok = True
            break
        time.sleep(0.025)

    conn.close()
    if not hold_ok:
        raise SystemExit(
            f"[pymavlink] Failed: HOLD (AUTO/LOITER) mode not confirmed within 3s "
            f"(main_mode={state['main_mode']}, sub_mode={state['sub_mode']})."
        )
    print(f"[pymavlink] Confirmed HOLD at pos={tuple(round(v, 2) for v in state['pos'])}. Done!", flush=True)


if __name__ == "__main__":
    main()
