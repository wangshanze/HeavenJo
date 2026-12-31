"""HeavenJo Pure-pymavlink Offboard Demo (ZERO heavenjo import required!).

100% standard MAVLink v2 via `pymavlink` — identical code works unchanged against:
  1. HeavenJo Studio (MAV mode, Virtual PX4 UDP :14540)
  2. WSL2 / Linux PX4 SITL (UDP :14540)
  3. Real PX4 Flight Controller (e.g. `--url /dev/ttyTHS1` or `COM3`)

Hover thrust for CTBR is automatically queried from the flight controller via standard
MAVLink `PARAM_REQUEST_READ("MPC_THR_HOVER")` (supporting all five simulated presets and custom airframes),
or can be explicitly overridden via `--hover-thrust <float>` or `--airframe <model>`.

Strict closed-loop verification (zero false-positive passes):
  - Filters ALL telemetry strictly by target `(srcSystem, srcComponent)` so stray systems cannot interfere.
  - Tracks fresh HEARTBEAT and position telemetry timestamps + monotonic sequence counters.
  - Verifies BOTH `ARMED` and `OFFBOARD` mode via fresh HEARTBEAT continuously across takeoff and flight.
  - Climb stabilization requires CONTINUOUS fresh position updates (>= 5 distinct updates over >= 0.8 s)
    with EVERY sample >= 1.25 m; any altitude dip or telemetry timeout resets the stabilization timer.
  - Monitors heartbeat/position freshness and OFFBOARD+ARMED state during every flight phase; aborts safely
    (sends HOLD if still armed) and exits non-zero on any anomaly.
  - Verifies `AUTO / LOITER (HOLD)` via a NEW HEARTBEAT received strictly AFTER the HOLD request was sent.

Install dependency:
    pip install pymavlink

Usage:
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540 --airframe iris
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540 --hover-thrust 0.4939
"""

from __future__ import annotations

import argparse
import math
import os
import time
from typing import List, Optional, Tuple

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

CLIMB_TARGET_ALT_M       = 1.25
CLIMB_HOLD_S             = 0.80
CLIMB_MIN_STABLE_SAMPLES = 5
POS_FRESH_TIMEOUT_S      = 0.50
HB_FRESH_TIMEOUT_S       = 1.50

# This standalone script also runs without heavenjo installed. Tests compare
# every preset to the Rust thrust mapper, including non-quadratic motors.
DEMO_CEILING_M = 2.5  # local NED altitude for this 1.5 m demonstration

AIRFRAME_FALLBACK_HOVER = {
    "x500": 0.531068,
    "iris": 0.493852,
    "px4vision": 0.528306,
    "typhoon_h480": 0.192230,
    "qav250": 0.302358,
}


def decode_px4_mode(custom_mode: int) -> Tuple[int, int]:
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


def request_hold_mode(conn) -> None:
    conn.mav.command_long_send(
        conn.target_system, conn.target_component,
        mavlink2.MAV_CMD_DO_SET_MODE, 0,
        MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_MAIN_AUTO, PX4_SUB_LOITER, 0, 0, 0, 0,
    )


def abort_safely(conn, state: dict, reason: str) -> None:
    """Safely abort mission: command HOLD if still armed, close link, and exit non-zero."""
    if state.get("armed", False):
        try:
            request_hold_mode(conn)
            time.sleep(0.05)
        except Exception:
            pass
    try:
        conn.close()
    except Exception:
        pass
    raise SystemExit(f"[pymavlink] ABORT: {reason}")


def _matches_target(msg, target_sys: int, target_comp: int, check_comp: bool = True) -> bool:
    if msg.get_srcSystem() != target_sys:
        return False
    if check_comp and target_comp > 0 and msg.get_srcComponent() != target_comp:
        return False
    return True


def _is_strictly_newer_u32(ts: int, prev: Optional[int]) -> bool:
    if prev is None:
        return True
    delta = (ts - prev) & 0xFFFFFFFF
    return 0 < delta < 0x80000000


def _is_strictly_newer_u64(ts: int, prev: Optional[int]) -> bool:
    if prev is None:
        return True
    return ts > prev


def check_altitude(conn, state: dict, altitude: float) -> None:
    # Check every fresh sample, including transient peaks within one receive batch.
    if not math.isfinite(altitude) or altitude > DEMO_CEILING_M:
        abort_safely(conn, state, f"Altitude {altitude:.2f} m outside demo limit {DEMO_CEILING_M:.2f} m.")


def drain_state(conn, state: dict) -> List[Tuple[str, float, float, float]]:
    """Drain bounded MAVLink batch strictly from target (sys, comp).

    Returns distinct `(stream, alt_m, recv_t, veh_t_s)` samples where `veh_t_s` is the
    unwrapped monotonic vehicle measurement timestamp in seconds for that stream.
    """
    # Bound per-tick drain count: PX4 SITL Onboard streams >500 msgs/s, so an unbounded
    # `while True` loop would starve the control loop and never send ARM/setpoints!
    now = time.monotonic()
    target_sys = state["target_sys"]
    target_comp = state["target_comp"]
    new_samples: List[Tuple[str, float, float, float]] = []
    for _ in range(60):
        msg = conn.recv_match(blocking=False)
        if msg is None:
            break
        mtype = msg.get_type()
        if mtype == "HEARTBEAT":
            if not _matches_target(msg, target_sys, target_comp, check_comp=True):
                continue
            state["armed"] = bool(int(msg.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED)
            state["main_mode"], state["sub_mode"] = decode_px4_mode(msg.custom_mode)
            state["hb_seq"] += 1
            state["last_hb_t"] = now
        elif mtype == "LOCAL_POSITION_NED":
            if not _matches_target(msg, target_sys, target_comp, check_comp=True):
                continue
            boot_ms = int(getattr(msg, "time_boot_ms", 0)) & 0xFFFFFFFF
            prev_ms = state["last_lpn_boot_ms"]
            if not _is_strictly_newer_u32(boot_ms, prev_ms):
                continue
            if prev_ms is None:
                state["lpn_unwrapped_ms"] = boot_ms
            else:
                state["lpn_unwrapped_ms"] += (boot_ms - prev_ms) & 0xFFFFFFFF
            state["last_lpn_boot_ms"] = boot_ms
            veh_t_s = state["lpn_unwrapped_ms"] * 1e-3
            pos = (float(msg.x), float(msg.y), float(msg.z))
            check_altitude(conn, state, -pos[2])
            state["pos"] = pos
            state["pos_seq"] += 1
            state["last_pos_t"] = now
            new_samples.append(("LPN", -pos[2], now, veh_t_s))
        elif mtype == "ODOMETRY":
            if not _matches_target(msg, target_sys, target_comp, check_comp=True):
                continue
            t_usec = int(getattr(msg, "time_usec", 0))
            if not _is_strictly_newer_u64(t_usec, state["last_odom_usec"]):
                continue
            state["last_odom_usec"] = t_usec
            veh_t_s = t_usec * 1e-6
            pos = (float(msg.x), float(msg.y), float(msg.z))
            check_altitude(conn, state, -pos[2])
            state["pos"] = pos
            state["pos_seq"] += 1
            state["last_pos_t"] = now
            new_samples.append(("ODOM", -pos[2], now, veh_t_s))
        elif mtype == "STATUSTEXT":
            if _matches_target(msg, target_sys, target_comp, check_comp=True):
                print(f"[PX4] {msg.text}", flush=True)
    return new_samples


def verify_active_flight(conn, state: dict, phase: str) -> None:
    """Enforce continuous ARMED + OFFBOARD + fresh HEARTBEAT + fresh position during flight."""
    now = time.monotonic()
    if not state["armed"]:
        abort_safely(conn, state, f"{phase}: vehicle disarmed unexpectedly.")
    if state["main_mode"] != PX4_MAIN_OFFBOARD:
        abort_safely(
            conn,
            state,
            f"{phase}: vehicle exited OFFBOARD unexpectedly "
            f"(main_mode={state['main_mode']}, sub_mode={state['sub_mode']}).",
        )
    hb_age = now - state["last_hb_t"]
    if hb_age > HB_FRESH_TIMEOUT_S:
        abort_safely(conn, state, f"{phase}: HEARTBEAT telemetry timed out ({hb_age:.2f}s > {HB_FRESH_TIMEOUT_S:.2f}s).")
    pos_age = now - state["last_pos_t"]
    if pos_age > POS_FRESH_TIMEOUT_S:
        abort_safely(conn, state, f"{phase}: position telemetry timed out ({pos_age:.2f}s > {POS_FRESH_TIMEOUT_S:.2f}s).")


def query_px4_param(conn, target_sys: int, target_comp: int, name: str, timeout_s: float = 1.5) -> Optional[float]:
    """Query a float parameter from PX4 / Virtual PX4 via standard MAVLink PARAM_REQUEST_READ."""
    deadline = time.monotonic() + timeout_s
    last_tx = 0.0
    while time.monotonic() < deadline:
        if time.monotonic() - last_tx >= 0.4:
            last_tx = time.monotonic()
            conn.mav.param_request_read_send(
                target_sys, target_comp, name.encode("ascii"), -1
            )
        for _ in range(50):
            msg = conn.recv_match(blocking=False)
            if msg is None:
                break
            if msg.get_type() == "PARAM_VALUE" and _matches_target(msg, target_sys, target_comp, check_comp=True):
                raw = msg.param_id
                pid = raw.split(b"\x00", 1)[0].decode("ascii", errors="ignore").strip() if isinstance(raw, bytes) else str(raw).rstrip("\x00").strip()
                if pid == name:
                    return float(msg.param_value)
        time.sleep(0.02)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="HeavenJo pure-pymavlink offboard demo")
    parser.add_argument("--url", default="udpin:0.0.0.0:14540", help="MAVLink endpoint (UDP or serial)")
    parser.add_argument("--airframe", help="Simulation fallback if MPC_THR_HOVER is unavailable: " +
                        ", ".join(AIRFRAME_FALLBACK_HOVER))
    parser.add_argument("--hover-thrust", type=float, default=None, help="Explicit normalized CTBR hover thrust override [0.1..0.9]")
    parser.add_argument("--target-system", type=int, default=0, help="Expected MAVLink target system ID (0 = auto from first vehicle heartbeat)")
    args = parser.parse_args()

    print(f"[pymavlink] Connecting to {args.url} ...", flush=True)
    conn = mavutil.mavlink_connection(args.url, source_system=255)

    # Wait specifically for a vehicle autopilot heartbeat (ignoring GCS heartbeats)
    hb = None
    hb_deadline = time.monotonic() + 15.0
    while time.monotonic() < hb_deadline:
        msg = conn.recv_match(type="HEARTBEAT", blocking=True, timeout=0.5)
        if msg is None:
            continue
        if msg.type == mavlink2.MAV_TYPE_GCS or msg.autopilot == mavlink2.MAV_AUTOPILOT_INVALID:
            continue
        if args.target_system > 0 and msg.get_srcSystem() != args.target_system:
            continue
        hb = msg
        conn.target_system = msg.get_srcSystem()
        conn.target_component = msg.get_srcComponent()
        break
    if hb is None:
        conn.close()
        raise SystemExit("Timed out waiting for PX4 vehicle heartbeat on " + args.url)

    target_sys = int(conn.target_system)
    target_comp = int(conn.target_component)
    print(f"[pymavlink] Connected to sys={target_sys} comp={target_comp}", flush=True)

    # Resolve calibrated normalized hover thrust for CTBR
    if args.hover_thrust is not None:
        if not 0.1 <= args.hover_thrust <= 0.9:
            conn.close()
            raise SystemExit("Invalid --hover-thrust, expected a value in [0.1, 0.9].")
        hover_thrust = args.hover_thrust
        hover_src = "CLI --hover-thrust"
    else:
        queried = query_px4_param(conn, target_sys, target_comp, "MPC_THR_HOVER", timeout_s=1.5)
        if queried is not None and 0.1 < queried < 0.9:
            hover_thrust = queried
            hover_src = "MAVLink MPC_THR_HOVER"
        else:
            model = (args.airframe or "").strip().lower()
            if model not in AIRFRAME_FALLBACK_HOVER:
                conn.close()
                raise SystemExit("No usable MPC_THR_HOVER or known --airframe. Aborting before arming.")
            hover_thrust = AIRFRAME_FALLBACK_HOVER[model]
            hover_src = f"preset({model})"
    print(f"[pymavlink] Calibrated CTBR hover thrust = {hover_thrust:.4f} (source: {hover_src})", flush=True)

    t0 = time.monotonic()
    m_init, s_init = decode_px4_mode(hb.custom_mode)
    state = {
        "target_sys": target_sys,
        "target_comp": target_comp,
        "armed": bool(int(hb.base_mode) & MAV_MODE_FLAG_SAFETY_ARMED),
        "main_mode": m_init,
        "sub_mode": s_init,
        "pos": (0.0, 0.0, 0.0),
        "pos_seq": 0,
        "hb_seq": 1,
        "last_pos_t": 0.0,
        "last_hb_t": t0,
        "last_lpn_boot_ms": None,
        "lpn_unwrapped_ms": 0,
        "last_odom_usec": None,
    }

    # Capture current local XY so takeoff lifts straight up from spawn position
    for _ in range(20):
        drain_state(conn, state)
        x0, y0, _ = state["pos"]
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        time.sleep(0.03)
    if state["pos_seq"] == 0 or (time.monotonic() - state["last_pos_t"]) > POS_FRESH_TIMEOUT_S:
        abort_safely(conn, state, "No fresh LOCAL_POSITION_NED / ODOMETRY telemetry received from target vehicle.")
    x0, y0, _ = state["pos"]

    # 1. Switch to OFFBOARD & ARM — require BOTH armed==True AND main_mode==OFFBOARD on fresh heartbeat!
    print(f"[pymavlink] Requesting OFFBOARD + ARM (target=[{x0:.2f}, {y0:.2f}, -1.50] m) ...", flush=True)
    arm_deadline = time.monotonic() + 10.0
    last_req = 0.0
    while time.monotonic() < arm_deadline and not (state["armed"] and state["main_mode"] == PX4_MAIN_OFFBOARD):
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        if time.monotonic() - last_req >= 0.5:
            last_req = time.monotonic()
            if state["main_mode"] != PX4_MAIN_OFFBOARD:
                conn.mav.command_long_send(
                    target_sys, target_comp,
                    mavlink2.MAV_CMD_DO_SET_MODE, 0,
                    MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, PX4_MAIN_OFFBOARD, 0, 0, 0, 0, 0,
                )
            if not state["armed"]:
                conn.mav.command_long_send(
                    target_sys, target_comp,
                    mavlink2.MAV_CMD_COMPONENT_ARM_DISARM, 0,
                    1.0, 0.0, 0, 0, 0, 0, 0,
                )
        drain_state(conn, state)
        time.sleep(0.025)

    if not (state["armed"] and state["main_mode"] == PX4_MAIN_OFFBOARD):
        abort_safely(
            conn,
            state,
            f"Failed to enter OFFBOARD + ARMED within 10s "
            f"(armed={state['armed']}, main_mode={state['main_mode']}, sub_mode={state['sub_mode']}).",
        )
    if (time.monotonic() - state["last_hb_t"]) > HB_FRESH_TIMEOUT_S:
        abort_safely(conn, state, "HEARTBEAT became stale before climb started.")

    # 2. Climb to 1.5m and verify continuous fresh distinct altitude samples >= 1.25m spanning
    #    >= 0.8s in BOTH receiver time AND vehicle measurement time (per stream, no cross-clock mixing)!
    print("[pymavlink] ARMED in OFFBOARD! Climbing to 1.5m ...", flush=True)
    climb_deadline = time.monotonic() + 8.0
    stream_win: dict[str, dict[str, float | int]] = {}
    climb_ok = False
    pos_seq_at_climb_start = state["pos_seq"]

    while time.monotonic() < climb_deadline:
        send_pos(conn, t0, x0, y0, -1.5, 0.0)
        new_samples = drain_state(conn, state)
        now = time.monotonic()

        # Continuously verify vehicle stayed ARMED + OFFBOARD + fresh heartbeat
        if not state["armed"] or state["main_mode"] != PX4_MAIN_OFFBOARD:
            abort_safely(
                conn,
                state,
                f"Climb interrupted: lost ARMED/OFFBOARD state "
                f"(armed={state['armed']}, main_mode={state['main_mode']}, sub_mode={state['sub_mode']}).",
            )
        if (now - state["last_hb_t"]) > HB_FRESH_TIMEOUT_S:
            abort_safely(conn, state, "Climb interrupted: HEARTBEAT timed out.")

        # If position telemetry went stale, immediately reset all stabilization windows!
        if (now - state["last_pos_t"]) > POS_FRESH_TIMEOUT_S:
            if stream_win:
                print("[pymavlink] Position telemetry stale during climb; resetting stability timer.", flush=True)
                stream_win.clear()
        else:
            # Inspect EVERY distinct newly arrived altitude sample so dips, silences, or delayed-burst
            # vehicle timestamps cannot slip through
            for stream_name, alt_sample, sample_recv_t, sample_veh_t in new_samples:
                if alt_sample >= CLIMB_TARGET_ALT_M:
                    was_empty = len(stream_win) == 0
                    w = stream_win.get(stream_name)
                    if w is None:
                        stream_win[stream_name] = {
                            "first_recv_t": sample_recv_t,
                            "last_recv_t": sample_recv_t,
                            "first_veh_t": sample_veh_t,
                            "last_veh_t": sample_veh_t,
                            "count": 1,
                        }
                        if was_empty:
                            print(f"[pymavlink] Reached altitude {alt_sample:.2f}m, stabilizing ...", flush=True)
                    else:
                        recv_gap = sample_recv_t - float(w["last_recv_t"])
                        veh_gap = sample_veh_t - float(w["last_veh_t"])
                        if recv_gap > POS_FRESH_TIMEOUT_S or veh_gap > POS_FRESH_TIMEOUT_S:
                            # Discontinuity in receiver or vehicle measurement time resets this stream's window
                            stream_win[stream_name] = {
                                "first_recv_t": sample_recv_t,
                                "last_recv_t": sample_recv_t,
                                "first_veh_t": sample_veh_t,
                                "last_veh_t": sample_veh_t,
                                "count": 1,
                            }
                        else:
                            w["last_recv_t"] = sample_recv_t
                            w["last_veh_t"] = sample_veh_t
                            w["count"] = int(w["count"]) + 1
                else:
                    if stream_win:
                        print(
                            f"[pymavlink] Altitude dipped to {alt_sample:.2f}m (< {CLIMB_TARGET_ALT_M:.2f}m); "
                            f"resetting stability timer.",
                            flush=True,
                        )
                        stream_win.clear()

            # Stabilization passes ONLY when a single consistent stream has >= CLIMB_MIN_STABLE_SAMPLES
            # spanning >= CLIMB_HOLD_S in BOTH receiver time AND vehicle measurement time
            for w in stream_win.values():
                recv_span = float(w["last_recv_t"]) - float(w["first_recv_t"])
                veh_span = float(w["last_veh_t"]) - float(w["first_veh_t"])
                if (
                    int(w["count"]) >= CLIMB_MIN_STABLE_SAMPLES
                    and recv_span >= CLIMB_HOLD_S
                    and veh_span >= CLIMB_HOLD_S
                ):
                    climb_ok = True
                    break
            if climb_ok:
                break

        time.sleep(0.025)

    if not climb_ok:
        max_samples = max((int(w["count"]) for w in stream_win.values()), default=0)
        max_veh_span = max((float(w["last_veh_t"]) - float(w["first_veh_t"]) for w in stream_win.values()), default=0.0)
        abort_safely(
            conn,
            state,
            f"Did not achieve continuous stable >= {CLIMB_TARGET_ALT_M:.2f}m takeoff altitude within 8s "
            f"(alt={-state['pos'][2]:.2f}m, new_pos_updates={state['pos_seq'] - pos_seq_at_climb_start}, "
            f"stable_samples={max_samples}, vehicle_span={max_veh_span:.3f}s).",
        )

    # 3. Position waypoint forward (+1.8m North)
    tx = x0 + 1.8
    print(f"[pymavlink] Flying POSITION -> [{tx:.2f}, {y0:.2f}, -1.50] m ...", flush=True)
    for _ in range(120):
        send_pos(conn, t0, tx, y0, -1.5, 0.0)
        drain_state(conn, state)
        verify_active_flight(conn, state, "POSITION")
        time.sleep(0.025)

    # 4. Velocity lateral + yaw rate
    print("[pymavlink] Flying VELOCITY [0.0, 0.8, 0.0] m/s ...", flush=True)
    for _ in range(70):
        send_vel(conn, t0, 0.0, 0.8, 0.0, yaw_rate=0.25)
        drain_state(conn, state)
        verify_active_flight(conn, state, "VELOCITY")
        time.sleep(0.025)

    # 5. Brief CTBR using auto-calibrated hover thrust + gentle roll rate
    print(f"[pymavlink] Testing CTBR (thrust={hover_thrust:.4f}, roll_rate=+0.15 rad/s) ...", flush=True)
    for _ in range(25):
        send_ctbr(conn, t0, hover_thrust, 0.15, 0.0, 0.0)
        drain_state(conn, state)
        verify_active_flight(conn, state, "CTBR")
        time.sleep(0.025)

    # 6. Switch to HOLD mode and wait for a NEW HEARTBEAT received strictly AFTER the request
    hb_seq_before_hold = state["hb_seq"]
    pos_seq_before_hold = state["pos_seq"]
    hold_deadline = time.monotonic() + 3.0
    last_hold_req = 0.0
    hold_ok = False
    while time.monotonic() < hold_deadline:
        if time.monotonic() - last_hold_req >= 0.4:
            last_hold_req = time.monotonic()
            request_hold_mode(conn)
        drain_state(conn, state)
        if (
            state["hb_seq"] > hb_seq_before_hold
            and state["pos_seq"] > pos_seq_before_hold
            and time.monotonic() - state["last_pos_t"] <= POS_FRESH_TIMEOUT_S
            and -state["pos"][2] >= CLIMB_TARGET_ALT_M
            and state["armed"]
            and state["main_mode"] == PX4_MAIN_AUTO
            and state["sub_mode"] == PX4_SUB_LOITER
        ):
            hold_ok = True
            break
        time.sleep(0.025)

    conn.close()
    if not hold_ok:
        raise SystemExit(
            f"[pymavlink] Failed: armed HOLD and fresh in-range position not confirmed within 3s "
            f"(hb_delta={state['hb_seq'] - hb_seq_before_hold}, "
            f"main_mode={state['main_mode']}, sub_mode={state['sub_mode']})."
        )
    print(f"[pymavlink] Confirmed HOLD at pos={tuple(round(v, 2) for v in state['pos'])}. Done!", flush=True)


if __name__ == "__main__":
    main()
