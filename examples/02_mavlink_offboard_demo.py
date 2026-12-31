"""HeavenJo Pure-pymavlink Offboard Demo (ZERO heavenjo import required!).

100% standard MAVLink v2 via `pymavlink` — identical code works unchanged against:
  1. HeavenJo Studio (MAV mode, Virtual PX4 UDP :14540)
  2. WSL2 / Linux PX4 SITL (UDP :14540)

This demonstration and its recovery thresholds are validated in simulation only.

Hover thrust for CTBR is automatically queried from the flight controller via standard
MAVLink `PARAM_REQUEST_READ("MPC_THR_HOVER")` (supporting registered simulation profiles),
and can be cross-checked via `--hover-thrust <float>` or `--airframe <model>`.

Closed-loop verification:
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
    python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540 --airframe iris --hover-thrust 0.706659
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import math
import os
import struct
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

def simulation_profiles():
    root = Path(__file__).resolve().parents[1] / "assets" / "airframes.json"
    models = {k: v["spec"] for k, v in json.loads(root.read_text("utf8")).items()} if root.exists() else {}
    local = Path(os.environ.get("HEAVENJO_REGISTRY", Path.home() / ".heavenjo" / "airframes"))
    for path in local.glob("*/profile.json"):
        if path.parent.name not in models and not path.parent.name.startswith("."):
            models[path.parent.name] = json.loads(path.read_text("utf8"))
    return models


def equilibrium(spec):
    speed = math.sqrt(9.80665 * spec["mass"] / (len(spec["rotors"]) * spec["motor_constant"]))
    idle = spec["idle_rot_velocity"]
    u = (speed - idle) / (spec.get("input_scaling") or (spec["max_rot_velocity"] - idle))
    return u * (1 + spec["thr_mdl_fac"] * (u - 1))


PROFILES = simulation_profiles()
AIRFRAME_FALLBACK_HOVER = {k: equilibrium(v) for k, v in PROFILES.items()}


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
    if state.get("armed", False) and state.get("main_mode") == PX4_MAIN_OFFBOARD:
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


def check_altitude(conn, state, altitude, vz):
    if not all(math.isfinite(v) for v in (*state["pos"], vz)):
        abort_safely(conn, state, "Invalid vertical telemetry.")
    if state.get("recovering"):
        return
    imminent = state.get("ctbr") and (abs(vz) > (.65 if state.get("exiting") else .32) or abs(altitude - 1.5) > .42)
    if altitude <= DEMO_CEILING_M and not imminent:
        return
    reason = f"Altitude {altitude:.2f} m or vz {vz:.2f} m/s outside demo limit."
    # Reacquire position control while OFFBOARD is still available. Never
    # re-arm or fight a pilot mode change. Require fresh samples before HOLD.
    if state["armed"] and state["main_mode"] == PX4_MAIN_OFFBOARD:
        state["recovering"] = True
        t0 = time.monotonic()
        x, y, _ = state["pos"]
        stable = None
        print(f"[pymavlink] Recovering: {reason}", flush=True)
        last_seq = state["pos_seq"]
        samples = 0
        while time.monotonic() - t0 < 9:
            drain_state(conn, state)
            now = time.monotonic()
            if (not state["armed"] or state["main_mode"] != PX4_MAIN_OFFBOARD or
                    now - state["last_hb_t"] > HB_FRESH_TIMEOUT_S or
                    now - state["last_pos_t"] > POS_FRESH_TIMEOUT_S):
                break
            # PX4 can latch the last rates/thrust while switching control layers.
            # Replace it immediately, then maintain a fixed position setpoint.
            if state.get("ctbr") and now - t0 < .1:
                brake = state["trim"] * max(.55, min(1.2, 1. + .21 * state["vz"]))
                conn.mav.set_attitude_target_send(
                    int((now - t0)*1000), state["target_sys"], state["target_comp"],
                    ATT_MASK_CTBR, [1., 0., 0., 0.], 0., 0., 0., min(.9, brake))
            else:
                send_pos(conn, t0, x, y, -1.5)
            if last_seq == state["pos_seq"]:
                time.sleep(.01)
                continue
            last_seq = state["pos_seq"]
            if abs(state["pos"][2] + 1.5) < .1 and abs(state["vz"]) < .12:
                stable = stable or now
                samples += 1
                if now - stable > .6 and samples >= 5:
                    print("[pymavlink] Recovery stabilized", flush=True)
                    break
            else:
                stable = None
                samples = 0
            time.sleep(.01)
    abort_safely(conn, state, reason)


def ground_heartbeat(conn):
    now = time.monotonic()
    if now - getattr(conn, "_demo_last_hb", 0) >= .5:
        conn.mav.heartbeat_send(mavlink2.MAV_TYPE_GCS, mavlink2.MAV_AUTOPILOT_INVALID, 0, 0, 4)
        conn._demo_last_hb = now


def drain_state(conn, state: dict) -> List[Tuple[str, float, float, float]]:
    """Drain bounded MAVLink batch strictly from target (sys, comp).

    Returns distinct `(stream, alt_m, recv_t, veh_t_s)` samples where `veh_t_s` is the
    unwrapped monotonic vehicle measurement timestamp in seconds for that stream.
    """
    ground_heartbeat(conn)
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
            state["pos"] = pos
            state["pos_seq"] += 1
            state["last_pos_t"] = now
            state["vz"] = float(msg.vz)
            check_altitude(conn, state, -pos[2], state["vz"])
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
            state["pos"] = pos
            state["pos_seq"] += 1
            state["last_pos_t"] = now
            state["vz"] = float(msg.vz)
            check_altitude(conn, state, -pos[2], state["vz"])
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
            ground_heartbeat(conn)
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
                    if msg.param_type == mavlink2.MAV_PARAM_TYPE_INT32:
                        return struct.unpack("<i", struct.pack("<f", msg.param_value))[0]
                    return float(msg.param_value)
        time.sleep(0.02)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="HeavenJo pure-pymavlink offboard demo")
    parser.add_argument("--url", default="udpin:0.0.0.0:14540", help="MAVLink endpoint (UDP or serial)")
    parser.add_argument("--airframe", help="Simulation profile for equilibrium and startup checks: " +
                        ", ".join(AIRFRAME_FALLBACK_HOVER))
    parser.add_argument("--hover-thrust", type=float, default=None, help="Cross-check calibrated normalized CTBR thrust [0.1..0.9]")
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

    ground_heartbeat(conn)
    # A PX4 startup hover estimate can differ substantially from the plant trim.
    model = (args.airframe or "").strip().lower()
    preset = AIRFRAME_FALLBACK_HOVER.get(model)
    queried = query_px4_param(conn, target_sys, target_comp, "MPC_THR_HOVER", timeout_s=1.5)
    def reject(reason):
        conn.close()
        raise SystemExit(reason + " Aborting before arming.")

    if model and preset is None:
        reject("Unknown simulation profile.")
    if not model and queried is not None:
        matches = [name for name, trim in AIRFRAME_FALLBACK_HOVER.items()
                   if abs(queried - trim) < .001 and len(PROFILES[name]["rotors"]) ==
                   {2: 4, 13: 6, 14: 8}.get(hb.type)]
        if len(matches) != 1:
            startup = query_px4_param(conn, target_sys, target_comp, "SYS_AUTOSTART", timeout_s=.8)
            matches = [k for k, v in PROFILES.items() if startup is not None and math.isfinite(startup)
                       and v["px4_airframe_id"].split("_")[0] == str(int(startup))]
        if len(matches) != 1:
            reject("Cannot identify a unique simulation profile. Specify --airframe.")
        model = matches[0]
        preset = AIRFRAME_FALLBACK_HOVER[model]
    if queried is not None and not 0.1 <= queried <= 0.9:
        reject("Invalid MPC_THR_HOVER.")
    if preset is not None:
        expected = PROFILES[model].get("firmware_hover") or preset
        if queried is not None and abs(queried - preset) > .001:
            # A firmware initial estimate is safe to recognize only with the matching startup ID.
            startup = query_px4_param(conn, target_sys, target_comp, "SYS_AUTOSTART", timeout_s=.8)
            if startup is None or not math.isfinite(startup) or str(int(startup)) != PROFILES[model]["px4_airframe_id"].split("_")[0]:
                reject("Unverified PX4 startup ID.")
        if queried is not None and min(abs(queried - preset), abs(queried - expected)) > .001:
            reject("MPC_THR_HOVER disagrees with profile.")
        if {2: 4, 13: 6, 14: 8}.get(hb.type) != len(PROFILES[model]["rotors"]):
            reject("Vehicle rotor type disagrees with profile.")
    hover_thrust = preset if preset is not None else queried
    if hover_thrust is None or not 0.1 <= hover_thrust <= 0.9:
        reject("No usable MPC_THR_HOVER or known --airframe.")
    hover_src = f"preset({model})" if preset is not None else "MAVLink MPC_THR_HOVER"
    if args.hover_thrust is not None:
        if not 0.1 <= args.hover_thrust <= 0.9 or abs(args.hover_thrust - hover_thrust) > .005:
            reject("Explicit thrust disagrees with calibrated hover.")
        hover_thrust = args.hover_thrust
        hover_src = "CLI --hover-thrust"

    print(f"[pymavlink] Calibrated CTBR hover thrust = {hover_thrust:.4f} (source: {hover_src})", flush=True)

    t0 = time.monotonic()
    m_init, s_init = decode_px4_mode(hb.custom_mode)
    state = {
        "trim": hover_thrust,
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
    climb_deadline = time.monotonic() + 10.0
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
            f"Did not achieve continuous stable >= {CLIMB_TARGET_ALT_M:.2f}m takeoff altitude within 10s "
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

    # Settle vertical motion before handing altitude control to rate setpoints.
    deadline = time.monotonic() + 4.
    while abs(state["vz"]) > .15 or abs(state["pos"][2] + 1.5) > .22:
        if time.monotonic() > deadline:
            abort_safely(conn, state, "Vertical motion did not settle before CTBR.")
        send_pos(conn, t0, state["pos"][0], state["pos"][1], -1.5)
        drain_state(conn, state)
        verify_active_flight(conn, state, "CTBR handoff")
        time.sleep(.02)

    # 5. Brief CTBR using auto-calibrated hover thrust + gentle roll rate
    print(f"[pymavlink] Testing CTBR (thrust={hover_thrust:.4f}, roll_rate=+0.15 rad/s) ...", flush=True)
    state["ctbr"] = True
    for _ in range(25):
        send_ctbr(conn, t0, hover_thrust, 0.15, 0.0, 0.0)
        drain_state(conn, state)
        verify_active_flight(conn, state, "CTBR")
        time.sleep(0.025)

    state["exiting"] = True
    # Observe delayed telemetry after leaving body-rate control.
    x, y, _ = state["pos"]
    for _ in range(20):
        send_pos(conn, t0, x, y, -1.5)
        drain_state(conn, state)
        verify_active_flight(conn, state, "CTBR exit")
        time.sleep(.02)
    state["ctbr"] = False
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
