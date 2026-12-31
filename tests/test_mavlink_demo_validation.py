"""Comprehensive closed-loop & adversarial validation for examples/02_mavlink_offboard_demo.py.

Baseline scenarios, supplemented below by timing, thrust and altitude checks.
  1. Armed but refuses OFFBOARD -> must fail non-zero
  2. Enters OFFBOARD+ARMED but stays stuck on ground (0, 0, 0) -> must fail non-zero
  3. Flies normally but never confirms HOLD -> must fail non-zero
  4. Never sends LOCAL_POSITION_NED / ODOMETRY -> must fail non-zero
  5. Single valid altitude reading (>= 1.25 m) followed by position telemetry freeze -> must fail non-zero
  6. Brief altitude spike >= 1.25 m, dips back to ground, spikes briefly again -> must fail non-zero
  7. Exits OFFBOARD and disarms mid-takeoff -> must abort immediately & fail non-zero
  8. Spoofed HEARTBEAT / position from a different MAVLink system ID (sys=99) -> must be ignored
  9. Healthy nominal flight (fresh telemetry, continuous climb >= 1.25 m, fresh post-request HOLD) -> must exit 0
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

os.environ.setdefault("MAVLINK20", "1")
from pymavlink.dialects.v20 import common as mavlink2  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = REPO_ROOT / "examples" / "02_mavlink_offboard_demo.py"

PX4_MAIN_AUTO = 4
PX4_MAIN_OFFBOARD = 6
PX4_SUB_LOITER = 3
FLAG_CUSTOM = 1
FLAG_ARMED = 128


def _encode_cmode(main_m: int, sub_m: int = 0) -> int:
    return ((main_m & 0xFF) << 16) | ((sub_m & 0xFF) << 24)


def _free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class MockVehicle:
    """Configurable mock MAVLink v2 vehicle for deterministic adversarial testing."""

    def __init__(self, client_port: int, scenario: str):
        self.client_addr = ("127.0.0.1", client_port)
        self.scenario = scenario
        self.mav = mavlink2.MAVLink(None, srcSystem=1, srcComponent=1)
        self.mav.robust_parsing = True
        self.spoof_mav = mavlink2.MAVLink(None, srcSystem=99, srcComponent=1)
        self.wrong_comp_mav = mavlink2.MAVLink(None, srcSystem=1, srcComponent=42)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.setblocking(False)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

        self.armed = scenario == "armed_no_offboard"
        self.main_mode = PX4_MAIN_AUTO
        self.sub_mode = PX4_SUB_LOITER
        self.offboard_entered_t: float | None = None
        self.hold_requested_t: float | None = None
        self.setpoints_after_abort = 0
        self.aborted_t: float | None = None
        self.single_spike_sent = False
        self.dup_boot_ms: int | None = None
        self.short_drop_sent = False
        self.delayed_high_count = 0
        self.delayed_base_boot_ms: int | None = None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.sock.close()

    def _send(self, msg, mav_obj=None) -> None:
        m = self.mav if mav_obj is None else mav_obj
        try:
            self.sock.sendto(msg.pack(m), self.client_addr)
        except OSError:
            pass

    def _run(self) -> None:
        t0 = time.monotonic()
        last_hb = 0.0
        last_pos = 0.0
        while not self._stop.is_set():
            now = time.monotonic()
            # Drain incoming client commands
            for _ in range(32):
                try:
                    data, addr = self.sock.recvfrom(4096)
                    self.client_addr = addr
                except BlockingIOError:
                    break
                except OSError:
                    break
                for msg in self.mav.parse_buffer(data) or []:
                    mt = msg.get_type()
                    if mt == "PARAM_REQUEST_READ" and self.scenario != "missing_param":
                        pv = self.mav.param_value_encode(
                            b"MPC_THR_HOVER", 0.728744, mavlink2.MAV_PARAM_TYPE_REAL32, 1, 0
                        )
                        self._send(pv)
                    elif mt == "COMMAND_LONG":
                        cmd = int(msg.command)
                        if cmd == mavlink2.MAV_CMD_COMPONENT_ARM_DISARM:
                            if self.scenario != "armed_no_offboard":
                                self.armed = float(msg.param1) > 0.5
                        elif cmd == mavlink2.MAV_CMD_DO_SET_MODE:
                            req_main = int(round(msg.param2))
                            req_sub = int(round(msg.param3))
                            if req_main == PX4_MAIN_OFFBOARD:
                                if self.scenario != "armed_no_offboard":
                                    self.main_mode = PX4_MAIN_OFFBOARD
                                    self.sub_mode = 0
                                    if self.offboard_entered_t is None:
                                        self.offboard_entered_t = now
                            elif req_main == PX4_MAIN_AUTO and req_sub == PX4_SUB_LOITER:
                                self.hold_requested_t = now
                                if self.scenario != "hold_unconfirmed":
                                    self.main_mode = PX4_MAIN_AUTO
                                    self.sub_mode = PX4_SUB_LOITER
                    elif mt in ("SET_POSITION_TARGET_LOCAL_NED", "SET_ATTITUDE_TARGET"):
                        if self.aborted_t is not None and (now - self.aborted_t) > 0.6:
                            self.setpoints_after_abort += 1

            # Scenario 7: Exit OFFBOARD & disarm 0.5s after entering OFFBOARD
            if (
                self.scenario == "disarm_mid_takeoff"
                and self.offboard_entered_t is not None
                and self.aborted_t is None
                and (now - self.offboard_entered_t) >= 0.5
            ):
                self.armed = False
                self.main_mode = PX4_MAIN_AUTO
                self.sub_mode = PX4_SUB_LOITER
                self.aborted_t = now

            # HEARTBEAT at 5 Hz
            if now - last_hb >= 0.2:
                last_hb = now
                bm = FLAG_CUSTOM | (FLAG_ARMED if self.armed else 0)
                hb = self.mav.heartbeat_encode(
                    getattr(self,"kind",mavlink2.MAV_TYPE_QUADROTOR),
                    mavlink2.MAV_AUTOPILOT_PX4,
                    bm,
                    _encode_cmode(self.main_mode, self.sub_mode),
                    mavlink2.MAV_STATE_ACTIVE if self.armed else mavlink2.MAV_STATE_STANDBY,
                )
                self._send(hb)

                # Scenario 8: Spoofed system 99 constantly claims ARMED+OFFBOARD+z=-1.5m while real sys=1 stays disarmed on ground!
                if self.scenario == "spoofed_other_sys":
                    fake_hb = self.spoof_mav.heartbeat_encode(
                        getattr(self,"kind",mavlink2.MAV_TYPE_QUADROTOR),
                        mavlink2.MAV_AUTOPILOT_PX4,
                        FLAG_CUSTOM | FLAG_ARMED,
                        _encode_cmode(PX4_MAIN_OFFBOARD, 0),
                        mavlink2.MAV_STATE_ACTIVE,
                    )
                    self._send(fake_hb, self.spoof_mav)
                    fake_pos = self.spoof_mav.local_position_ned_encode(
                        int((now - t0) * 1000), 0.0, 0.0, -1.6, 0.0, 0.0, 0.0
                    )
                    self._send(fake_pos, self.spoof_mav)

            # Position telemetry at 25 Hz (subject to scenario faults)
            if now - last_pos >= 0.04 and self.scenario != "no_position_telem":
                last_pos = now
                t_ms = int((now - t0) * 1000) & 0xFFFFFFFF
                send_this = True
                z = 0.0
                if self.offboard_entered_t is not None:
                    dt_off = now - self.offboard_entered_t
                    if self.scenario in ("nominal_pass", "hold_unconfirmed", "missing_param"):
                        z = -min(1.5, dt_off * 2.5)
                    elif self.scenario == "gross_overshoot":
                        z = -10.17
                    elif self.scenario == "hold_overshoot":
                        z = -1.5 if self.hold_requested_t is None else -10.17
                    elif self.scenario == "stuck_on_ground":
                        z = 0.0
                    elif self.scenario == "single_alt_then_freeze":
                        if not self.single_spike_sent and dt_off >= 0.25:
                            z = -1.55
                            self.single_spike_sent = True
                        elif self.single_spike_sent:
                            send_this = False  # Stop ALL position updates after one good reading!
                        else:
                            z = 0.0
                    elif self.scenario == "dip_to_ground_and_spike":
                        # Oscillate: brief 0.3s spike to 1.5m, then 0.5s back on ground (never holds 0.8s continuously!)
                        phase = dt_off % 0.85
                        z = -1.55 if phase < 0.30 else -0.05
                    elif self.scenario == "disarm_mid_takeoff":
                        z = -min(1.4, dt_off * 3.0) if self.armed else 0.0
                    elif self.scenario == "spoofed_other_sys":
                        # Real sys=1 stays on ground; only spoofed sys=99 pretends to climb
                        z = 0.0
                    elif self.scenario == "short_044s_silence_then_drop_005m":
                        # Reach >=1.25m, send qualifying samples for 0.44s, go silent until 0.87s, then drop to 0.05m
                        if dt_off < 0.10:
                            z = 0.0
                        elif dt_off <= 0.54:  # 0.44s window of >=1.25m samples (>=5 distinct samples at 25Hz)
                            z = -1.55
                        elif dt_off < 0.97:  # 0.43s silence (< 0.50s stale timeout, spans past 0.80s wall clock!)
                            send_this = False
                        else:  # At 0.87s after first good sample, drop to 0.05m
                            z = -0.05
                    elif self.scenario == "duplicate_time_boot_ms":
                        # Climb above 1.25m, then replay identical time_boot_ms forever
                        if dt_off < 0.15:
                            z = 0.0
                        else:
                            z = -1.55
                            if self.dup_boot_ms is None:
                                self.dup_boot_ms = t_ms
                            t_ms = self.dup_boot_ms
                    elif self.scenario == "wrong_component_42":
                        # Real (sys=1, comp=1) stays on ground while rogue (sys=1, comp=42) reports z=-1.60m!
                        z = 0.0
                        rogue_lp = self.wrong_comp_mav.local_position_ned_encode(t_ms, 0.0, 0.0, -1.60, 0.0, 0.0, 0.0)
                        self._send(rogue_lp, self.wrong_comp_mav)
                    elif self.scenario == "delayed_136ms_vehicle_time_drop_005m":
                        # Deliver 35 distinct high samples spanning only 136ms of vehicle time_boot_ms (4ms step)
                        # spread across >0.8s of receiver wall time, then drop to 0.05m!
                        if dt_off < 0.10:
                            z = 0.0
                        elif self.delayed_high_count < 35:
                            if self.delayed_base_boot_ms is None:
                                self.delayed_base_boot_ms = t_ms
                            t_ms = (self.delayed_base_boot_ms + self.delayed_high_count * 4) & 0xFFFFFFFF
                            z = -1.55
                            self.delayed_high_count += 1
                        else:
                            t_ms = (self.delayed_base_boot_ms + self.delayed_high_count * 4 + 40) & 0xFFFFFFFF
                            self.delayed_high_count += 1
                            z = -0.05
                    elif self.scenario == "vehicle_time_jump_gap":
                        # Continuous 25Hz receiver cadence (>0.85s wall time) with an 860ms vehicle-time jump
                        # between sample 4 (+40ms) and sample 5 (+900ms), then 150ms of vehicle time before
                        # dropping to 0.05m: total vehicle span is 1.05s, but continuous span is only 0.15s!
                        if dt_off < 0.10:
                            z = 0.0
                        elif self.delayed_high_count < 5:
                            if self.delayed_base_boot_ms is None:
                                self.delayed_base_boot_ms = t_ms
                            t_ms = (self.delayed_base_boot_ms + self.delayed_high_count * 10) & 0xFFFFFFFF
                            z = -1.55
                            self.delayed_high_count += 1
                        elif self.delayed_high_count < 21:
                            t_ms = (self.delayed_base_boot_ms + 900 + (self.delayed_high_count - 5) * 10) & 0xFFFFFFFF
                            z = -1.55
                            self.delayed_high_count += 1
                        else:
                            t_ms = (self.delayed_base_boot_ms + 1100 + (self.delayed_high_count - 21) * 40) & 0xFFFFFFFF
                            self.delayed_high_count += 1
                            z = -0.05

                if send_this:
                    lp = self.mav.local_position_ned_encode(t_ms, 0.0, 0.0, z, 0.0, 0.0, 0.0)
                    self._send(lp)

            time.sleep(0.01)


def _run_demo_against_mock(scenario: str, timeout_s: float = 25.0) -> tuple[int, str, MockVehicle]:
    port = _free_udp_port()
    mock = MockVehicle(port, scenario)
    mock.start()
    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(DEMO_SCRIPT), "--url", f"udpin:127.0.0.1:{port}", "--target-system", "1"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return proc.returncode, out, mock
    finally:
        mock.stop()


@pytest.mark.parametrize("airframe", ["x500", "iris", "px4vision", "typhoon_h480", "qav250"])
def test_demo_uses_explicit_preset_when_parameter_times_out(airframe):
    from heavenjo import get_airframe_spec

    port = _free_udp_port()
    mock = MockVehicle(port, "missing_param")
    mock.kind = 13 if airframe == "typhoon_h480" else 2
    mock.start()
    try:
        proc = subprocess.run(
            [sys.executable, str(DEMO_SCRIPT), "--url", f"udpin:127.0.0.1:{port}", "--airframe", airframe],
            capture_output=True, text=True, timeout=30,
        )
        expected = get_airframe_spec(airframe).hover_thrust_norm
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert f"{expected:.4f} (source: preset({airframe}))" in proc.stdout
        assert "Confirmed HOLD" in proc.stdout
    finally:
        mock.stop()


@pytest.mark.parametrize(
    "scenario",
    [
        "armed_no_offboard",
        "stuck_on_ground",
        "hold_unconfirmed",
        "no_position_telem",
        "single_alt_then_freeze",
        "dip_to_ground_and_spike",
        "disarm_mid_takeoff",
        "spoofed_other_sys",
        "short_044s_silence_then_drop_005m",
        "duplicate_time_boot_ms",
        "wrong_component_42",
        "delayed_136ms_vehicle_time_drop_005m",
        "vehicle_time_jump_gap",
    ],
)
def test_demo_rejects_adversarial_scenarios(scenario: str) -> None:
    rc, out, mock = _run_demo_against_mock(scenario)
    assert rc != 0, f"Scenario '{scenario}' falsely succeeded (rc=0)! Output:\n{out}"
    if scenario == "disarm_mid_takeoff":
        assert mock.setpoints_after_abort == 0, (
            f"Demo kept sending {mock.setpoints_after_abort} setpoints after vehicle disarmed/exited OFFBOARD!"
        )


def test_demo_passes_nominal_flight() -> None:
    rc, out, _ = _run_demo_against_mock("nominal_pass", timeout_s=30.0)
    assert rc == 0, f"Nominal flight scenario failed (rc={rc})! Output:\n{out}"
    assert "Confirmed HOLD" in out


def test_demo_passes_against_live_rust_virtual_px4() -> None:
    """Retain valid end-to-end simulation success against live Rust VirtualPX4Server."""
    import heavenjo_rs

    c_port = _free_udp_port()
    s_port = _free_udp_port()
    sim = heavenjo_rs.RustSoftPx4MavSim("x500", c_port, s_port)
    sim.start()
    sim.reset([1.0, 0.0, 0.0], False, False)

    stop_evt = threading.Event()

    def sim_loop() -> None:
        # Pace true 1.0x real-time (250 Hz) via wall-clock accumulator (Windows sleep granularity is ~15.6ms)
        t_prev = time.perf_counter()
        accum = 0.0
        while not stop_evt.is_set():
            now = time.perf_counter()
            accum = min(accum + (now - t_prev), 0.04)
            t_prev = now
            while accum >= 0.004:
                sim.tick(0.004)
                accum -= 0.004
            time.sleep(0.002)

    th = threading.Thread(target=sim_loop, daemon=True)
    th.start()
    try:
        proc = subprocess.run(
            [sys.executable, "-u", str(DEMO_SCRIPT), "--url", f"udpin:127.0.0.1:{c_port}"],
            capture_output=True,
            text=True,
            timeout=30.0,
        )
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        assert proc.returncode == 0, f"Live Rust VirtualPX4 demo failed (rc={proc.returncode}):\n{out}"
        assert "Confirmed HOLD" in out
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
        sim.stop()


@pytest.mark.parametrize("scenario", ["gross_overshoot", "hold_overshoot"])
def test_demo_rejects_overshoot(scenario):
    rc, out, _ = _run_demo_against_mock(scenario)
    assert rc != 0 and "outside demo limit" in out and "Confirmed HOLD" not in out, out


@pytest.mark.parametrize("args", [[], ["--airframe", "unknown"]])
def test_missing_hover_without_preset_never_arms(args):
    port = _free_udp_port()
    mock = MockVehicle(port, "missing_param")
    mock.start()
    try:
        proc = subprocess.run(
            [sys.executable, str(DEMO_SCRIPT), "--url", f"udpin:127.0.0.1:{port}", *args],
            capture_output=True, text=True, timeout=10,
        )
        assert proc.returncode != 0 and "before arming" in proc.stderr
        assert not mock.armed and mock.offboard_entered_t is None
    finally:
        mock.stop()
