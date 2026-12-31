"""Comprehensive integration & flight tests for HeavenJo's 5 official PX4 airframes and 4 scenes.

Covers:
  1. Distinct verified physical/controller specs & N-rotor control allocation (4-rotor & 6-rotor hex).
  2. Gymnasium `check_env` & `HeavenJoVecEnv` `(N, num_rotors)` parity for all 5 airframes.
  3. All 20 aircraft x scene pairs (`5 airframes x 4 scenes`): reset, active flight, RGB/depth rendering,
     real obstacle collision detection, and `goal_marker` override/reset synchronization.
  4. End-to-end Virtual PX4 MAVLink closed-loop flights (`02_mavlink_offboard_demo.py`) for all 5 airframes.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from heavenjo import (
    BUILTIN_AIRFRAMES,
    BUILTIN_DRONE_XMLS,
    BUILTIN_SCENES,
    GRAVITY,
    ControlMode,
    HeavenJoEnv,
    HeavenJoVecEnv,
    PX4ControlAllocator,
    get_airframe_spec,
)
from heavenjo._rust_core import rust_core

REPO_ROOT = Path(__file__).resolve().parents[1]
DEMO_SCRIPT = REPO_ROOT / "examples" / "02_mavlink_offboard_demo.py"

ALL_AIRFRAMES = ["x500", "iris", "px4vision", "typhoon_h480", "qav250"]
ALL_SCENES = [
    "slalom_tilted_gap",
    "courtyard_pillars",
    "warehouse_logistics",
    "industrial_park",
]

# Known physical obstacle centers in NED [N, E, D] and expected geom name prefix per scene
SCENE_OBSTACLES = {
    "slalom_tilted_gap": (np.array([4.0, -0.55, -1.5]), "geom_pole_1"),
    "courtyard_pillars": (np.array([4.0, -0.55, -1.5]), "geom_pillar_1"),
    "warehouse_logistics": (np.array([9.8, -1.20, -0.70]), "aisle_cargo_1"),
    "industrial_park": (np.array([6.6, 8.40, -3.0]), "silo_1"),
}

# Expected default goal positions in NED [N, E, D] from each scene XML's <body name="goal_marker">
SCENE_DEFAULT_GOALS = {
    "slalom_tilted_gap": np.array([14.5, 0.0, -1.65]),
    "courtyard_pillars": np.array([13.5, 0.0, -1.60]),
    "warehouse_logistics": np.array([24.5, 0.0, -2.20]),
    "industrial_park": np.array([28.0, 0.0, -3.00]),
}


def _free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_builtin_airframes_distinct_specs_and_n_rotor_allocator():
    rs_list = list(rust_core.list_builtin_airframes())
    assert len(rs_list) >= 5
    for af in ALL_AIRFRAMES:
        assert af in rs_list
        assert af in BUILTIN_AIRFRAMES
        assert af in BUILTIN_DRONE_XMLS
        assert BUILTIN_DRONE_XMLS[af].exists()

    specs = {af: get_airframe_spec(af) for af in ALL_AIRFRAMES}
    # Every official airframe must have a unique PX4 airframe ID & genuinely distinct dynamics
    px4_ids = {s.px4_airframe_id for s in specs.values()}
    assert len(px4_ids) == len(ALL_AIRFRAMES)
    masses = [s.mass for s in specs.values()]
    assert len({round(m, 3) for m in masses}) == len(ALL_AIRFRAMES)

    # Verify 6-rotor Hexarotor topology on Typhoon H480 & 4-rotor on quadrotors
    assert specs["typhoon_h480"].num_rotors == 6
    for quad_af in ["x500", "iris", "px4vision", "qav250"]:
        assert specs[quad_af].num_rotors == 4

    # Verify Moore-Penrose control allocator works for every rotor count (4 & 6)
    for af, spec in specs.items():
        alloc = PX4ControlAllocator(spec)
        u_hov = alloc.allocate(np.zeros(3), spec.hover_thrust_norm)
        assert u_hov.shape == (spec.num_rotors,)
        assert np.allclose(u_hov, spec.hover_thrust_norm, atol=1e-6), f"{af} hover allocation mismatch"

        # Roll right (+torque_x) must decrease thrust on +Y_FRD (right) rotors and increase on -Y_FRD (left)
        u_roll = alloc.allocate(np.array([0.2, 0.0, 0.0]), spec.hover_thrust_norm)
        for i, r in enumerate(spec.rotors):
            if r.pos_frd[1] > 0.05:
                assert u_roll[i] < u_hov[i], f"{af} rotor {i} (+Y right) should decrease on +roll"
            elif r.pos_frd[1] < -0.05:
                assert u_roll[i] > u_hov[i], f"{af} rotor {i} (-Y left) should increase on +roll"


@pytest.mark.parametrize("airframe", ALL_AIRFRAMES)
def test_gym_check_env_and_vec_env_for_every_airframe(airframe: str):
    env = HeavenJoEnv(
        airframe=airframe,
        control_mode=ControlMode.CTBR,
        use_mujoco=False,
        obs_mode="both",
    )
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=42)
    n_rot = env.spec_cfg.num_rotors
    assert obs["motor_omega"].shape == (n_rot,)
    env.close()

    # Vectorized CPU-parallel batch engine (including 6-rotor motor buffer for typhoon_h480)
    vec = HeavenJoVecEnv(num_envs=8, airframe=airframe, control_mode=ControlMode.CTBR, seed=7)
    st0 = vec.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    assert st0.motor_omega.shape == (8, n_rot)
    act = np.tile([GRAVITY, 0.0, 0.0, 0.0], (8, 1))
    for _ in range(25):
        res = vec.step_batch(act)
    assert res.motor_omega.shape == (8, n_rot)
    assert np.max(np.abs(res.ground_truth[:, 2] - (-1.5))) < 1e-4

    # Direct N-rotor motor mode in VecEnv
    u_hov = vec.spec_cfg.hover_motor_cmd
    act_m = np.full((8, n_rot), u_hov, dtype=np.float64)
    res_m = vec.step_batch(act_m, mode=ControlMode.MOTOR)
    assert np.max(np.abs(res_m.ground_truth[:, 2] - (-1.5))) < 1e-4


@pytest.mark.parametrize("scene", ALL_SCENES)
@pytest.mark.parametrize("airframe", ALL_AIRFRAMES)
def test_all_20_aircraft_scene_pairs_reset_flight_vision_collision_goal(scene: str, airframe: str):
    assert scene in BUILTIN_SCENES and BUILTIN_SCENES[scene].exists()
    env = HeavenJoEnv(
        airframe=airframe,
        scene=scene,
        control_mode=ControlMode.VELOCITY,
        use_mujoco=True,
        render_rgb=True,
        render_depth=True,
        rgb_size=(96, 128),
        depth_size=(48, 64),
    )
    try:
        # 1. Clean reset at usable default start pose
        obs, info = env.reset(seed=11)
        assert info["collided"] is False, f"Unexpected start collision in {airframe}/{scene}: {info['hits']}"
        assert obs["rgb"].shape == (96, 128, 3) and obs["rgb"].dtype == np.uint8
        assert float(obs["rgb"].std()) > 3.0, f"Degenerate RGB in {airframe}/{scene}"
        assert obs["depth"].shape == (48, 64) and obs["depth"].dtype == np.float32
        assert np.all(np.isfinite(obs["depth"]))
        assert float(obs["depth"].max() - obs["depth"].min()) > 0.25, f"Flat depth in {airframe}/{scene}"

        # 2. Goal sync: scene default, custom override, and plain reset restoration
        exp_goal = SCENE_DEFAULT_GOALS[scene]
        assert np.allclose(env.goal_ned, exp_goal, atol=1e-4)
        assert np.allclose(env.backend.get_goal_pos_ned(), exp_goal, atol=1e-4)

        custom_goal = np.array([5.0, 1.0, -2.0], dtype=np.float64)
        env.reset(options={"goal_pos_ned": custom_goal})
        assert np.allclose(env.backend.get_goal_pos_ned(), custom_goal, atol=1e-4)

        obs, info = env.reset(seed=11)
        assert np.allclose(env.backend.get_goal_pos_ned(), exp_goal, atol=1e-4)

        # 3. Active forward flight along usable corridor (0.8s = 40 control steps)
        start_x = float(info["ground_truth_state"][0])
        fwd_action = np.array([1.5, 0.0, 0.0, 0.0], dtype=np.float32)
        for _ in range(40):
            obs, _, terminated, _, info = env.step(fwd_action)
            assert not info["collided"], f"Unexpected corridor collision in {airframe}/{scene}: {info['hits']}"
            assert not terminated, f"Unexpected early termination in {airframe}/{scene}"
        end_pos = info["ground_truth_state"][:3]
        assert end_pos[0] > start_x + 0.20, f"{airframe}/{scene} failed to fly forward: {start_x} -> {end_pos[0]}"
        assert abs(end_pos[2] - (-1.5)) < 0.35, f"{airframe}/{scene} altitude drift too large: {end_pos[2]}"
        assert np.all(np.isfinite(obs["depth"])) and float(obs["rgb"].std()) > 3.0

        # 4. Real obstacle collision detection at known scene obstacle
        obs_pos, expected_name = SCENE_OBSTACLES[scene]
        _, col_info = env.reset(options={"start_pos_ned": obs_pos})
        assert col_info["collided"] is True, f"Missed collision at {obs_pos} in {airframe}/{scene}"
        assert any(expected_name in h for h in col_info["hits"]), (
            f"Expected {expected_name} hit in {airframe}/{scene}, got {col_info['hits']}"
        )
    finally:
        env.close()


@pytest.mark.parametrize("airframe", ALL_AIRFRAMES)
def test_virtual_mavlink_closed_loop_flight_every_airframe(airframe: str):
    client_port = _free_udp_port()
    server_port = _free_udp_port()
    sim = rust_core.RustSoftPx4MavSim(
        airframe=airframe,
        client_port=client_port,
        server_port=server_port,
    )
    sim.start()
    stop_ev = threading.Event()
    stats = {"max_alt": 0.0, "max_x": 0.0, "active_motors": 0, "motor_len": 0, "crashed": False}

    def run_sim():
        dt_phys = 0.004
        t_prev = time.perf_counter()
        accum = 0.0
        while not stop_ev.is_set():
            now = time.perf_counter()
            accum = min(accum + (now - t_prev), 0.04)
            t_prev = now
            while accum >= dt_phys:
                sim.tick(dt_phys)
                accum -= dt_phys
            snap = sim.snapshot()
            alt = -float(snap["pos_ned"][2])
            if alt > stats["max_alt"]:
                stats["max_alt"] = alt
            if float(snap["pos_ned"][0]) > stats["max_x"]:
                stats["max_x"] = float(snap["pos_ned"][0])
            mc = snap["motor_cmd"]
            stats["motor_len"] = len(mc)
            active = sum(1 for v in mc if v > 0.05)
            if active > stats["active_motors"]:
                stats["active_motors"] = active
            if snap["crashed"]:
                stats["crashed"] = True
            time.sleep(0.002)

    th = threading.Thread(target=run_sim, daemon=True)
    th.start()
    try:
        proc = subprocess.run(
            [sys.executable, str(DEMO_SCRIPT), "--url", f"udpin:0.0.0.0:{client_port}"],
            capture_output=True,
            text=True,
            timeout=40,
        )
    finally:
        stop_ev.set()
        th.join(timeout=3.0)
        sim.stop()

    expected_rotors = get_airframe_spec(airframe).num_rotors
    assert proc.returncode == 0, f"MAVLink demo failed for {airframe}:\n{proc.stdout}\n{proc.stderr}"
    assert stats["motor_len"] == expected_rotors
    assert stats["active_motors"] == expected_rotors, f"{airframe} active motors {stats['active_motors']}/{expected_rotors}"
    assert 1.25 <= stats["max_alt"] <= 2.5, f"{airframe} max alt out of range: {stats['max_alt']}"
    assert stats["max_x"] >= 0.80, f"{airframe} failed forward waypoint: max_x={stats['max_x']}"
    assert stats["crashed"] is False


def test_standalone_hover_presets_match_core():
    import runpy

    presets = runpy.run_path(str(DEMO_SCRIPT))["AIRFRAME_FALLBACK_HOVER"]
    assert set(presets) == set(ALL_AIRFRAMES)
    for name, thrust in presets.items():
        assert thrust == pytest.approx(get_airframe_spec(name).hover_thrust_norm, abs=5e-7)


@pytest.mark.parametrize("airframe", ALL_AIRFRAMES)
def test_hil_active_channels(airframe):
    from heavenjo.core.quad_6dof import Quad6DoF
    from heavenjo.mavlink.px4_hil_bridge import PX4HILBridge, PX4HILConfig
    from pymavlink.dialects.v20 import common as mav

    state = Quad6DoF(airframe).reset()
    n = len(state.motor_omega)
    bridge = PX4HILBridge()
    assert bridge.last_motor_cmd.shape == (4,)
    u, armed, ok = bridge.exchange_step(state)
    assert not armed and not ok and u.shape == bridge.last_motor_cmd.shape == (n,)

    serial = PX4HILBridge(PX4HILConfig(transport="serial", num_rotors=n))
    assert serial.exchange_step(state)[0].shape == (n,)
    encoder = mav.MAVLink(None)
    values = np.arange(16) / 16
    packet = encoder.hil_actuator_controls_encode(1000, values.tolist(), 128, 0).pack(encoder)

    class Loopback:
        in_waiting = len(packet)

        def write(self, payload):
            assert payload

        def read(self, size):
            return packet

        def close(self):
            pass

    serial._serial = Loopback()
    serial._mav = mav.MAVLink(None)
    u, armed, ok = serial.exchange_step(state)
    assert armed and ok
    np.testing.assert_array_equal(u, values[:n])
    np.testing.assert_array_equal(serial.last_motor_cmd, u)
    serial.stop()
    assert not serial.last_armed and not serial.last_motor_cmd.any()


@pytest.mark.parametrize("airframe", ALL_AIRFRAMES)
def test_industrial_lamp_clearance(airframe):
    env = HeavenJoEnv(airframe=airframe, scene="industrial_park", use_mujoco=True)
    try:
        _, hit = env.reset(options={"start_pos_ned": [4, -2.8, -6.1]})
        assert "lightarm_1" in hit["hits"]
        _, clear = env.reset(options={"start_pos_ned": [4, -2.8, -5.5]})
        assert not clear["collided"]
    finally:
        env.close()
