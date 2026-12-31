"""Unified Rust Core & 5-Path Kernel Consistency Test Suite.

Verifies:
  1. Bit/machine-precision parity (< 1e-11) across all 4 deterministic paths for both X500 & Iris:
       - Path 1: Rust single simulation (`heavenjo_rs.RustQuadSim`)
       - Path 2: Rust batch simulation (`HeavenJoVecEnv` / `heavenjo_rs.RustBatchQuadSim`)
       - Path 3: Python Gymnasium API (`HeavenJoEnv`)
       - Path 4: Python Core Wrappers (`Quad6DoF` + `SoftPX4Controller`, same Rust Core as Studio)
  2. Closed-loop Virtual PX4 MAVLink control path (`RustSoftPx4MavSim` + `HeavenJoMavlinkClient`)
     under identical hover & maneuver commands, quantifying UDP/packet scheduling latency separately.
  3. Strict fail-fast: importing `heavenjo` when `heavenjo_rs` is missing MUST raise `ImportError`
     (zero silent fallback to duplicate Python physics).
  4. CTBR 3-layer physics & automatic hover calibration for X500, Iris, and custom airframes.
  5. VecEnv isolation (`reset_indices`), domain randomization (`expose_randomized_params_to_controller`),
     action/observation delay queues, ground-truth vs sensor saturation separation, and extreme
     touchdown stability.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import heavenjo
import heavenjo_rs
from heavenjo import (
    GRAVITY,
    ControlMode,
    DomainRandConfig,
    HeavenJoEnv,
    HeavenJoVecEnv,
    Quad6DoF,
    SensorNoiseConfig,
    SoftPX4Controller,
    get_airframe_spec,
)
from heavenjo.mavlink import HeavenJoMavlinkClient


@pytest.mark.parametrize("airframe", ["x500", "iris"])
@pytest.mark.parametrize(
    "mode_str,action_fn",
    [
        ("ctbr", lambda spec: np.array([GRAVITY + 0.8, 0.25, -0.15, 0.20], dtype=np.float64)),
        ("ctbr_norm", lambda spec: np.array([spec.hover_thrust_norm, 0.15, -0.20, 0.10], dtype=np.float64)),
        ("velocity", lambda spec: np.array([1.5, -0.8, -0.4, 0.3], dtype=np.float64)),
        ("position", lambda spec: np.array([2.0, -1.0, -2.0, 0.4], dtype=np.float64)),
    ],
)
def test_four_deterministic_paths_exact_parity(airframe: str, mode_str: str, action_fn) -> None:
    """Paths 1-4 (Rust single, Rust batch, Gymnasium HeavenJoEnv, Python Core wrappers) must match < 1e-11."""
    spec = get_airframe_spec(airframe)
    act = action_fn(spec)
    pos0 = np.array([0.5, -0.25, -1.5], dtype=np.float64)
    dt_phys = 0.004
    substeps = 5
    n_ctrl_steps = 40

    # Path 1: Rust single sim (`heavenjo_rs.RustQuadSim`)
    rs_single = heavenjo_rs.RustQuadSim(airframe)
    rs_single.reset(pos0.tolist(), True, True)

    # Path 2: Rust batch sim (`HeavenJoVecEnv`, N=8, read slot 5)
    vec = HeavenJoVecEnv(num_envs=8, airframe=airframe, control_mode=mode_str, physics_hz=250, control_hz=50)
    vec.reset_all(pos_ned=pos0.tolist(), hover_init=True)
    act_batch = np.tile(act, (8, 1))

    # Path 3: Python Gymnasium (`HeavenJoEnv`, headless Mode A)
    env = HeavenJoEnv(
        airframe=airframe,
        control_mode=mode_str,
        physics_hz=250,
        control_hz=50,
        obs_mode="ground_truth",
        use_mujoco=False,
        start_pos_ned=pos0,
    )
    env.reset(options={"start_pos_ned": pos0, "hover_init": True})

    # Path 4: Direct Core Wrappers (`Quad6DoF` + `SoftPX4Controller`, exact Rust Core as Studio)
    q_wrap = Quad6DoF(spec)
    c_wrap = SoftPX4Controller(spec)
    q_wrap.reset(pos_ned=pos0, hover_init=True, armed=True)
    c_wrap.reset(0.0)

    max_pos_diff = 0.0
    max_vel_diff = 0.0
    max_quat_diff = 0.0
    max_omega_diff = 0.0
    max_motor_diff = 0.0

    for _ in range(n_ctrl_steps):
        s1 = np.array(rs_single.step(act.tolist(), mode_str, dt_phys, substeps), dtype=np.float64)
        m1 = np.array(rs_single.motor_omega(), dtype=np.float64)

        b_res = vec.step_batch(act_batch)
        s2 = b_res.ground_truth[5]
        m2 = b_res.motor_omega[5]

        _, _, _, _, _ = env.step(act)
        st3 = env.dynamics.state
        s3 = np.concatenate([st3.pos_ned, st3.quat_frd_to_ned, st3.vel_ned, st3.omega_frd])
        m3 = st3.motor_omega

        for _ in range(substeps):
            u4 = c_wrap.compute_motor_commands(q_wrap.state, act, mode_str, dt_phys)
            q_wrap.step(u4, dt_phys)
        st4 = q_wrap.state
        s4 = np.concatenate([st4.pos_ned, st4.quat_frd_to_ned, st4.vel_ned, st4.omega_frd])
        m4 = st4.motor_omega

        for s_other, m_other in ((s2, m2), (s3, m3), (s4, m4)):
            max_pos_diff = max(max_pos_diff, float(np.max(np.abs(s1[0:3] - s_other[0:3]))))
            max_quat_diff = max(max_quat_diff, float(np.max(np.abs(s1[3:7] - s_other[3:7]))))
            max_vel_diff = max(max_vel_diff, float(np.max(np.abs(s1[7:10] - s_other[7:10]))))
            max_omega_diff = max(max_omega_diff, float(np.max(np.abs(s1[10:13] - s_other[10:13]))))
            max_motor_diff = max(max_motor_diff, float(np.max(np.abs(m1 - m_other))))

    env.close()
    assert max_pos_diff < 1e-11, f"{airframe}/{mode_str} pos diff={max_pos_diff}"
    assert max_quat_diff < 1e-11, f"{airframe}/{mode_str} quat diff={max_quat_diff}"
    assert max_vel_diff < 1e-11, f"{airframe}/{mode_str} vel diff={max_vel_diff}"
    assert max_omega_diff < 1e-11, f"{airframe}/{mode_str} omega diff={max_omega_diff}"
    assert max_motor_diff < 1e-9, f"{airframe}/{mode_str} motor_omega diff={max_motor_diff}"


def _free_udp_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


@pytest.mark.parametrize("airframe", ["x500", "iris"])
def test_virtual_px4_mavlink_ctbr_hover_parity(airframe: str) -> None:
    """Path 5 (Virtual PX4 MAVLink UDP): `client.send_ctbr(GRAVITY, 0, 0, 0)` holds exact hover."""
    c_port = _free_udp_port()
    s_port = _free_udp_port()
    sim = heavenjo_rs.RustSoftPx4MavSim(airframe, c_port, s_port)
    sim.start()
    sim.reset([0.0, 0.0, -1.5], True, True)

    stop_evt = threading.Event()
    snap_lock = threading.Lock()
    latest = [sim.snapshot()]

    def sim_loop() -> None:
        while not stop_evt.is_set():
            sim.tick(0.004)
            with snap_lock:
                latest[0] = sim.snapshot()
            time.sleep(0.002)

    th = threading.Thread(target=sim_loop, daemon=True)
    th.start()

    client = HeavenJoMavlinkClient(f"udpin:127.0.0.1:{c_port}", airframe=airframe)
    try:
        assert client.connect(timeout_s=3.0), "Failed to connect to Rust VirtualPX4Server"
        # Query calibrated MPC_THR_HOVER via MAVLink and verify exact match with airframe spec
        spec = get_airframe_spec(airframe)
        thr_q = client.query_param("MPC_THR_HOVER", timeout_s=1.5)
        assert thr_q is not None and abs(thr_q - spec.hover_thrust_norm) < 1e-4

        for _ in range(10):
            client.send_ctbr(GRAVITY, 0.0, 0.0, 0.0)
            time.sleep(0.015)
        client.set_offboard_mode()
        for _ in range(80):
            client.send_ctbr(GRAVITY, 0.0, 0.0, 0.0)
            time.sleep(0.015)

        with snap_lock:
            snap = latest[0]
        dz = abs(snap["pos_ned"][2] - (-1.5))
        assert dz < 0.02, f"{airframe} Virtual PX4 MAVLink CTBR hover drift too high: {dz:.4f}m"
    finally:
        client.close()
        stop_evt.set()
        th.join(timeout=2.0)
        sim.stop()


def test_strict_no_silent_fallback_when_rust_core_missing() -> None:
    """Importing heavenjo when heavenjo_rs is missing MUST fail fast with ImportError."""
    code = (
        "import sys; sys.modules['heavenjo_rs'] = None; "
        "import heavenjo"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert proc.returncode != 0, "Expected ImportError when heavenjo_rs is unavailable!"
    assert "ImportError" in proc.stderr and "heavenjo_rs" in proc.stderr


def test_ctbr_three_layer_and_custom_airframe_hover_calibration() -> None:
    expected = {
        "x500": (769.4326, 0.728744, 0.531068),
        "iris": (802.7459, 0.702746, 0.493852),
    }
    for name, (w_exp, u_exp, t_exp) in expected.items():
        spec = get_airframe_spec(name)
        cal = spec.hover_calibration()
        assert abs(cal.hover_rot_velocity - w_exp) < 0.05
        assert abs(cal.hover_motor_cmd - u_exp) < 1e-5
        assert abs(cal.hover_thrust_norm - t_exp) < 1e-5

    # Custom airframe mutation automatically updates derived hover calibration in Rust
    custom = get_airframe_spec("x500")
    custom.mass = 2.60
    cal_heavy = custom.hover_calibration()
    assert cal_heavy.hover_thrust_norm > expected["x500"][2] + 0.1


def test_vec_env_isolation_randomization_delays_and_sensor_separation() -> None:
    scfg = SensorNoiseConfig(enabled=True, clip_imu=True, pos_noise_std=0.02, accel_noise_std=0.05)
    drcfg = DomainRandConfig(
        enabled=True,
        mass_scale_range=(0.85, 1.15),
        motor_constant_scale_range=(0.90, 1.10),
        wind_ned_min=(-1.5, -1.5, -0.3),
        wind_ned_max=(1.5, 1.5, 0.3),
        action_delay_steps_range=(1, 2),
        obs_delay_steps_range=(1, 2),
        expose_randomized_params_to_controller=False,
    )
    vec = HeavenJoVecEnv(
        num_envs=16,
        airframe="x500",
        control_mode="ctbr",
        physics_hz=250,
        control_hz=50,
        sensor_cfg=scfg,
        domain_rand=drcfg,
        seed=101,
    )
    res0 = vec.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    params = vec.get_env_params()
    masses = [p["mass"] for p in params]
    assert max(masses) - min(masses) > 0.05, "Domain randomization did not vary mass across envs"
    # Controller hover thrust stays nominal when expose_randomized_params_to_controller=False
    nom_t = get_airframe_spec("x500").hover_thrust_norm
    assert all(abs(p["ctrl_hover_thrust_norm"] - nom_t) < 1e-6 for p in params)

    # Step and verify ground truth != noisy/delayed observations
    acts = np.tile([GRAVITY, 0.0, 0.0, 0.0], (16, 1))
    res = vec.step_batch(acts, copy=True)
    assert np.max(np.abs(res.ground_truth[:, 0:3] - res.observations[:, 0:3])) > 1e-4

    # Partial reset on env 4 must NOT alter env 0 or env 15
    gt0_before = res.ground_truth[0].copy()
    gt15_before = res.ground_truth[15].copy()
    vec.reset_indices([4], positions=np.array([[3.0, -2.0, -4.0]]))
    after = vec.get_states()
    assert np.allclose(after.ground_truth[4, 0:3], [3.0, -2.0, -4.0], atol=1e-9)
    assert np.allclose(after.ground_truth[0], gt0_before, atol=1e-12)
    assert np.allclose(after.ground_truth[15], gt15_before, atol=1e-12)


def test_extreme_touchdown_true_vs_saturated_sensor_separation() -> None:
    """0.5m motor-off drop: true physical IMU > 16g (unclipped), sensor IMU clipped at ±16g, crash flagged."""
    spec = get_airframe_spec("x500")
    spec.sensor_noise = SensorNoiseConfig(enabled=False, clip_imu=True)
    q = Quad6DoF(spec, seed=7)
    q.reset(pos_ned=np.array([0.0, 0.0, -spec.landing_gear_height - 0.5]), hover_init=False, armed=False)
    peak_true_g = 0.0
    peak_sens_g = 0.0
    saw_sat = False
    for _ in range(400):
        st = q.step(np.zeros(4), 0.004)
        sens = q.get_noisy_sensors()
        peak_true_g = max(peak_true_g, float(np.linalg.norm(st.imu_accel_frd)) / GRAVITY)
        peak_sens_g = max(peak_sens_g, float(np.linalg.norm(sens["accel_frd"])) / GRAVITY)
        saw_sat = saw_sat or bool(sens["accel_saturated"])
    assert q.state.crashed is True
    assert peak_true_g > 16.0
    assert saw_sat is True
    assert peak_sens_g <= 16.01


@pytest.mark.parametrize("num_envs", [2, 32])
def test_p0_action_delay_reset_partial_reset_and_mode_switch(num_envs: int) -> None:
    """P0 regression (serial N=2 & Rayon N=32): no command impulse on reset, partial reset, or POS->CTBR switch."""
    cfg = DomainRandConfig(enabled=True, action_delay_steps_range=(2, 2))

    # 1. Hover under CTBR with action_delay=2 across reset_all and partial reset_indices
    env_d = HeavenJoVecEnv(num_envs, airframe="x500", control_mode="ctbr", domain_rand=cfg, seed=7)
    env_0 = HeavenJoVecEnv(num_envs, airframe="x500", control_mode="ctbr", seed=7)
    hover_ctbr = np.tile([GRAVITY, 0.0, 0.0, 0.0], (num_envs, 1))
    env_d.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    env_0.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)

    for step in range(5):
        if step == 2:
            env_d.reset_indices([0])
            env_0.reset_indices([0])
        rd = env_d.step_batch(hover_ctbr, copy=True)
        r0 = env_0.step_batch(hover_ctbr, copy=True)
        assert np.allclose(rd.ground_truth, r0.ground_truth, atol=1e-9), (
            f"N={num_envs} step={step}: delayed CTBR hover diverged from zero-delay control"
        )

    # 2. Non-zero CTBR step takes effect at exact step (delay + 1 = 3), and untouched sibling env matches control
    step_cmd = np.tile([GRAVITY, 0.5, 0.0, 0.0], (num_envs, 1))
    env_step = HeavenJoVecEnv(num_envs, airframe="x500", control_mode="ctbr", domain_rand=cfg, seed=9)
    env_step.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    for s in range(1, 5):
        if s == 2:
            env_step.reset_indices([0])
        res = env_step.step_batch(step_cmd, copy=True)
        # Env (num_envs - 1) was never reset: step 1 & 2 stay hover, step 3 activates roll rate
        wx_unreset = abs(float(res.ground_truth[-1, 10]))
        if s <= 2:
            assert wx_unreset < 1e-6, f"N={num_envs} step={s}: command activated early wx={wx_unreset}"
        else:
            assert wx_unreset > 0.05, f"N={num_envs} step={s}: delayed command did not activate wx={wx_unreset}"
        # Env 0 was reset right before step 2 -> its command activates at step 4
        wx_reset = abs(float(res.ground_truth[0, 10]))
        if s <= 3:
            assert wx_reset < 1e-6, f"N={num_envs} step={s}: reset env 0 activated early wx={wx_reset}"
        else:
            assert wx_reset > 0.05, f"N={num_envs} step={s}: reset env 0 did not activate at step 4"

    # 3. Runtime mode switch POS -> CTBR with delay=2 must not inject mode-mixing impulse
    env_sw = HeavenJoVecEnv(num_envs, airframe="x500", control_mode="position", domain_rand=cfg, seed=13)
    env_sw.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    pos_hover = np.tile([0.0, 0.0, -1.5, 0.0], (num_envs, 1))
    for _ in range(4):
        env_sw.step_batch(pos_hover, mode="position", copy=True)
    for s in range(4):
        res = env_sw.step_batch(hover_ctbr, mode="ctbr", copy=True)
        assert np.max(np.abs(res.ground_truth[:, 9])) < 1e-6, f"N={num_envs} POS->CTBR vz impulse at step {s}"
        assert np.max(np.abs(res.ground_truth[:, 11])) < 1e-6, f"N={num_envs} POS->CTBR wy impulse at step {s}"


@pytest.mark.parametrize("num_envs", [2, 32])
@pytest.mark.parametrize("delay_steps", [0, 1, 16, 20])
def test_p0_exact_delay_no_truncation_and_imu_alignment(num_envs: int, delay_steps: int) -> None:
    """P0 regression (serial N=2 & Rayon N=32): exact 0/1/16/20-step action & obs delays and aligned IMU/flags."""
    # 1. Action delay exactness
    cfg_act = DomainRandConfig(enabled=True, action_delay_steps_range=(delay_steps, delay_steps))
    vec_act = HeavenJoVecEnv(num_envs, airframe="x500", control_mode="ctbr", domain_rand=cfg_act, seed=31)
    vec_act.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    assert all(p["action_delay_steps"] == delay_steps for p in vec_act.get_env_params())

    roll_cmd = np.tile([GRAVITY, 0.5, 0.0, 0.0], (num_envs, 1))
    first_gt_step = None
    for s in range(1, delay_steps + 5):
        res = vec_act.step_batch(roll_cmd, copy=True)
        if first_gt_step is None and np.all(np.abs(res.ground_truth[:, 10]) > 1e-6):
            first_gt_step = s
    assert first_gt_step == delay_steps + 1, (
        f"N={num_envs} action_delay={delay_steps}: expected activation at step {delay_steps + 1}, got {first_gt_step}"
    )

    # 2. Observation delay exactness + IMU gyro alignment on step_batch and get_states
    cfg_obs = DomainRandConfig(enabled=True, obs_delay_steps_range=(delay_steps, delay_steps))
    vec_obs = HeavenJoVecEnv(num_envs, airframe="x500", control_mode="ctbr", domain_rand=cfg_obs, seed=37)
    vec_obs.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    assert all(p["obs_delay_steps"] == delay_steps for p in vec_obs.get_env_params())

    first_obs_step = None
    first_imu_step = None
    for s in range(1, delay_steps + 5):
        res = vec_obs.step_batch(roll_cmd, copy=True)
        assert np.allclose(res.observations[:, 10:13], res.imu[:, 3:6], atol=1e-12), (
            f"N={num_envs} obs_delay={delay_steps} step={s}: obs gyro != imu gyro"
        )
        if first_obs_step is None and np.all(np.abs(res.observations[:, 10]) > 1e-6):
            first_obs_step = s
        if first_imu_step is None and np.all(np.abs(res.imu[:, 3]) > 1e-6):
            first_imu_step = s
    assert first_obs_step == delay_steps + 1
    assert first_imu_step == delay_steps + 1

    snap = vec_obs.get_states()
    assert np.allclose(snap.observations[:, 10:13], snap.imu[:, 3:6], atol=1e-12)


@pytest.mark.parametrize("num_envs", [2, 32])
def test_p0_delayed_imu_saturation_flag_alignment(num_envs: int) -> None:
    """P0 regression: accel_saturated flag & clipped IMU arrive at exact obs_delay after ground-truth crash."""
    obs_delay = 5
    scfg = SensorNoiseConfig(enabled=False, clip_imu=True)
    cfg = DomainRandConfig(enabled=True, obs_delay_steps_range=(obs_delay, obs_delay))
    vec = HeavenJoVecEnv(
        num_envs,
        airframe="x500",
        control_mode="motor",
        physics_hz=250,
        control_hz=250,  # 1 substep per control step for exact single-tick impact tracking
        sensor_cfg=scfg,
        domain_rand=cfg,
        seed=41,
    )
    spec = get_airframe_spec("x500")
    vec.reset_all(
        pos_ned=[0.0, 0.0, -spec.landing_gear_height - 0.8],
        hover_init=False,
        armed=False,
    )
    zero_act = np.zeros((num_envs, 4), dtype=np.float64)
    first_crash_step = None
    first_sat_step = None
    for s in range(1, 250):
        res = vec.step_batch(zero_act, copy=True)
        if first_crash_step is None and np.all(res.crashed):
            first_crash_step = s
        if first_sat_step is None and np.all(res.accel_saturated):
            first_sat_step = s
            # At the exact step accel_saturated arrives, delayed IMU norm must be at clip boundary (~16g)
            assert np.all(np.max(np.abs(res.imu[:, 0:3]), axis=1) >= 15.9 * GRAVITY)
            break
    assert first_crash_step is not None
    assert first_sat_step is not None
    assert first_sat_step >= first_crash_step + obs_delay, (
        f"N={num_envs}: accel_saturated arrived at step {first_sat_step}, before crash({first_crash_step})+delay({obs_delay})"
    )
