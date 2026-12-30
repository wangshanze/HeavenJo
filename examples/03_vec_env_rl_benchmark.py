"""HeavenJo Mode A Research Example: Unified Rust-Core RL & World-Model Vectorized Training Loop.

Demonstrates:
  1. Single-env Gymnasium API (`HeavenJoEnv`) running directly on Rust Core (Headless Mode A).
  2. Multi-threaded CPU vectorized environment (`HeavenJoVecEnv`, Rayon CPU parallel — NOT GPU):
     - Pre-allocated C-contiguous NumPy buffers (`step_batch_into`, GIL released).
     - Strict separation of Ground Truth State `(N, 13)` vs Sensor Observations `(N, 13)` + IMU `(N, 6)`.
     - Per-environment Domain Randomization (mass, inertia, motor k_f/tau, drag, wind, delays)
       with `expose_randomized_params_to_controller=False` (realistic Sim-to-Real mismatch).
     - Independent partial reset (`reset_indices`) without disturbing sibling environments.
     - Optional PyTorch Tensor export (`res.as_torch()`).

Usage:
    python examples/03_vec_env_rl_benchmark.py
"""

from __future__ import annotations

import time

import numpy as np

from heavenjo import (
    GRAVITY,
    DomainRandConfig,
    HeavenJoEnv,
    HeavenJoVecEnv,
    SensorNoiseConfig,
)


def demo_single_gymnasium() -> None:
    print("=== 1. Single-Env Gymnasium API (Mode A, Rust Core Headless) ===")
    env = HeavenJoEnv(
        airframe="x500",
        control_mode="ctbr",
        physics_hz=250,
        control_hz=50,
        obs_mode="both",
    )
    obs, info = env.reset()
    action = np.array([GRAVITY, 0.0, 0.0, 0.0], dtype=np.float32)

    n_steps = 500
    t0 = time.perf_counter()
    for _ in range(n_steps):
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            obs, info = env.reset()
    dt = time.perf_counter() - t0
    print(
        f"  {n_steps} Gymnasium steps ({n_steps * env.substeps} RK4 substeps) in {dt*1000:.2f} ms "
        f"-> {n_steps/dt:,.0f} env steps/s ({(n_steps*env.control_dt)/dt:,.1f}x RT)"
    )
    print(f"  Final GT z={info['ground_truth_state'][2]:.4f} m, obs keys={list(obs.keys())}\n")
    env.close()


def demo_vectorized_batch(num_envs: int = 1024, n_calls: int = 100) -> None:
    print(f"=== 2. Vectorized CPU-Parallel VecEnv ({num_envs} envs, Mode A, Domain Randomization) ===")
    scfg = SensorNoiseConfig(enabled=True, clip_imu=True, pos_noise_std=0.01, accel_noise_std=0.03)
    drcfg = DomainRandConfig(
        enabled=True,
        mass_scale_range=(0.88, 1.12),
        motor_constant_scale_range=(0.92, 1.08),
        motor_tau_scale_range=(0.85, 1.15),
        wind_ned_min=(-1.5, -1.5, -0.3),
        wind_ned_max=(1.5, 1.5, 0.3),
        action_delay_steps_range=(0, 1),
        obs_delay_steps_range=(0, 1),
        expose_randomized_params_to_controller=False,
    )
    vec = HeavenJoVecEnv(
        num_envs=num_envs,
        airframe="x500",
        control_mode="ctbr",
        physics_hz=250,
        control_hz=50,
        sensor_cfg=scfg,
        domain_rand=drcfg,
        seed=42,
    )
    vec.reset_all(pos_ned=[0.0, 0.0, -1.5], hover_init=True)
    actions = np.ascontiguousarray(np.tile([GRAVITY, 0.0, 0.0, 0.0], (num_envs, 1)), dtype=np.float64)

    # Warmup
    for _ in range(10):
        vec.step_batch(actions)

    t0 = time.perf_counter()
    for _ in range(n_calls):
        res = vec.step_batch(actions)
        crashed_idx = np.flatnonzero(res.crashed)
        if crashed_idx.size > 0:
            vec.reset_indices(crashed_idx)
    dt = time.perf_counter() - t0

    env_steps = num_envs * n_calls
    phys_steps = env_steps * vec.substeps
    print(f"  Rayon CPU threads : {vec.cpu_threads} (CPU multi-threading, NOT GPU)")
    print(f"  Physics Steps/s   : {phys_steps / dt:,.0f}")
    print(f"  Env Steps/s       : {env_steps / dt:,.0f}")
    print(f"  Batch Calls/s     : {n_calls / dt:,.1f} ({dt / n_calls * 1000:.3f} ms/batch)")
    print(f"  Aggregate RTF     : {phys_steps / dt / 250.0:,.0f}x real-time")
    print(
        f"  GT vs Sensor |dz| : mean={np.mean(np.abs(res.ground_truth[:, 2] - res.observations[:, 2])):.4f} m"
    )

    try:
        tensors = res.as_torch(device="cpu")
        print(f"  PyTorch export OK : ground_truth={tuple(tensors['ground_truth'].shape)}, dtype={tensors['ground_truth'].dtype}")
    except ImportError:
        print("  (PyTorch not installed; skipping optional `res.as_torch()` demo)")


if __name__ == "__main__":
    demo_single_gymnasium()
    demo_vectorized_batch()
