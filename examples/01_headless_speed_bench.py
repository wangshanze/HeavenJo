"""HeavenJo Headless Speed Benchmark & Multi-Mode Smoke Demo."""

from __future__ import annotations

import time

import numpy as np

from heavenjo import ControlMode, HeavenJoEnv


def benchmark_headless(airframe: str = "x500", n_steps: int = 2000) -> None:
    env = HeavenJoEnv(
        airframe=airframe,
        scene="courtyard_pillars",
        control_mode=ControlMode.VELOCITY,
        use_mujoco=False,
        max_episode_steps=n_steps + 10,
    )
    env.reset()
    action = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)

    t0 = time.perf_counter()
    for _ in range(n_steps):
        env.step(action)
    dt = time.perf_counter() - t0
    sim_seconds = n_steps * env.control_dt
    print(
        f"[{airframe}] Pure Physics+SoftPX4: {n_steps} control steps ({n_steps * env.substeps} RK4 substeps) "
        f"in {dt:.3f}s -> {n_steps / dt:,.0f} ctrl-steps/s ({sim_seconds / dt:,.1f}x real-time)"
    )
    env.close()


if __name__ == "__main__":
    from heavenjo import BUILTIN_AIRFRAMES

    for af in BUILTIN_AIRFRAMES:
        benchmark_headless(af)
