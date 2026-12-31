"""High-Throughput CPU Multi-Threaded Vectorized RL & World-Model Environment (`HeavenJoVecEnv`).

Backed directly by Rust `heavenjo_rs.RustBatchQuadSim` (Rayon CPU multi-threading — NOT GPU):
  - Pre-allocated C-contiguous NumPy buffers with zero-allocation `step_batch_into()` and GIL release.
  - Strict separation of **Ground Truth State** `(N, 13)` and **Sensor / Delayed Observations** `(N, 13)` + IMU `(N, 6)`.
  - Per-environment independent seeds, partial reset (`reset_indices`), wind fields, and domain randomization.
  - Optional zero-overhead PyTorch Tensor conversion helper (`as_torch`) when PyTorch is installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Union

import numpy as np

from heavenjo._rust_core import rust_core
from heavenjo.core.airframes import (
    AirframeSpec,
    CrashConfig,
    DomainRandConfig,
    SensorNoiseConfig,
    get_airframe_spec,
)
from heavenjo.core.soft_px4 import ControlMode


@dataclass
class BatchStepResult:
    """Structured contiguous-memory batch output separating physical truth from sensor observations."""

    ground_truth: np.ndarray      # (N, 13) float64: [pos_ned(3), quat(4), vel_ned(3), omega_frd(3)]
    observations: np.ndarray      # (N, 13) float64: noisy/delayed sensor observation
    imu: np.ndarray               # (N, 6)  float64: measured [accel_frd(3), gyro_frd(3)] (range-clipped)
    motor_omega: np.ndarray       # (N, 4)  float64: rotor angular speeds [rad/s]
    flags: np.ndarray             # (N,)    uint8:   bitmask (ARMED, ON_GROUND, CRASHED, ACCEL_SAT, GYRO_SAT)

    @property
    def armed(self) -> np.ndarray:
        return (self.flags & rust_core.FLAG_ARMED) != 0

    @property
    def on_ground(self) -> np.ndarray:
        return (self.flags & rust_core.FLAG_ON_GROUND) != 0

    @property
    def crashed(self) -> np.ndarray:
        return (self.flags & rust_core.FLAG_CRASHED) != 0

    @property
    def accel_saturated(self) -> np.ndarray:
        return (self.flags & rust_core.FLAG_ACCEL_SAT) != 0

    @property
    def gyro_saturated(self) -> np.ndarray:
        return (self.flags & rust_core.FLAG_GYRO_SAT) != 0

    def as_torch(self, device: str = "cpu", dtype=None) -> Dict[str, object]:
        """Convert contiguous NumPy batch outputs into PyTorch tensors (requires `torch`)."""
        import torch

        t_dtype = torch.float32 if dtype is None else dtype
        return {
            "ground_truth": torch.as_tensor(self.ground_truth, dtype=t_dtype, device=device),
            "observations": torch.as_tensor(self.observations, dtype=t_dtype, device=device),
            "imu": torch.as_tensor(self.imu, dtype=t_dtype, device=device),
            "motor_omega": torch.as_tensor(self.motor_omega, dtype=t_dtype, device=device),
            "crashed": torch.as_tensor(self.crashed, dtype=torch.bool, device=device),
            "on_ground": torch.as_tensor(self.on_ground, dtype=torch.bool, device=device),
        }


class HeavenJoVecEnv:
    """Headless CPU-parallel vectorized quadrotor simulation for RL & World Models."""

    def __init__(
        self,
        num_envs: int,
        airframe: Union[str, AirframeSpec] = "x500",
        control_mode: Union[ControlMode, str] = ControlMode.CTBR,
        physics_hz: float = 250.0,
        control_hz: float = 50.0,
        sensor_cfg: Optional[SensorNoiseConfig] = None,
        domain_rand: Optional[DomainRandConfig] = None,
        crash_cfg: Optional[CrashConfig] = None,
        seed: int = 0,
    ):
        self.num_envs = int(num_envs)
        self.spec_cfg = get_airframe_spec(airframe) if isinstance(airframe, str) else airframe
        self.control_mode = ControlMode(control_mode) if isinstance(control_mode, str) else control_mode
        self.control_dt = 1.0 / float(control_hz)
        self.substeps = max(int(round(float(physics_hz) / float(control_hz))), 1)
        self.physics_dt = self.control_dt / self.substeps
        self.cpu_threads = int(rust_core.cpu_parallel_threads())

        scfg = sensor_cfg if sensor_cfg is not None else self.spec_cfg.sensor_noise
        drcfg = domain_rand if domain_rand is not None else DomainRandConfig()
        ccfg = crash_cfg if crash_cfg is not None else CrashConfig()

        self._rs = rust_core.RustBatchQuadSim(
            self.num_envs,
            airframe=self.spec_cfg.name,
            spec_json=self.spec_cfg.to_rust_json(),
            sensor_cfg_json=scfg.to_rust_json(),
            domain_rand_json=drcfg.to_rust_json(),
            crash_cfg_json=ccfg.to_rust_json(),
            seed=int(seed),
        )

        # Pre-allocated contiguous buffers for zero-allocation stepping
        self._gt = np.empty((self.num_envs, 13), dtype=np.float64)
        self._obs = np.empty((self.num_envs, 13), dtype=np.float64)
        self._imu = np.empty((self.num_envs, 6), dtype=np.float64)
        self._mot = np.empty((self.num_envs, self.spec_cfg.num_rotors), dtype=np.float64)
        self._flg = np.empty((self.num_envs,), dtype=np.uint8)

    def reset_all(
        self,
        pos_ned: Sequence[float] = (0.0, 0.0, -1.5),
        vel_ned: Sequence[float] = (0.0, 0.0, 0.0),
        quat: Sequence[float] = (1.0, 0.0, 0.0, 0.0),
        hover_init: bool = True,
        armed: bool = True,
        randomize: Optional[bool] = None,
    ) -> BatchStepResult:
        self._rs.reset_all(
            [float(x) for x in pos_ned],
            bool(hover_init),
            bool(armed),
            [float(x) for x in vel_ned],
            [float(x) for x in quat],
            randomize,
        )
        return self.get_states()

    def reset_indices(
        self,
        indices: Sequence[int] | np.ndarray,
        positions: Optional[np.ndarray] = None,
        velocities: Optional[np.ndarray] = None,
        yaws: Optional[np.ndarray] = None,
        hover_init: bool = True,
        armed: bool = True,
        randomize: Optional[bool] = None,
    ) -> None:
        idx_list = [int(i) for i in indices]
        if not idx_list:
            return
        pos_arr = None if positions is None else np.ascontiguousarray(positions, dtype=np.float64)
        vel_arr = None if velocities is None else np.ascontiguousarray(velocities, dtype=np.float64)
        yaw_arr = None if yaws is None else np.ascontiguousarray(yaws, dtype=np.float64)
        self._rs.reset_indices(idx_list, pos_arr, vel_arr, yaw_arr, bool(hover_init), bool(armed), randomize)

    def step_batch(
        self,
        actions: np.ndarray,
        mode: Optional[Union[ControlMode, str]] = None,
        copy: bool = False,
    ) -> BatchStepResult:
        """Advance all `num_envs` environments by `substeps` physics ticks in parallel across CPU cores."""
        m = self.control_mode if mode is None else (ControlMode(mode) if isinstance(mode, str) else mode)
        act_c = np.ascontiguousarray(actions, dtype=np.float64)
        self._rs.step_batch_into(
            act_c,
            self._gt,
            self._obs,
            self._imu,
            self._mot,
            self._flg,
            m.value,
            self.physics_dt,
            self.substeps,
        )
        if copy:
            return BatchStepResult(
                ground_truth=self._gt.copy(),
                observations=self._obs.copy(),
                imu=self._imu.copy(),
                motor_omega=self._mot.copy(),
                flags=self._flg.copy(),
            )
        return BatchStepResult(
            ground_truth=self._gt,
            observations=self._obs,
            imu=self._imu,
            motor_omega=self._mot,
            flags=self._flg,
        )

    def get_states(self) -> BatchStepResult:
        gt, obs, imu, mot, flg = self._rs.get_states()
        self._gt[:] = gt
        self._obs[:] = obs
        self._imu[:] = imu
        self._mot[:] = mot
        self._flg[:] = flg
        return BatchStepResult(
            ground_truth=gt,
            observations=obs,
            imu=imu,
            motor_omega=mot,
            flags=flg,
        )

    def set_wind_all(self, wind_ned: Sequence[float]) -> None:
        self._rs.set_wind_all([float(x) for x in wind_ned])

    def set_wind_batch(self, winds: np.ndarray) -> None:
        self._rs.set_wind_batch(np.ascontiguousarray(winds, dtype=np.float64))

    def set_domain_randomization(self, cfg: DomainRandConfig) -> None:
        self._rs.set_domain_randomization_json(cfg.to_rust_json())

    def set_sensor_config(self, cfg: SensorNoiseConfig) -> None:
        self._rs.set_sensor_config_json(cfg.to_rust_json())

    def reseed(self, seed: int) -> None:
        self._rs.reseed(int(seed))

    def get_env_params(self) -> list[dict]:
        return list(self._rs.get_env_params())
