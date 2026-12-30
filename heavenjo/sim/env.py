"""Standard Gymnasium Environment for Headless RL, JEPA / World Models, and VLA Evaluation.

Runs completely in-memory (no GUI, no ROS, no Gazebo) using the exact same `Quad6DoF` +
`SoftPX4Controller` + `MuJoCoVisualBackend` core used by the HeavenJo desktop app.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from heavenjo.core.airframes import AirframeSpec, get_airframe_spec
from heavenjo.core.frames import GRAVITY, euler_to_quat
from heavenjo.core.quad_6dof import Quad6DoF
from heavenjo.core.soft_px4 import ControlMode, SoftPX4Controller
from .mujoco_backend import MuJoCoVisualBackend


class HeavenJoEnv(gym.Env):
    """Unified high-speed quadrotor environment supporting POS/VEL/ATT/CTBR/MOTOR control."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        airframe: Union[str, AirframeSpec] = "x500",
        scene: Union[str, Path] = "courtyard_pillars",
        control_mode: ControlMode = ControlMode.VELOCITY,
        control_hz: float = 50.0,
        physics_hz: float = 250.0,
        max_episode_steps: int = 500,
        use_mujoco: bool = True,
        render_rgb: bool = False,
        render_depth: bool = False,
        rgb_size: Tuple[int, int] = (256, 256),
        depth_size: Tuple[int, int] = (48, 64),
        start_pos_ned: Optional[np.ndarray] = None,
        goal_pos_ned: Optional[np.ndarray] = None,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.spec_cfg = get_airframe_spec(airframe) if isinstance(airframe, str) else airframe
        self.control_mode = ControlMode(control_mode)
        self.control_dt = 1.0 / float(control_hz)
        self.substeps = max(int(round(float(physics_hz) / float(control_hz))), 1)
        self.physics_dt = self.control_dt / self.substeps
        self.max_episode_steps = int(max_episode_steps)

        self.use_mujoco = bool(use_mujoco)
        self.render_rgb = bool(render_rgb) and self.use_mujoco
        self.render_depth = bool(render_depth) and self.use_mujoco

        self.dynamics = Quad6DoF(self.spec_cfg, seed=seed)
        self.controller = SoftPX4Controller(self.spec_cfg)

        self.backend: Optional[MuJoCoVisualBackend] = None
        if self.use_mujoco:
            self.backend = MuJoCoVisualBackend(
                scene=scene,
                airframe=self.spec_cfg.name,
                rgb_size=rgb_size,
                depth_size=depth_size,
            )

        self._default_start_ned = (
            np.array([1.0, 0.0, -1.5], dtype=np.float64)
            if start_pos_ned is None
            else np.asarray(start_pos_ned, dtype=np.float64)
        )
        scene_goal = self.backend.get_goal_pos_ned() if self.backend is not None else None
        if goal_pos_ned is not None:
            self._default_goal_ned = np.asarray(goal_pos_ned, dtype=np.float64)
        elif scene_goal is not None:
            self._default_goal_ned = scene_goal
        else:
            self._default_goal_ned = np.array([12.0, 0.0, -1.5], dtype=np.float64)

        self.goal_ned = self._default_goal_ned.copy()
        self._step_count = 0
        self._prev_dist = 0.0

        # Define Gymnasium spaces
        self.action_space = self._build_action_space()
        obs_dict: Dict[str, spaces.Space] = {
            "state": spaces.Box(low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32),
            "motor_omega": spaces.Box(low=0.0, high=2000.0, shape=(self.spec_cfg.num_rotors,), dtype=np.float32),
            "goal_rel_ned": spaces.Box(low=-np.inf, high=np.inf, shape=(3,), dtype=np.float32),
        }
        if self.render_rgb:
            obs_dict["rgb"] = spaces.Box(low=0, high=255, shape=(rgb_size[0], rgb_size[1], 3), dtype=np.uint8)
        if self.render_depth:
            obs_dict["depth"] = spaces.Box(low=0.0, high=10.0, shape=(depth_size[0], depth_size[1]), dtype=np.float32)
            obs_dict["depth_32"] = spaces.Box(low=0.0, high=1.0, shape=(32,), dtype=np.float32)
        self.observation_space = spaces.Dict(obs_dict)

    def _build_action_space(self) -> spaces.Box:
        g = self.spec_cfg.gains
        if self.control_mode == ControlMode.POSITION:
            return spaces.Box(low=np.array([-50, -50, -20, -np.pi], np.float32),
                              high=np.array([50, 50, 0.0, np.pi], np.float32))
        if self.control_mode == ControlMode.VELOCITY:
            return spaces.Box(
                low=np.array([-g.mpc_xy_vel_max, -g.mpc_xy_vel_max, -g.mpc_z_vel_max_up, -np.deg2rad(g.mc_yawrate_max_deg)], np.float32),
                high=np.array([g.mpc_xy_vel_max, g.mpc_xy_vel_max, g.mpc_z_vel_max_dn, np.deg2rad(g.mc_yawrate_max_deg)], np.float32),
            )
        if self.control_mode == ControlMode.ATTITUDE:
            return spaces.Box(low=np.array([0.0, -1.0, -1.0, -np.pi], np.float32),
                              high=np.array([1.0, 1.0, 1.0, np.pi], np.float32))
        if self.control_mode == ControlMode.CTBR:
            return spaces.Box(
                low=np.array([0.0, -np.deg2rad(g.mc_rollrate_max_deg), -np.deg2rad(g.mc_pitchrate_max_deg), -np.deg2rad(g.mc_yawrate_max_deg)], np.float32),
                high=np.array([self.spec_cfg.max_specific_thrust, np.deg2rad(g.mc_rollrate_max_deg), np.deg2rad(g.mc_pitchrate_max_deg), np.deg2rad(g.mc_yawrate_max_deg)], np.float32),
            )
        if self.control_mode == ControlMode.CTBR_NORM:
            return spaces.Box(
                low=np.array([0.0, -np.deg2rad(g.mc_rollrate_max_deg), -np.deg2rad(g.mc_pitchrate_max_deg), -np.deg2rad(g.mc_yawrate_max_deg)], np.float32),
                high=np.array([1.0, np.deg2rad(g.mc_rollrate_max_deg), np.deg2rad(g.mc_pitchrate_max_deg), np.deg2rad(g.mc_yawrate_max_deg)], np.float32),
            )
        return spaces.Box(low=0.0, high=1.0, shape=(self.spec_cfg.num_rotors,), dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        opts = options or {}
        pos0 = np.asarray(opts.get("start_pos_ned", self._default_start_ned), dtype=np.float64)
        vel0 = np.asarray(opts.get("start_vel_ned", np.zeros(3)), dtype=np.float64)
        yaw0 = float(opts.get("start_yaw", 0.0))
        q0 = euler_to_quat(0.0, 0.0, yaw0)
        hover_init = bool(opts.get("hover_init", True))

        if "goal_pos_ned" in opts:
            self.goal_ned = np.asarray(opts["goal_pos_ned"], dtype=np.float64)
            if self.backend is not None:
                self.backend.set_goal_pos_ned(self.goal_ned)
        else:
            self.goal_ned = self._default_goal_ned.copy()

        state = self.dynamics.reset(pos_ned=pos0, vel_ned=vel0, quat_frd_to_ned=q0, hover_init=hover_init, armed=True)
        self.controller.reset(yaw_init=yaw0)
        self._step_count = 0
        self._prev_dist = float(np.linalg.norm(self.goal_ned - state.pos_ned))

        if self.backend is not None:
            self.backend.sync_pose(state.pos_ned, state.quat_frd_to_ned)

        obs, info = self._build_obs_and_info(collided=False, hits=[])
        return obs, info

    def step(
        self,
        action: np.ndarray,
        mode: Optional[ControlMode] = None,
        wind_ned: Optional[np.ndarray] = None,
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        active_mode = self.control_mode if mode is None else ControlMode(mode)
        act = np.asarray(action, dtype=np.float64)

        for _ in range(self.substeps):
            u_motor = self.controller.compute_motor_commands(
                self.dynamics.state, act, mode=active_mode, dt=self.physics_dt
            )
            state = self.dynamics.step(u_motor, dt=self.physics_dt, wind_ned=wind_ned)

        self._step_count += 1
        collided = False
        hits = []
        if self.backend is not None:
            self.backend.sync_pose(state.pos_ned, state.quat_frd_to_ned)
            collided, hits = self.backend.check_collision(ignore_floor=True)

        dist = float(np.linalg.norm(self.goal_ned - state.pos_ned))
        progress = self._prev_dist - dist
        self._prev_dist = dist

        goal_reached = dist < 0.50
        out_of_bounds = bool(state.pos_ned[2] > 0.1 or abs(state.pos_ned[2]) > 25.0 or abs(state.pos_ned[0]) > 50.0 or abs(state.pos_ned[1]) > 50.0)
        terminated = bool(collided or goal_reached or out_of_bounds)
        truncated = bool(self._step_count >= self.max_episode_steps)

        reward = float(progress - 0.005)
        if collided:
            reward -= 10.0
        elif goal_reached:
            reward += 10.0

        obs, info = self._build_obs_and_info(collided=collided, hits=hits)
        info["goal_reached"] = goal_reached
        info["dist_to_goal"] = dist
        info["sim_time"] = state.sim_time
        return obs, reward, terminated, truncated, info

    def _build_obs_and_info(self, collided: bool, hits: list) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        s = self.dynamics.state
        meas = self.dynamics.get_noisy_sensors()
        state_13 = np.concatenate(
            [meas["pos_ned"], meas["quat_frd_to_ned"], meas["vel_ned"], meas["gyro_frd"]]
        ).astype(np.float32)

        obs: Dict[str, np.ndarray] = {
            "state": state_13,
            "motor_omega": s.motor_omega.astype(np.float32),
            "goal_rel_ned": (self.goal_ned - meas["pos_ned"]).astype(np.float32),
        }
        if self.backend is not None:
            if self.render_rgb:
                obs["rgb"] = self.backend.render_rgb("fpv_cam")
            if self.render_depth:
                raw_d, d32 = self.backend.render_depth("fpv_cam")
                obs["depth"] = raw_d
                obs["depth_32"] = d32

        info: Dict[str, Any] = {
            "collided": collided,
            "hits": hits,
            "euler_rpy_deg": tuple(np.rad2deg(s.euler_rpy)),
            "battery_voltage": s.battery_voltage,
            "sim_time": s.sim_time,
        }
        return obs, info

    def render(self) -> Optional[np.ndarray]:
        if self.backend is None:
            return None
        return self.backend.render_overview()

    def close(self) -> None:
        if self.backend is not None:
            self.backend.close()
