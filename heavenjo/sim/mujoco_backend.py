"""MuJoCo visual rendering & 3D collision backend decoupled from physics integration.

- Syncs NED/FRD quadrotor pose into MuJoCo NWU/FLU `drone` mocap body
- Lazy OpenGL offscreen renderers (zero GPU/GL overhead in headless physics/RL mode)
- Metric depth rendering + RealSense D435i-aligned 4x8 min-pooled normalized depth vector
- Exact collision contact detection & signed distance to nearest obstacle
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import mujoco
import numpy as np

from heavenjo.core.frames import mujoco_to_ned_pos, ned_to_mujoco_pose
from .scene_composer import load_composed_model


class MuJoCoVisualBackend:
    """Decoupled MuJoCo rendering & geometric collision backend."""

    def __init__(
        self,
        scene: Union[str, Path] = "courtyard_pillars",
        airframe: Union[str, Path] = "x500",
        force_replace_drone: bool = False,
        rgb_size: Tuple[int, int] = (256, 256),
        depth_size: Tuple[int, int] = (48, 64),
        overview_size: Tuple[int, int] = (480, 640),
        depth_max_m: float = 10.0,
    ):
        self.mj_model, self.mj_data, self.meta = load_composed_model(
            scene=scene,
            airframe=airframe,
            force_replace_drone=force_replace_drone,
        )
        self.rgb_size = rgb_size        # (H, W)
        self.depth_size = depth_size    # (H, W)
        self.overview_size = overview_size
        self.depth_max_m = float(depth_max_m)

        # Locate drone mocap body & collision geom
        self.drone_body_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "drone")
        if self.drone_body_id < 0:
            raise ValueError("MuJoCo scene does not contain a body named 'drone'.")
        self.drone_mocap_id = int(self.mj_model.body_mocapid[self.drone_body_id])
        if self.drone_mocap_id < 0:
            raise ValueError("Body 'drone' must have mocap='true' in HeavenJo decoupled architecture.")

        self.drone_col_geom_id = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, "drone_col_sphere")
        if self.drone_col_geom_id < 0:
            # Fallback to first colliding geom attached to drone
            for gid in range(self.mj_model.ngeom):
                if self.mj_model.geom_bodyid[gid] == self.drone_body_id and self.mj_model.geom_contype[gid] != 0:
                    self.drone_col_geom_id = gid
                    break

        # Collect all collidable non-drone obstacle geom IDs
        self.obstacle_geom_ids: List[int] = []
        for gid in range(self.mj_model.ngeom):
            if self.mj_model.geom_bodyid[gid] == self.drone_body_id:
                continue
            if self.mj_model.geom_contype[gid] == 0 and self.mj_model.geom_conaffinity[gid] == 0:
                continue
            self.obstacle_geom_ids.append(gid)

        # Optional goal marker mocap ID
        goal_bid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_BODY, "goal_marker")
        self.goal_mocap_id = int(self.mj_model.body_mocapid[goal_bid]) if goal_bid >= 0 else -1

        # Lazy renderers (only instantiated when render methods are actually called)
        self._rgb_renderer: Optional[mujoco.Renderer] = None
        self._depth_renderer: Optional[mujoco.Renderer] = None
        self._overview_renderer: Optional[mujoco.Renderer] = None

    def sync_pose(self, pos_ned: np.ndarray, quat_frd_to_ned: np.ndarray) -> None:
        """Sync NED/FRD drone pose to MuJoCo mocap body and update kinematics + contacts."""
        pos_mj, quat_mj = ned_to_mujoco_pose(pos_ned, quat_frd_to_ned)
        self.mj_data.mocap_pos[self.drone_mocap_id] = pos_mj
        self.mj_data.mocap_quat[self.drone_mocap_id] = quat_mj
        mujoco.mj_forward(self.mj_model, self.mj_data)

    def get_goal_pos_ned(self) -> Optional[np.ndarray]:
        """Read `goal_marker` position in NED if present in scene."""
        if self.goal_mocap_id < 0:
            return None
        return mujoco_to_ned_pos(self.mj_data.mocap_pos[self.goal_mocap_id])

    def set_goal_pos_ned(self, goal_ned: np.ndarray) -> None:
        """Move visual `goal_marker` if present in scene."""
        if self.goal_mocap_id >= 0:
            pos_mj, _ = ned_to_mujoco_pose(goal_ned, np.array([1.0, 0.0, 0.0, 0.0]))
            self.mj_data.mocap_pos[self.goal_mocap_id] = pos_mj
            mujoco.mj_forward(self.mj_model, self.mj_data)

    def check_collision(self, ignore_floor: bool = True) -> Tuple[bool, List[str]]:
        """Check whether the drone collision envelope intersects any scene obstacle."""
        contacts = self.get_collision_contacts(ignore_floor=ignore_floor)
        return len(contacts) > 0, [c["obstacle"] for c in contacts]

    def _distance(self, gid, limit, fromto):
        m, data, drone = self.mj_model, self.mj_data, self.drone_col_geom_id
        distance = float(mujoco.mj_geomDistance(m, data, drone, gid, limit, fromto))
        # At the cylinder axis GJK can return zero for a fully embedded body.
        if (distance >= 0 and m.geom_type[gid] == mujoco.mjtGeom.mjGEOM_CYLINDER and
                m.geom_type[drone] in (mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER)):
            axes = data.geom_xmat[gid].reshape(3, 3)
            x, y, z = axes.T @ (data.geom_xpos[drone] - data.geom_xpos[gid])
            radius, height = m.geom_size[gid, :2]
            radial = np.hypot(x, y)
            side, cap = radius - radial, height - abs(z)
            if min(side, cap) > 0:
                normal = np.array([0., 0., np.copysign(1., z)])
                if side < cap:
                    normal = np.array([x/radial, y/radial, 0.]) if radial > 1e-12 else np.array([1., 0., 0.])
                support = m.geom_size[drone, 0]
                if m.geom_type[drone] == mujoco.mjtGeom.mjGEOM_CYLINDER:
                    axis = data.geom_xmat[drone].reshape(3, 3)[:, 2]
                    cosine = abs(axis @ (axes @ normal))
                    support = support*np.sqrt(max(0., 1.-cosine*cosine)) + m.geom_size[drone, 1]*cosine
                distance = -min(side, cap) - support
                fromto[:3] = data.geom_xpos[drone] - (axes @ normal)*support
                fromto[3:] = fromto[:3] - distance*(axes @ normal)
        return distance

    def get_collision_contacts(self, ignore_floor: bool = True) -> List[Dict[str, object]]:
        """Return exact collision contacts (works for mocap-vs-mocap obstacles & static walls)."""
        if self.drone_col_geom_id < 0:
            return []
        contacts: List[Dict[str, object]] = []
        fromto = np.zeros(6, dtype=np.float64)
        for gid in self.obstacle_geom_ids:
            name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
            if ignore_floor and name == "floor":
                continue
            dist = self._distance(gid, 0.05, fromto)
            if dist >= 0.0:
                continue
            # When penetrating (dist < 0), fromto[3:6] - fromto[0:3] points OUTWARD from obstacle -> drone
            n_mj = fromto[3:6] - fromto[0:3]
            n_ned = mujoco_to_ned_pos(n_mj)
            norm = float(np.linalg.norm(n_ned))
            if norm > 1e-9:
                n_ned /= norm
            else:
                # Fallback: direction from obstacle geom center to drone center
                d_mj = self.mj_data.geom_xpos[self.drone_col_geom_id] - self.mj_data.geom_xpos[gid]
                n_ned = mujoco_to_ned_pos(d_mj)
                n2 = float(np.linalg.norm(n_ned))
                n_ned = n_ned / n2 if n2 > 1e-9 else np.array([-1.0, 0.0, 0.0], dtype=np.float64)
            contacts.append(
                {
                    "obstacle": name,
                    "normal_ned": n_ned,
                    "penetration_m": -dist,
                }
            )
        return contacts

    def min_obstacle_distance(self, max_dist: float = 10.0, ignore_floor: bool = True) -> Tuple[float, str]:
        """Exact signed distance (m) from drone collision envelope to nearest obstacle."""
        if self.drone_col_geom_id < 0:
            return max_dist, "none"
        min_d = float(max_dist)
        nearest = "none"
        fromto = np.zeros(6, dtype=np.float64)
        for gid in self.obstacle_geom_ids:
            name = mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_GEOM, gid) or f"geom_{gid}"
            if ignore_floor and name == "floor":
                continue
            d = self._distance(gid, max_dist, fromto)
            if d < min_d:
                min_d = d
                nearest = name
        return min_d, nearest

    def render_rgb(self, camera: str = "fpv_cam") -> np.ndarray:
        """Render RGB image `(H, W, 3)` uint8 from specified camera (hides debug collision group 3)."""
        if self._rgb_renderer is None:
            self._rgb_renderer = mujoco.Renderer(self.mj_model, height=self.rgb_size[0], width=self.rgb_size[1])
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        self._rgb_renderer.update_scene(self.mj_data, camera=camera, scene_option=opt)
        return self._rgb_renderer.render().copy()

    def render_depth(self, camera: str = "fpv_cam") -> Tuple[np.ndarray, np.ndarray]:
        """Render metric depth `(H, W)` float32 (meters) and 4x8 min-pooled normalized `(32,)` vector."""
        if self._depth_renderer is None:
            self._depth_renderer = mujoco.Renderer(self.mj_model, height=self.depth_size[0], width=self.depth_size[1])
            self._depth_renderer.enable_depth_rendering()
        opt = mujoco.MjvOption()
        opt.geomgroup[3] = 0
        self._depth_renderer.update_scene(self.mj_data, camera=camera, scene_option=opt)
        raw_depth = self._depth_renderer.render().astype(np.float32)
        raw_depth = np.nan_to_num(raw_depth, nan=self.depth_max_m, posinf=self.depth_max_m, neginf=0.0)
        raw_depth = np.clip(raw_depth, 0.0, self.depth_max_m)

        # 4x8 min-pool aligned with RealSense D435i / VLM_DiffMPC
        h, w = raw_depth.shape
        bh, bw = max(h // 4, 1), max(w // 8, 1)
        trimmed = raw_depth[: bh * 4, : bw * 8].reshape(4, bh, 8, bw)
        pooled = trimmed.min(axis=(1, 3)).reshape(-1)
        depth_32 = np.clip(pooled / self.depth_max_m, 0.0, 1.0).astype(np.float32)
        return raw_depth, depth_32

    def render_overview(self, camera: str = "overview_cam") -> np.ndarray:
        """Render overview 3rd-person RGB `(H, W, 3)` uint8."""
        if self._overview_renderer is None:
            self._overview_renderer = mujoco.Renderer(
                self.mj_model, height=self.overview_size[0], width=self.overview_size[1]
            )
        # Hide cutaway walls (group 1) in overview camera if present
        opt = mujoco.MjvOption()
        opt.geomgroup[1] = 0
        opt.geomgroup[3] = 0  # Hide red collision cylinder in clean overview render
        self._overview_renderer.update_scene(self.mj_data, camera=camera, scene_option=opt)
        return self._overview_renderer.render().copy()

    def close(self) -> None:
        for attr in ("_rgb_renderer", "_depth_renderer", "_overview_renderer"):
            r = getattr(self, attr)
            if r is not None:
                r.close()
                setattr(self, attr, None)
