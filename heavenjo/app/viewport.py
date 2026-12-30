"""Silky-smooth 60 FPS Interactive MuJoCo 3D Viewport with Unified Single-Context FPV RGB + Depth.

Architecture highlights:
  1. Single unified `mujoco.Renderer` handles 3D Viewport + FPV RGB + FPV Metric Depth —
     completely eliminates Windows WGL multi-context depth buffer corruption on window resize!
  2. Smooth horizon-leveled world-space Chase camera (follows drone heading from behind without
     violent roll tilt or clipping behind cutaway room walls).
  3. Direct analytical spherical Orbit / Pan / Zoom + smooth Follow-Orbit mode.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import mujoco
import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget


class MuJoCoViewportWidget(QWidget):
    """High-FPS interactive 3D MuJoCo viewport + resize-safe unified FPV RGB/Depth capture."""

    cameraModeChanged = Signal(str)

    CAMERA_MODES = ("follow", "orbit", "overview", "chase", "fpv")

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.ClickFocus)

        self._mj_model: Optional[mujoco.MjModel] = None
        self._mj_data: Optional[mujoco.MjData] = None
        self._renderer: Optional[mujoco.Renderer] = None
        self._render_w: int = 800
        self._render_h: int = 500
        self._max_render_dim: int = 960

        self._camera_mode: str = "follow"
        self._cam = mujoco.MjvCamera()
        self._chase_cam = mujoco.MjvCamera()
        self._opt = mujoco.MjvOption()
        self._fpv_opt = mujoco.MjvOption()

        self._drone_pos_mj = np.array([1.0, 0.0, 0.24], dtype=np.float64)
        self._drone_yaw_mj_deg: float = 0.0
        self._chase_yaw_deg: float = 0.0
        self._reset_camera_angles()

        self._drag_button: Qt.MouseButton = Qt.NoButton
        self._last_mouse: Optional[QPointF] = None
        self._last_rgb: Optional[np.ndarray] = None
        self._hud_lines: list[str] = []
        self._footer_hint: str = ""
        self._show_collision: bool = False

    def _reset_camera_angles(self) -> None:
        mujoco.mjv_defaultCamera(self._cam)
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cam.lookat[:] = self._drone_pos_mj + np.array([0.0, 0.0, 0.4])
        self._cam.distance = 6.2
        self._cam.azimuth = 148.0
        self._cam.elevation = -22.0

        mujoco.mjv_defaultCamera(self._chase_cam)
        self._chase_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._chase_cam.lookat[:] = self._drone_pos_mj + np.array([0.0, 0.0, 0.15])
        self._chase_cam.distance = 2.6
        self._chase_cam.azimuth = self._drone_yaw_mj_deg
        self._chase_cam.elevation = -18.0
        self._chase_yaw_deg = self._drone_yaw_mj_deg

    def bind_model(self, mj_model: mujoco.MjModel, mj_data: mujoco.MjData) -> None:
        """Attach a compiled MuJoCo model/data pair."""
        self.close_renderer()
        self._mj_model = mj_model
        self._mj_data = mj_data

        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[1] = 0
        self._opt.geomgroup[3] = 1 if self._show_collision else 0

        self._fpv_opt = mujoco.MjvOption()
        self._fpv_opt.geomgroup[1] = 1  # Keep real room walls visible to onboard FPV camera
        self._fpv_opt.geomgroup[3] = 0  # Always hide collision cylinder from onboard FPV/Depth

        self._reset_camera_angles()
        self.render_frame()

    def set_drone_pose_mj(self, pos_mj: np.ndarray, yaw_ned_rad: float) -> None:
        """Update tracked drone position & heading for Follow and Horizon-Leveled Chase cameras."""
        self._drone_pos_mj = np.asarray(pos_mj, dtype=np.float64).copy()
        # In MuJoCo NWU (+X North, +Y West), yaw is -yaw_ned.
        # Camera azimuth=0 looks along +X (from -X behind drone toward +X forward).
        self._drone_yaw_mj_deg = -math.degrees(yaw_ned_rad)

        if self._camera_mode == "follow":
            target = self._drone_pos_mj + np.array([0.0, 0.0, 0.15])
            self._cam.lookat[:] = 0.82 * self._cam.lookat + 0.18 * target

        # Smooth world-space horizon-leveled Chase camera (always right behind tail, never rolls!)
        diff = ((self._drone_yaw_mj_deg - self._chase_yaw_deg + 180.0) % 360.0) - 180.0
        self._chase_yaw_deg = (self._chase_yaw_deg + 0.15 * diff) % 360.0
        self._chase_cam.azimuth = self._chase_yaw_deg
        self._chase_cam.elevation = -18.0
        self._chase_cam.distance = 2.6
        chase_target = self._drone_pos_mj + np.array([0.0, 0.0, 0.18])
        self._chase_cam.lookat[:] = 0.72 * self._chase_cam.lookat + 0.28 * chase_target

    def focus_drone(self) -> None:
        self._cam.lookat[:] = self._drone_pos_mj + np.array([0.0, 0.0, 0.2])
        self._cam.distance = min(max(self._cam.distance, 3.0), 7.5)

    def set_camera_mode(self, mode: str) -> None:
        if mode in self.CAMERA_MODES and mode != self._camera_mode:
            self._camera_mode = mode
            if mode == "follow":
                self._cam.lookat[:] = self._drone_pos_mj + np.array([0.0, 0.0, 0.15])
            elif mode == "chase":
                self._chase_yaw_deg = self._drone_yaw_mj_deg
                self._chase_cam.lookat[:] = self._drone_pos_mj + np.array([0.0, 0.0, 0.18])
            self.cameraModeChanged.emit(mode)

    @property
    def camera_mode(self) -> str:
        return self._camera_mode

    def set_show_collision(self, show: bool) -> None:
        self._show_collision = bool(show)
        self._opt.geomgroup[3] = 1 if self._show_collision else 0

    def set_hud_lines(self, lines: list[str]) -> None:
        self._hud_lines = lines

    def set_footer_hint(self, text: str) -> None:
        self._footer_hint = text

    @property
    def last_rgb(self) -> Optional[np.ndarray]:
        return self._last_rgb

    def _compute_render_size(self) -> Tuple[int, int]:
        w = max(self.width(), 320)
        h = max(self.height(), 240)
        if self._mj_model is None:
            return 640, 480

        max_w = min(int(self._mj_model.vis.global_.offwidth), self._max_render_dim)
        max_h = min(int(self._mj_model.vis.global_.offheight), self._max_render_dim)
        scale = min(1.0, max_w / float(w), max_h / float(h))
        rw = max(256, int(round(w * scale)) // 8 * 8)
        rh = max(192, int(round(h * scale)) // 8 * 8)
        return rw, rh

    def _ensure_renderer(self) -> None:
        if self._mj_model is None:
            return
        rw, rh = self._compute_render_size()
        if self._renderer is None or rw != self._render_w or rh != self._render_h:
            self.close_renderer()
            self._render_w, self._render_h = rw, rh
            self._renderer = mujoco.Renderer(self._mj_model, height=rh, width=rw)

    def render_frame(self) -> Optional[np.ndarray]:
        if self._mj_model is None or self._mj_data is None:
            return None
        self._ensure_renderer()
        if self._renderer is None:
            return None

        self._renderer.disable_depth_rendering()
        if self._camera_mode in ("follow", "orbit"):
            self._opt.geomgroup[1] = 0
            self._renderer.update_scene(self._mj_data, camera=self._cam, scene_option=self._opt)
        elif self._camera_mode == "overview":
            self._opt.geomgroup[1] = 0
            self._renderer.update_scene(self._mj_data, camera="overview_cam", scene_option=self._opt)
        elif self._camera_mode == "chase":
            # World-space horizon-leveled Chase camera (cutaway walls hidden so back wall never blocks!)
            self._opt.geomgroup[1] = 0
            self._renderer.update_scene(self._mj_data, camera=self._chase_cam, scene_option=self._opt)
        else:
            self._renderer.update_scene(self._mj_data, camera="fpv_cam", scene_option=self._fpv_opt)

        self._last_rgb = self._renderer.render().copy()
        self.update()
        return self._last_rgb

    def render_fpv_rgb_and_depth(self, max_depth_m: float = 10.0) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Capture onboard FPV RGB + Metric Depth using the SAME single OpenGL Renderer.

        100% immune to Windows WGL multi-context depth corruption on window resize!
        """
        if self._mj_model is None or self._mj_data is None:
            return None
        self._ensure_renderer()
        if self._renderer is None:
            return None

        self._renderer.disable_depth_rendering()
        self._renderer.update_scene(self._mj_data, camera="fpv_cam", scene_option=self._fpv_opt)
        fpv_rgb = self._renderer.render().copy()

        self._renderer.enable_depth_rendering()
        self._renderer.update_scene(self._mj_data, camera="fpv_cam", scene_option=self._fpv_opt)
        raw_depth = self._renderer.render().astype(np.float32)
        self._renderer.disable_depth_rendering()

        raw_depth = np.nan_to_num(raw_depth, nan=max_depth_m, posinf=max_depth_m, neginf=0.0)
        raw_depth = np.clip(raw_depth, 0.0, max_depth_m)
        return fpv_rgb, raw_depth

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b0e14"))

        if self._last_rgb is not None:
            h, w, _ = self._last_rgb.shape
            qimg = QImage(self._last_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            painter.drawImage(self.rect(), qimg)

        # Translucent glass HUD (top-left)
        if self._hud_lines:
            painter.setRenderHint(QPainter.Antialiasing)
            font = QFont("Consolas", 9)
            painter.setFont(font)
            fm = painter.fontMetrics()
            max_tw = max(fm.horizontalAdvance(line) for line in self._hud_lines)
            box_w = max(250, max_tw + 26)
            box_h = 19 * len(self._hud_lines) + 16
            painter.setBrush(QColor(11, 14, 20, 195))
            painter.setPen(QPen(QColor(88, 166, 255, 110), 1))
            painter.drawRoundedRect(14, 14, box_w, box_h, 8, 8)

            for i, line in enumerate(self._hud_lines):
                if i == 0:
                    painter.setPen(QColor("#79c0ff"))
                elif any(k in line for k in ("HIT", "CRASHED", "碰撞", "已撞机")):
                    painter.setPen(QColor("#ff7b72"))
                else:
                    painter.setPen(QColor("#e6edf3"))
                painter.drawText(26, 32 + i * 19, line)

        # Bottom-left hint badge
        if self._footer_hint:
            painter.setRenderHint(QPainter.Antialiasing)
            font_hint = QFont("Segoe UI", 8)
            painter.setFont(font_hint)
            fm = painter.fontMetrics()
            hw = fm.horizontalAdvance(self._footer_hint) + 20
            hh = 24
            y0 = self.height() - hh - 10
            painter.setBrush(QColor(11, 14, 20, 175))
            painter.setPen(QPen(QColor(48, 54, 61, 180), 1))
            painter.drawRoundedRect(14, y0, hw, hh, 6, 6)
            painter.setPen(QColor("#9ca3af"))
            painter.drawText(24, y0 + 16, self._footer_hint)

        painter.end()

    # =========================================================================
    # Analytical Spherical Orbit / Pan / Zoom
    # =========================================================================
    def _ensure_interactive_camera(self) -> None:
        if self._camera_mode not in ("follow", "orbit"):
            self._camera_mode = "orbit"
            self.cameraModeChanged.emit("orbit")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self.setFocus()
        self._drag_button = event.button()
        self._last_mouse = event.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        self.focus_drone()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse is None or self._drag_button == Qt.NoButton:
            return
        pos = event.position()
        dx = float(pos.x() - self._last_mouse.x())
        dy = float(pos.y() - self._last_mouse.y())
        self._last_mouse = pos
        if abs(dx) < 1e-3 and abs(dy) < 1e-3:
            return

        self._ensure_interactive_camera()
        shift_held = bool(event.modifiers() & Qt.ShiftModifier)

        if self._drag_button == Qt.LeftButton and not shift_held:
            self._cam.azimuth = (self._cam.azimuth - dx * 0.35) % 360.0
            self._cam.elevation = float(np.clip(self._cam.elevation - dy * 0.30, -89.0, 89.0))
        elif self._drag_button in (Qt.RightButton, Qt.MiddleButton) or (self._drag_button == Qt.LeftButton and shift_held):
            if self._camera_mode == "follow":
                self._camera_mode = "orbit"
                self.cameraModeChanged.emit("orbit")
            az = math.radians(self._cam.azimuth)
            el = math.radians(self._cam.elevation)
            fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            right = np.cross(fwd, world_up)
            rn = float(np.linalg.norm(right))
            right = right / rn if rn > 1e-6 else np.array([0.0, 1.0, 0.0])
            up = np.cross(right, fwd)

            pan_scale = self._cam.distance * 0.0018
            self._cam.lookat[:] += (-dx * pan_scale) * right + (dy * pan_scale) * up

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_button = Qt.NoButton
        self._last_mouse = None
        self.unsetCursor()

    def wheelEvent(self, event: QWheelEvent) -> None:
        self._ensure_interactive_camera()
        delta = event.angleDelta().y() / 120.0
        self._cam.distance = float(np.clip(self._cam.distance * (0.86 ** delta), 1.0, 45.0))

    def close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
