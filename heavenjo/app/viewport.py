"""Interactive MuJoCo 3D Viewport Widget for PySide6 (Orbit / Pan / Zoom + HUD overlay)."""

from __future__ import annotations

from typing import Optional

import mujoco
import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QWheelEvent
from PySide6.QtWidgets import QSizePolicy, QWidget


class MuJoCoViewportWidget(QWidget):
    """Interactive 3D viewport rendering MuJoCo scenes with smooth mouse camera controls and HUD."""

    CAMERA_MODES = ("Free Orbit", "Overview", "Chase / Track", "Onboard FPV")

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(480, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setMouseTracking(True)

        self._mj_model: Optional[mujoco.MjModel] = None
        self._mj_data: Optional[mujoco.MjData] = None
        self._renderer: Optional[mujoco.Renderer] = None
        self._render_w: int = 800
        self._render_h: int = 560

        self._camera_mode: str = "Free Orbit"
        self._cam = mujoco.MjvCamera()
        self._opt = mujoco.MjvOption()
        self._reset_free_camera()

        self._last_mouse: Optional[QPointF] = None
        self._last_rgb: Optional[np.ndarray] = None
        self._hud_lines: list[str] = []
        self._show_collision: bool = False

    def _reset_free_camera(self) -> None:
        mujoco.mjv_defaultCamera(self._cam)
        self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._cam.lookat[:] = [5.0, 0.0, 1.5]
        self._cam.distance = 10.5
        self._cam.azimuth = 142.0
        self._cam.elevation = -24.0

    def bind_model(self, mj_model: mujoco.MjModel, mj_data: mujoco.MjData) -> None:
        """Attach a new compiled MuJoCo model/data pair."""
        self.close_renderer()
        self._mj_model = mj_model
        self._mj_data = mj_data
        self._opt = mujoco.MjvOption()
        self._opt.geomgroup[1] = 0  # Hide cutaway walls for clean 3D visibility
        self._opt.geomgroup[3] = 1 if self._show_collision else 0
        self._reset_free_camera()
        self.render_frame()

    def set_camera_mode(self, mode: str) -> None:
        if mode in self.CAMERA_MODES:
            self._camera_mode = mode
            self.render_frame()

    def set_show_collision(self, show: bool) -> None:
        self._show_collision = bool(show)
        self._opt.geomgroup[3] = 1 if self._show_collision else 0
        self.render_frame()

    def set_hud_lines(self, lines: list[str]) -> None:
        self._hud_lines = lines

    @property
    def last_rgb(self) -> Optional[np.ndarray]:
        return self._last_rgb

    def _ensure_renderer(self, w: int, h: int) -> None:
        if self._mj_model is None:
            return
        # Cap offscreen resolution to MuJoCo global offwidth/offheight
        max_w = int(self._mj_model.vis.global_.offwidth)
        max_h = int(self._mj_model.vis.global_.offheight)
        rw = max(320, min(w, max_w))
        rh = max(240, min(h, max_h))
        # Round to multiples of 8 for clean video encoding
        rw = (rw // 8) * 8
        rh = (rh // 8) * 8
        if self._renderer is None or rw != self._render_w or rh != self._render_h:
            self.close_renderer()
            self._render_w, self._render_h = rw, rh
            self._renderer = mujoco.Renderer(self._mj_model, height=rh, width=rw)

    def render_frame(self) -> Optional[np.ndarray]:
        if self._mj_model is None or self._mj_data is None:
            return None
        self._ensure_renderer(self.width(), self.height())
        if self._renderer is None:
            return None

        if self._camera_mode == "Free Orbit":
            self._opt.geomgroup[1] = 0
            self._renderer.update_scene(self._mj_data, camera=self._cam, scene_option=self._opt)
        elif self._camera_mode == "Overview":
            self._opt.geomgroup[1] = 0
            self._renderer.update_scene(self._mj_data, camera="overview_cam", scene_option=self._opt)
        elif self._camera_mode == "Chase / Track":
            self._opt.geomgroup[1] = 1
            self._renderer.update_scene(self._mj_data, camera="track_cam", scene_option=self._opt)
        else:
            self._opt.geomgroup[1] = 1
            self._renderer.update_scene(self._mj_data, camera="fpv_cam", scene_option=self._opt)

        self._last_rgb = self._renderer.render().copy()
        self.update()
        return self._last_rgb

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0d1117"))

        if self._last_rgb is not None:
            h, w, _ = self._last_rgb.shape
            qimg = QImage(self._last_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
            scaled = qimg.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawImage(x, y, scaled)

        # Draw subtle cockpit HUD in top-left corner
        if self._hud_lines:
            painter.setRenderHint(QPainter.Antialiasing)
            box_w = 270
            box_h = 18 * len(self._hud_lines) + 14
            painter.fillRect(12, 12, box_w, box_h, QColor(13, 17, 23, 185))
            painter.setPen(QPen(QColor("#30363d"), 1))
            painter.drawRoundedRect(12, 12, box_w, box_h, 6, 6)

            font = QFont("Consolas", 9)
            painter.setFont(font)
            painter.setPen(QColor("#e6edf3"))
            for i, line in enumerate(self._hud_lines):
                painter.drawText(22, 29 + i * 18, line)

        painter.end()

    # -------------------------------------------------------------------------
    # Mouse Orbit / Pan / Zoom in Free Orbit mode
    # -------------------------------------------------------------------------
    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = event.position()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_mouse is None or self._mj_model is None:
            return
        pos = event.position()
        dx = float(pos.x() - self._last_mouse.x())
        dy = float(pos.y() - self._last_mouse.y())
        self._last_mouse = pos

        if self._camera_mode != "Free Orbit":
            return
        h = max(float(self.height()), 1.0)
        if event.buttons() & Qt.LeftButton:
            mujoco.mjv_moveCamera(
                self._mj_model, mujoco.mjtMouse.mjMOUSE_ROTATE_V, dx / h, dy / h, mujoco.MjvScene(self._mj_model, 1), self._cam
            )
            self.render_frame()
        elif event.buttons() & (Qt.RightButton | Qt.MiddleButton):
            mujoco.mjv_moveCamera(
                self._mj_model, mujoco.mjtMouse.mjMOUSE_MOVE_V, dx / h, dy / h, mujoco.MjvScene(self._mj_model, 1), self._cam
            )
            self.render_frame()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._last_mouse = None

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._camera_mode != "Free Orbit" or self._mj_model is None:
            return
        delta = event.angleDelta().y() / 120.0
        self._cam.distance = max(1.0, min(40.0, self._cam.distance * (0.88 ** delta)))
        self.render_frame()

    def close_renderer(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
