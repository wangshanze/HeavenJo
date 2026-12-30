"""HeavenJo Desktop Studio — Clean 中文 / English High-FPS Aerospace Cockpit.

Key UX improvements:
  1. Single unambiguous 3-way Flight Control Source selector:
       - Manual UI (Built-in Soft PX4): left Manual Control panel + WASD/RF/QE fly the drone
       - External Python (Built-in Soft PX4 · UDP 14540): manual panel auto-disabled; pymavlink drives drone
       - Real PX4 SITL (WSL2 · TCP 4560): Soft PX4 bypassed; real PX4 firmware drives motors in lockstep
  2. Realistic Ground-Spawn default (drone rests on floor until user clicks Takeoff or presses R/WASD)
  3. Resize-safe unified single-GL-context FPV RGB + Metric Depth preview
  4. Horizon-leveled smooth Chase camera & clean 中文 / English language switch
"""

from __future__ import annotations

import enum
import math
import time
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QKeyEvent, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from heavenjo.core import (
    BUILTIN_AIRFRAMES,
    GRAVITY,
    ControlMode,
    Quad6DoF,
    SoftPX4Controller,
    get_airframe_spec,
)
from heavenjo.core.frames import ned_to_mujoco_pos
from heavenjo.mavlink import FlightFSM, PX4HILBridge, PX4HILConfig, VirtualPX4Server
from heavenjo.sim import BUILTIN_SCENES, MuJoCoVisualBackend
from .i18n import Translator
from .recorder import FlightRecorder
from .viewport import MuJoCoViewportWidget


class BackendMode(str, enum.Enum):
    MANUAL_SOFT_PX4 = "manual"
    MAVLINK_SOFT_PX4 = "mavlink"
    WSL2_PX4_SITL = "sitl"


STUDIO_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0b0e14;
    color: #e6edf3;
    font-family: "Segoe UI", "Microsoft YaHei UI", "PingFang SC", sans-serif;
    font-size: 12px;
}
QFrame#TopBar {
    background-color: #11161f;
    border-bottom: 1px solid #212836;
}
QFrame#CamBar {
    background-color: #11161f;
    border-top: 1px solid #212836;
}
QSplitter::handle {
    background-color: #1c2330;
    width: 2px;
}
QSplitter::handle:hover {
    background-color: #388bfd;
}
QScrollArea {
    border: none;
    background-color: #0b0e14;
}
QGroupBox {
    background-color: #11161f;
    border: 1px solid #212836;
    border-radius: 8px;
    margin-top: 14px;
    padding: 10px 8px 8px 8px;
    font-weight: 600;
    color: #79c0ff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 6px;
    background-color: #0b0e14;
    border-radius: 3px;
}
QGroupBox:disabled {
    color: #484f58;
    border-color: #1b2029;
}
QPushButton {
    background-color: #1c2330;
    border: 1px solid #2d3646;
    border-radius: 6px;
    padding: 5px 10px;
    color: #e6edf3;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #263042;
    border-color: #58a6ff;
}
QPushButton:pressed {
    background-color: #18202c;
}
QPushButton:checked {
    background-color: #1f6feb;
    border-color: #58a6ff;
    color: #ffffff;
}
QPushButton#btnPrimary {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#btnPrimary:hover {
    background-color: #388bfd;
}
QPushButton#btnTakeoff {
    background-color: #1a4731;
    border-color: #2ea043;
    color: #aff5b4;
    font-weight: 600;
}
QPushButton#btnTakeoff:hover {
    background-color: #238636;
    color: #ffffff;
}
QPushButton#btnRecord:checked {
    background-color: #da3633;
    border-color: #f85149;
    color: #ffffff;
}
QPushButton#btnCamPill {
    padding: 4px 11px;
    border-radius: 12px;
    font-size: 11px;
    background-color: #161c26;
}
QPushButton#btnCamPill:checked {
    background-color: #1f6feb;
    border-color: #58a6ff;
}
QComboBox, QDoubleSpinBox, QLineEdit {
    background-color: #0d121a;
    border: 1px solid #2d3646;
    border-radius: 5px;
    padding: 4px 7px;
    color: #e6edf3;
    min-height: 20px;
}
QComboBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {
    border-color: #58a6ff;
}
QComboBox:disabled, QDoubleSpinBox:disabled {
    color: #484f58;
    background-color: #0b0e14;
    border-color: #1b2029;
}
QComboBox::drop-down {
    border: none;
    width: 18px;
}
QProgressBar {
    background-color: #0d121a;
    border: 1px solid #212836;
    border-radius: 4px;
    text-align: center;
    font-size: 10px;
    height: 15px;
    color: #e6edf3;
}
QStatusBar {
    background-color: #11161f;
    border-top: 1px solid #212836;
    color: #8b949e;
    font-size: 11px;
}
"""


def _depth_to_rgb(depth_m: np.ndarray, min_m: float = 0.3, max_m: float = 10.0) -> np.ndarray:
    """Convert metric depth (H, W) into a high-contrast turbo colormap (warm=near, deep blue=far)."""
    norm = np.clip((depth_m - min_m) / max(max_m - min_m, 1e-3), 0.0, 1.0)
    # Gamma curve boosts contrast in 0.5m - 6m obstacle range
    t = 1.0 - (norm ** 0.72)
    r = np.clip(1.5 - np.abs(2.0 * t - 1.5), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(2.0 * t - 1.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(2.0 * t - 0.5), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class _AspectImageLabel(QLabel):
    """Expanding preview widget that cleanly fills its 50% column width."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(110, 88)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(112)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "background-color: #0d121a; border: 1px solid #212836; border-radius: 6px; color: #6e7681;"
        )

    def set_rgb_array(self, rgb: np.ndarray) -> None:
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            max(self.width() - 4, 32), max(self.height() - 4, 32), Qt.KeepAspectRatio, Qt.FastTransformation
        )
        self.setPixmap(pix)


class HeavenJoMainWindow(QMainWindow):
    """Main desktop cockpit window for HeavenJo Studio."""

    def __init__(self, airframe: str = "x500", scene: str = "slalom_tilted_gap", lang: str = "zh"):
        super().__init__()
        self.i18n = Translator(lang)
        self.resize(1380, 800)
        self.setStyleSheet(STUDIO_STYLESHEET)

        # Core simulation state
        self._airframe_name = airframe
        self._scene_source: str = scene
        self.spec = get_airframe_spec(airframe)
        self.quad = Quad6DoF(self.spec)
        self.ctrl = SoftPX4Controller(self.spec)
        # Backend used for scene compilation, pose sync, and exact 3D collision queries
        self.backend = MuJoCoVisualBackend(scene=scene, airframe=airframe)

        # Networking & recording
        self.mav_server = VirtualPX4Server(client_host="127.0.0.1", client_port=14540, server_port=14580)
        self.hil_bridge = PX4HILBridge(PX4HILConfig(transport="tcp", tcp_host="0.0.0.0", tcp_port=4560))
        self.recorder = FlightRecorder(Path.cwd() / "recordings")

        # Runtime state — starts cleanly on the ground (DISARMED standby)
        self._running = True
        self._backend_mode = BackendMode.MANUAL_SOFT_PX4
        self._control_mode = ControlMode.POSITION
        self._manual_action = np.array([1.0, 0.0, -0.24, 0.0], dtype=np.float64)
        self._manual_landing = False
        self._speed_mult = 1
        self._pressed_keys: set[int] = set()

        # Frame-pacing & FPS tracking
        self._last_wall = time.perf_counter()
        self._phys_accum = 0.0
        self._last_vision_wall = 0.0
        self._last_plot_wall = 0.0
        self._fps_ema = 60.0
        self._last_render_wall = time.perf_counter()

        # Telemetry ring buffers
        self._buf_len = 240
        self._t_buf = deque(maxlen=self._buf_len)
        self._pos_buf = [deque(maxlen=self._buf_len) for _ in range(3)]
        self._rpy_buf = [deque(maxlen=self._buf_len) for _ in range(3)]

        self._build_ui()
        self._apply_language()
        self._reload_sim(reset_buffers=True)

        # Smooth ~60 FPS decoupled tick timer
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # =========================================================================
    # UI Construction
    # =========================================================================
    def _build_ui(self) -> None:
        root = QWidget(self)
        root_v = QVBoxLayout(root)
        root_v.setContentsMargins(0, 0, 0, 0)
        root_v.setSpacing(0)
        self.setCentralWidget(root)

        # --- 1. Top Header Bar ---
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(44)
        top_h = QHBoxLayout(top_bar)
        top_h.setContentsMargins(12, 5, 12, 5)
        top_h.setSpacing(7)

        self.lbl_brand = QLabel("✦ HeavenJo")
        self.lbl_brand.setStyleSheet("font-size: 15px; font-weight: 700; color: #58a6ff; background: transparent;")
        top_h.addWidget(self.lbl_brand)
        top_h.addSpacing(8)

        self.btn_play = QPushButton()
        self.btn_play.setObjectName("btnPrimary")
        self.btn_play.clicked.connect(self._on_toggle_play)
        self.btn_reset = QPushButton()
        self.btn_reset.clicked.connect(lambda: self._reload_sim(reset_buffers=True))
        self.btn_takeoff = QPushButton()
        self.btn_takeoff.setObjectName("btnTakeoff")
        self.btn_takeoff.clicked.connect(self._on_quick_takeoff)
        self.btn_hover = QPushButton()
        self.btn_hover.clicked.connect(self._on_quick_hover)
        self.btn_land = QPushButton()
        self.btn_land.clicked.connect(self._on_quick_land)
        self.btn_record = QPushButton()
        self.btn_record.setObjectName("btnRecord")
        self.btn_record.setCheckable(True)
        self.btn_record.toggled.connect(self._on_toggle_record)

        for b in (self.btn_play, self.btn_reset, self.btn_takeoff, self.btn_hover, self.btn_land, self.btn_record):
            top_h.addWidget(b)

        top_h.addSpacing(6)
        self.lbl_speed = QLabel()
        self.lbl_speed.setStyleSheet("color: #8b949e; background: transparent;")
        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems(["1×", "2×", "5×", "10×"])
        self.cmb_speed.setFixedWidth(60)
        self.cmb_speed.currentIndexChanged.connect(self._on_speed_changed)
        top_h.addWidget(self.lbl_speed)
        top_h.addWidget(self.cmb_speed)

        top_h.addStretch(1)

        self.lbl_status_pill = QLabel()
        top_h.addWidget(self.lbl_status_pill)

        self.btn_toggle_right = QPushButton()
        self.btn_toggle_right.setCheckable(True)
        self.btn_toggle_right.setChecked(True)
        self.btn_toggle_right.toggled.connect(self._on_toggle_right_panel)
        top_h.addWidget(self.btn_toggle_right)

        # Clean 2-way Language Switcher: 中文 | English
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItem("中文", "zh")
        self.cmb_lang.addItem("English", "en")
        self.cmb_lang.setFixedWidth(84)
        idx = self.cmb_lang.findData(self.i18n.mode)
        if idx >= 0:
            self.cmb_lang.setCurrentIndex(idx)
        self.cmb_lang.currentIndexChanged.connect(self._on_language_changed)
        top_h.addWidget(self.cmb_lang)

        root_v.addWidget(top_bar)

        # --- 2. Main 3-Column Splitter ---
        self.splitter = QSplitter(Qt.Horizontal, root)
        self.splitter.setChildrenCollapsible(False)
        root_v.addWidget(self.splitter, 1)

        # ==== LEFT INSPECTOR ====
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(265)
        left_scroll.setMaximumWidth(330)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(8, 6, 8, 8)
        left_layout.setSpacing(6)

        # Card 1: Airframe & Scene
        self.grp_env = QGroupBox()
        f_env = QFormLayout(self.grp_env)
        f_env.setSpacing(6)
        self.lbl_airframe = QLabel()
        self.cmb_airframe = QComboBox()
        self.cmb_airframe.addItems(list(BUILTIN_AIRFRAMES.keys()))
        self.cmb_airframe.setCurrentText(self._airframe_name)
        self.cmb_airframe.currentTextChanged.connect(self._on_airframe_changed)
        f_env.addRow(self.lbl_airframe, self.cmb_airframe)

        self.lbl_scene = QLabel()
        self.cmb_scene = QComboBox()
        self.cmb_scene.addItems(list(BUILTIN_SCENES.keys()))
        if self._scene_source in BUILTIN_SCENES:
            self.cmb_scene.setCurrentText(self._scene_source)
        self.cmb_scene.currentTextChanged.connect(self._on_scene_changed)
        f_env.addRow(self.lbl_scene, self.cmb_scene)

        self.btn_import = QPushButton()
        self.btn_import.clicked.connect(self._on_import_xml)
        f_env.addRow(self.btn_import)
        left_layout.addWidget(self.grp_env)

        # Card 2: Unambiguous 3-Way Flight Control Source
        self.grp_backend = QGroupBox()
        v_net = QVBoxLayout(self.grp_backend)
        v_net.setSpacing(6)

        self.cmb_backend = QComboBox()
        self.cmb_backend.addItem("", BackendMode.MANUAL_SOFT_PX4.value)
        self.cmb_backend.addItem("", BackendMode.MAVLINK_SOFT_PX4.value)
        self.cmb_backend.addItem("", BackendMode.WSL2_PX4_SITL.value)
        self.cmb_backend.currentIndexChanged.connect(self._on_backend_changed)
        v_net.addWidget(self.cmb_backend)

        self.lbl_backend_desc = QLabel()
        self.lbl_backend_desc.setWordWrap(True)
        self.lbl_backend_desc.setStyleSheet(
            "background-color: #0d121a; border: 1px solid #212836; border-radius: 5px; "
            "padding: 6px; color: #9ca3af; font-size: 11px;"
        )
        v_net.addWidget(self.lbl_backend_desc)

        # WSL2 launcher row (only visible when mode == WSL2 SITL!)
        self.wsl_box = QWidget()
        wsl_v = QVBoxLayout(self.wsl_box)
        wsl_v.setContentsMargins(0, 2, 0, 0)
        wsl_v.setSpacing(4)
        self.edit_wsl_path = QLineEdit("~/PX4-Autopilot")
        self.btn_launch_wsl = QPushButton()
        self.btn_launch_wsl.clicked.connect(self._on_launch_wsl2_px4)
        wsl_v.addWidget(self.edit_wsl_path)
        wsl_v.addWidget(self.btn_launch_wsl)
        self.wsl_box.setVisible(False)
        v_net.addWidget(self.wsl_box)
        left_layout.addWidget(self.grp_backend)

        # Card 3: Manual Control & Setpoints (auto-disabled when external MAVLink / SITL is active!)
        self.grp_control = QGroupBox()
        f_ctrl = QFormLayout(self.grp_control)
        f_ctrl.setSpacing(6)
        self.lbl_ctrl_mode = QLabel()
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["position", "velocity", "attitude", "ctbr"])
        self.cmb_mode.currentTextChanged.connect(self._on_mode_changed)
        f_ctrl.addRow(self.lbl_ctrl_mode, self.cmb_mode)

        self._sp_labels: list[QLabel] = []
        self._sp_spins: list[QDoubleSpinBox] = []
        for _ in range(4):
            lbl = QLabel()
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(-50.0, 50.0)
            spin.setSingleStep(0.2)
            spin.valueChanged.connect(self._on_setpoint_changed)
            self._sp_labels.append(lbl)
            self._sp_spins.append(spin)
            f_ctrl.addRow(lbl, spin)
        left_layout.addWidget(self.grp_control)

        # Card 4: Keyboard & Mouse Hint
        self.grp_kbd = QGroupBox()
        v_kbd = QVBoxLayout(self.grp_kbd)
        self.lbl_kbd_hint = QLabel()
        self.lbl_kbd_hint.setWordWrap(True)
        self.lbl_kbd_hint.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        v_kbd.addWidget(self.lbl_kbd_hint)
        left_layout.addWidget(self.grp_kbd)
        left_layout.addStretch(1)

        left_scroll.setWidget(left_container)
        self.splitter.addWidget(left_scroll)

        # ==== CENTER 3D STAGE ====
        center_box = QWidget()
        center_v = QVBoxLayout(center_box)
        center_v.setContentsMargins(0, 0, 0, 0)
        center_v.setSpacing(0)

        self.viewport = MuJoCoViewportWidget(center_box)
        self.viewport.cameraModeChanged.connect(self._sync_cam_buttons)
        center_v.addWidget(self.viewport, 1)

        cam_bar = QFrame()
        cam_bar.setObjectName("CamBar")
        cam_bar.setFixedHeight(38)
        cam_h = QHBoxLayout(cam_bar)
        cam_h.setContentsMargins(12, 4, 12, 4)
        cam_h.setSpacing(6)

        self._cam_buttons: dict[str, QPushButton] = {}
        for mode in MuJoCoViewportWidget.CAMERA_MODES:
            btn = QPushButton()
            btn.setObjectName("btnCamPill")
            btn.setCheckable(True)
            btn.setChecked(mode == "follow")
            btn.clicked.connect(lambda checked, m=mode: self._on_cam_button(m))
            self._cam_buttons[mode] = btn
            cam_h.addWidget(btn)

        cam_h.addStretch(1)
        self.btn_focus = QPushButton()
        self.btn_focus.setObjectName("btnCamPill")
        self.btn_focus.clicked.connect(self.viewport.focus_drone)
        cam_h.addWidget(self.btn_focus)

        self.chk_collision = QCheckBox()
        self.chk_collision.toggled.connect(self.viewport.set_show_collision)
        cam_h.addWidget(self.chk_collision)

        self.chk_crash = QCheckBox()
        self.chk_crash.setChecked(True)  # Real physical bounce + crash fall enabled by default!
        cam_h.addWidget(self.chk_crash)

        center_v.addWidget(cam_bar)
        self.splitter.addWidget(center_box)

        # ==== RIGHT TELEMETRY & VISION PANEL ====
        self.right_panel = QWidget()
        self.right_panel.setMinimumWidth(330)
        right_v = QVBoxLayout(self.right_panel)
        right_v.setContentsMargins(8, 8, 10, 10)
        right_v.setSpacing(8)

        self.grp_vision = QGroupBox()
        v_vis = QVBoxLayout(self.grp_vision)
        v_vis.setSpacing(6)

        vis_hdr = QHBoxLayout()
        self.chk_vision = QCheckBox()
        self.chk_vision.setChecked(True)
        vis_hdr.addWidget(self.chk_vision)
        vis_hdr.addStretch(1)
        v_vis.addLayout(vis_hdr)

        h_cam = QHBoxLayout()
        h_cam.setSpacing(8)
        col_fpv = QVBoxLayout()
        col_fpv.setSpacing(3)
        self.lbl_fpv_title = QLabel()
        self.lbl_fpv_title.setAlignment(Qt.AlignCenter)
        self.lbl_fpv_title.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        self.lbl_fpv = _AspectImageLabel()
        col_fpv.addWidget(self.lbl_fpv_title)
        col_fpv.addWidget(self.lbl_fpv)

        col_dep = QVBoxLayout()
        col_dep.setSpacing(3)
        self.lbl_depth_title = QLabel()
        self.lbl_depth_title.setAlignment(Qt.AlignCenter)
        self.lbl_depth_title.setStyleSheet("color: #8b949e; font-size: 11px; background: transparent;")
        self.lbl_depth = _AspectImageLabel()
        col_dep.addWidget(self.lbl_depth_title)
        col_dep.addWidget(self.lbl_depth)

        h_cam.addLayout(col_fpv, 1)
        h_cam.addLayout(col_dep, 1)
        v_vis.addLayout(h_cam)
        right_v.addWidget(self.grp_vision)

        self.grp_motors = QGroupBox()
        g_mot = QGridLayout(self.grp_motors)
        g_mot.setSpacing(4)
        g_mot.setContentsMargins(6, 4, 6, 4)
        self._mot_bars: list[QProgressBar] = []
        motor_names = ("M0 FR", "M1 RL", "M2 FL", "M3 RR")
        bar_colors = ("#58a6ff", "#3fb950", "#f0883e", "#f778ba")
        for idx_m, (mname, col) in enumerate(zip(motor_names, bar_colors)):
            bar = QProgressBar()
            bar.setRange(0, 1200)
            bar.setFormat("%v")
            bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {col}; border-radius: 3px; }}")
            self._mot_bars.append(bar)
            lbl_m = QLabel(mname)
            lbl_m.setStyleSheet("color: #8b949e; font-size: 10px; background: transparent;")
            r_idx, c_idx = divmod(idx_m, 2)
            g_mot.addWidget(lbl_m, r_idx, c_idx * 2)
            g_mot.addWidget(bar, r_idx, c_idx * 2 + 1)
        right_v.addWidget(self.grp_motors)

        pg.setConfigOptions(antialias=False, background="#11161f", foreground="#9ca3af")

        self.plot_pos = pg.PlotWidget()
        self.plot_pos.setMinimumHeight(110)
        self.plot_pos.setStyleSheet("border: 1px solid #212836; border-radius: 6px;")
        self.plot_pos.addLegend(offset=(6, 4))
        self.plot_pos.showGrid(x=True, y=True, alpha=0.2)
        self._c_pn = self.plot_pos.plot(pen=pg.mkPen("#ff7b72", width=1.6), name="N")
        self._c_pe = self.plot_pos.plot(pen=pg.mkPen("#3fb950", width=1.6), name="E")
        self._c_alt = self.plot_pos.plot(pen=pg.mkPen("#58a6ff", width=1.6), name="Alt")
        right_v.addWidget(self.plot_pos, 1)

        self.plot_att = pg.PlotWidget()
        self.plot_att.setMinimumHeight(110)
        self.plot_att.setStyleSheet("border: 1px solid #212836; border-radius: 6px;")
        self.plot_att.addLegend(offset=(6, 4))
        self.plot_att.showGrid(x=True, y=True, alpha=0.2)
        self._c_r = self.plot_att.plot(pen=pg.mkPen("#ff7b72", width=1.6), name="Roll")
        self._c_p = self.plot_att.plot(pen=pg.mkPen("#d29922", width=1.6), name="Pitch")
        self._c_y = self.plot_att.plot(pen=pg.mkPen("#a371f7", width=1.6), name="Yaw")
        right_v.addWidget(self.plot_att, 1)

        self.splitter.addWidget(self.right_panel)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 3)
        self.splitter.setStretchFactor(2, 1)
        self.splitter.setSizes([280, 740, 360])

        self.setStatusBar(QStatusBar(self))

    # =========================================================================
    # Language Switching (中文 / English)
    # =========================================================================
    def _on_language_changed(self) -> None:
        self.i18n.mode = str(self.cmb_lang.currentData())
        self._apply_language()
        self._configure_setpoint_widgets(self.cmb_mode.currentText(), preserve_values=True)

    def _apply_language(self) -> None:
        t = self.i18n.tr
        self.setWindowTitle(t("app_title"))
        self.btn_play.setText(t("btn_pause") if self._running else t("btn_play"))
        self.btn_reset.setText(t("btn_reset"))
        self.btn_takeoff.setText(t("btn_takeoff"))
        self.btn_hover.setText(t("btn_hover"))
        self.btn_land.setText(t("btn_land"))
        self.btn_record.setText(t("btn_stop_rec") if self.recorder.recording else t("btn_record"))
        self.lbl_speed.setText(t("lbl_speed"))
        self.btn_toggle_right.setText(t("btn_toggle_right"))

        self.grp_env.setTitle(t("grp_env").replace("&", "&&"))
        self.lbl_airframe.setText(t("lbl_airframe") + ":")
        self.lbl_scene.setText(t("lbl_scene") + ":")
        self.btn_import.setText(t("btn_import_xml"))

        self.grp_backend.setTitle(t("grp_backend").replace("&", "&&"))
        self.cmb_backend.setItemText(0, t("backend_manual"))
        self.cmb_backend.setItemText(1, t("backend_mavlink"))
        self.cmb_backend.setItemText(2, t("backend_sitl"))
        self.btn_launch_wsl.setText(t("btn_launch_wsl"))
        self._update_backend_description()

        self.grp_control.setTitle(t("grp_control").replace("&", "&&"))
        self.lbl_ctrl_mode.setText(t("lbl_ctrl_mode") + ":")
        self.grp_kbd.setTitle(t("grp_kbd").replace("&", "&&"))
        self.lbl_kbd_hint.setText(t("kbd_hint"))

        cam_keys = {
            "follow": "cam_follow",
            "orbit": "cam_orbit",
            "overview": "cam_overview",
            "chase": "cam_chase",
            "fpv": "cam_fpv",
        }
        for mode, btn in self._cam_buttons.items():
            btn.setText(t(cam_keys[mode]))
        self.btn_focus.setText(t("btn_focus"))
        self.chk_collision.setText(t("chk_collision"))
        self.chk_crash.setText(t("chk_crash"))
        self.viewport.set_footer_hint(t("viewport_hint"))

        self.grp_vision.setTitle(t("grp_vision").replace("&", "&&"))
        self.chk_vision.setText(t("chk_vision"))
        self.lbl_fpv_title.setText(t("lbl_fpv"))
        self.lbl_depth_title.setText(t("lbl_depth"))
        self.grp_motors.setTitle(t("grp_motors").replace("&", "&&"))
        self.plot_pos.setTitle(t("plot_pos"), color="#79c0ff", size="9pt")
        self.plot_att.setTitle(t("plot_att"), color="#79c0ff", size="9pt")
        self._refresh_status_pill()

    def _update_backend_description(self) -> None:
        t = self.i18n.tr
        if self._backend_mode == BackendMode.MANUAL_SOFT_PX4:
            self.lbl_backend_desc.setText(t("desc_manual"))
        elif self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            self.lbl_backend_desc.setText(t("desc_mavlink"))
        else:
            self.lbl_backend_desc.setText(t("desc_sitl"))

    def _refresh_status_pill(self) -> None:
        t = self.i18n.tr
        if self._backend_mode == BackendMode.WSL2_PX4_SITL:
            if self.hil_bridge.connected:
                self.lbl_status_pill.setText("● " + t("status_sitl_ok"))
                self.lbl_status_pill.setStyleSheet(
                    "background-color: #132a1d; border: 1px solid #3fb950; border-radius: 11px; "
                    "padding: 3px 10px; color: #56d364; font-weight: 600; font-size: 11px;"
                )
            else:
                self.lbl_status_pill.setText("● " + t("status_sitl_wait"))
                self.lbl_status_pill.setStyleSheet(
                    "background-color: #2b2111; border: 1px solid #d29922; border-radius: 11px; "
                    "padding: 3px 10px; color: #e3b341; font-weight: 600; font-size: 11px;"
                )
        elif self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            self.lbl_status_pill.setText(f"● {t('status_mav')} [{self.mav_server.fsm.value}]")
            self.lbl_status_pill.setStyleSheet(
                "background-color: #1d1a35; border: 1px solid #a371f7; border-radius: 11px; "
                "padding: 3px 10px; color: #d2a8ff; font-weight: 600; font-size: 11px;"
            )
        else:
            key = "status_manual_fly" if self.quad.state.armed else "status_manual_ground"
            self.lbl_status_pill.setText("● " + t(key))
            self.lbl_status_pill.setStyleSheet(
                "background-color: #162235; border: 1px solid #2f81f7; border-radius: 11px; "
                "padding: 3px 10px; color: #79c0ff; font-weight: 600; font-size: 11px;"
            )

    # =========================================================================
    # Simulation Lifecycle & 3-Way Backend Switching
    # =========================================================================
    def _reload_sim(self, reset_buffers: bool = True) -> None:
        self.spec = get_airframe_spec(self._airframe_name)
        self.quad = Quad6DoF(self.spec)
        self.ctrl = SoftPX4Controller(self.spec)

        # Realistic default: spawn resting on the ground (DISARMED standby)
        self.quad.reset(pos_ned=np.array([1.0, 0.0, 0.0]), hover_init=False, armed=False)
        self.ctrl.reset(0.0)
        self._manual_landing = False

        if self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            self.mav_server.armed = False
            self.mav_server.fsm = FlightFSM.DISARMED

        self.backend.close()
        self.backend = MuJoCoVisualBackend(scene=self._scene_source, airframe=self._airframe_name)
        self.backend.sync_pose(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned)
        self.viewport.set_drone_pose_mj(ned_to_mujoco_pos(self.quad.state.pos_ned), self.quad.state.euler_rpy[2])
        self.viewport.bind_model(self.backend.mj_model, self.backend.mj_data)

        if reset_buffers:
            self._clear_telemetry_buffers()

        for bar in self._mot_bars:
            bar.setMaximum(int(self.spec.max_rot_velocity * 1.05))
            bar.setValue(0)

        self._configure_setpoint_widgets(self.cmb_mode.currentText(), preserve_values=False)
        self._refresh_status_pill()
        self.statusBar().showMessage(
            f"{self.spec.name} ({self.spec.px4_airframe_id}) | {self._scene_source}"
        )

    def _on_backend_changed(self) -> None:
        new_mode = BackendMode(str(self.cmb_backend.currentData()))
        if new_mode == self._backend_mode:
            return

        # Cleanly stop previous networking backend
        if self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            self.mav_server.stop()
        elif self._backend_mode == BackendMode.WSL2_PX4_SITL:
            self.hil_bridge.stop()

        self._backend_mode = new_mode
        is_manual = (new_mode == BackendMode.MANUAL_SOFT_PX4)
        self.grp_control.setEnabled(is_manual)
        self.wsl_box.setVisible(new_mode == BackendMode.WSL2_PX4_SITL)

        if new_mode == BackendMode.MAVLINK_SOFT_PX4:
            st = self.quad.state
            if st.armed and not st.on_ground:
                self.mav_server.armed = True
                self.mav_server.hold_pos_ned = st.pos_ned.copy()
                self.mav_server.hold_yaw = st.euler_rpy[2]
                self.mav_server.fsm = FlightFSM.HOLD
            else:
                self.mav_server.armed = False
                self.mav_server.fsm = FlightFSM.DISARMED
            self.mav_server.start()
        elif new_mode == BackendMode.WSL2_PX4_SITL:
            self.quad.reset(pos_ned=np.array([1.0, 0.0, 0.0]), hover_init=False, armed=False)
            self._clear_telemetry_buffers()
            self.hil_bridge.start()

        self._update_backend_description()
        self._refresh_status_pill()

    def _configure_setpoint_widgets(self, mode_str: str, preserve_values: bool = False) -> None:
        self._control_mode = ControlMode(mode_str)
        t = self.i18n.tr
        st = self.quad.state
        cfg = {
            "position": [
                (t("sp_north"), -20.0, 30.0, 0.25, float(st.pos_ned[0])),
                (t("sp_east"), -20.0, 20.0, 0.25, float(st.pos_ned[1])),
                (t("sp_down"), -12.0, -0.2, 0.20, float(min(st.pos_ned[2], -1.5))),
                (t("sp_yaw"), -180.0, 180.0, 5.0, float(math.degrees(st.euler_rpy[2]))),
            ],
            "velocity": [
                (t("sp_vx"), -8.0, 8.0, 0.25, 0.0),
                (t("sp_vy"), -8.0, 8.0, 0.25, 0.0),
                (t("sp_vz"), -3.0, 1.5, 0.20, 0.0),
                (t("sp_yawrate"), -120.0, 120.0, 5.0, 0.0),
            ],
            "attitude": [
                (t("sp_thrust"), 0.0, 1.0, 0.02, float(self.spec.hover_thrust_norm)),
                (t("sp_roll"), -45.0, 45.0, 2.0, 0.0),
                (t("sp_pitch"), -45.0, 45.0, 2.0, 0.0),
                (t("sp_yaw"), -180.0, 180.0, 5.0, float(math.degrees(st.euler_rpy[2]))),
            ],
            "ctbr": [
                (t("sp_c"), 0.0, float(self.spec.max_specific_thrust), 0.2, float(GRAVITY)),
                (t("sp_wx"), -180.0, 180.0, 5.0, 0.0),
                (t("sp_wy"), -180.0, 180.0, 5.0, 0.0),
                (t("sp_yawrate"), -120.0, 120.0, 5.0, 0.0),
            ],
        }[mode_str]

        for i, (label, lo, hi, step, val) in enumerate(cfg):
            self._sp_labels[i].setText(label)
            sp = self._sp_spins[i]
            sp.blockSignals(True)
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            if not preserve_values:
                sp.setValue(val)
            sp.blockSignals(False)
        self._on_setpoint_changed()

    def _on_setpoint_changed(self) -> None:
        v = [sp.value() for sp in self._sp_spins]
        if self._control_mode in (ControlMode.POSITION, ControlMode.VELOCITY):
            self._manual_action = np.array([v[0], v[1], v[2], math.radians(v[3])], dtype=np.float64)
        elif self._control_mode in (ControlMode.ATTITUDE, ControlMode.CTBR):
            self._manual_action = np.array(
                [v[0], math.radians(v[1]), math.radians(v[2]), math.radians(v[3])], dtype=np.float64
            )

    def _on_cam_button(self, mode: str) -> None:
        self.viewport.set_camera_mode(mode)
        self._sync_cam_buttons(mode)

    def _sync_cam_buttons(self, active_mode: str) -> None:
        for mode, btn in self._cam_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(mode == active_mode)
            btn.blockSignals(False)

    def _on_toggle_right_panel(self, visible: bool) -> None:
        self.right_panel.setVisible(visible)

    def _on_airframe_changed(self, name: str) -> None:
        self._airframe_name = name
        self._reload_sim(reset_buffers=True)

    def _on_scene_changed(self, name: str) -> None:
        self._scene_source = name
        self._reload_sim(reset_buffers=True)

    def _on_import_xml(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import MuJoCo Scene XML", "", "MuJoCo XML (*.xml)")
        if path:
            self._scene_source = path
            self._reload_sim(reset_buffers=True)

    def _on_mode_changed(self, mode_str: str) -> None:
        self._configure_setpoint_widgets(mode_str, preserve_values=False)

    def _on_speed_changed(self, idx: int) -> None:
        self._speed_mult = (1, 2, 5, 10)[idx]

    def _on_toggle_play(self) -> None:
        self._running = not self._running
        t = self.i18n.tr
        self.btn_play.setText(t("btn_pause") if self._running else t("btn_play"))

    def _on_quick_takeoff(self) -> None:
        self._manual_landing = False
        self.quad.state.crashed = False
        if self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            p = self.quad.state.pos_ned
            self.mav_server.armed = True
            self.mav_server.takeoff_target_ned = np.array([p[0], p[1], -1.5], dtype=np.float64)
            self.mav_server.hold_yaw = self.quad.state.euler_rpy[2]
            self.mav_server.fsm = FlightFSM.TAKEOFF
            self._refresh_status_pill()
            return
        if self._backend_mode == BackendMode.MANUAL_SOFT_PX4:
            self.quad.state.armed = True
            self.ctrl.reset(self.quad.state.euler_rpy[2])
            self.cmb_mode.setCurrentText("position")
            p = self.quad.state.pos_ned
            self._sp_spins[0].setValue(float(p[0]))
            self._sp_spins[1].setValue(float(p[1]))
            self._sp_spins[2].setValue(-1.5)
            self._refresh_status_pill()

    def _on_quick_hover(self) -> None:
        self._manual_landing = False
        if self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            p = self.quad.state.pos_ned
            self.mav_server.armed = True
            self.mav_server.hold_pos_ned = np.array([p[0], p[1], min(p[2], -0.5)], dtype=np.float64)
            self.mav_server.hold_yaw = self.quad.state.euler_rpy[2]
            self.mav_server.fsm = FlightFSM.HOLD
            self._refresh_status_pill()
            return
        if self._backend_mode == BackendMode.MANUAL_SOFT_PX4 and self.quad.state.armed:
            self.cmb_mode.setCurrentText("position")
            p = self.quad.state.pos_ned
            self._sp_spins[0].setValue(float(p[0]))
            self._sp_spins[1].setValue(float(p[1]))
            self._sp_spins[2].setValue(float(min(p[2], -0.4)))

    def _on_quick_land(self) -> None:
        if self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            self.mav_server.fsm = FlightFSM.LAND
            self._refresh_status_pill()
            return
        if self._backend_mode == BackendMode.MANUAL_SOFT_PX4 and self.quad.state.armed:
            self._manual_landing = True
            self.cmb_mode.setCurrentText("velocity")
            self._sp_spins[0].setValue(0.0)
            self._sp_spins[1].setValue(0.0)
            self._sp_spins[2].setValue(0.6)
            self._sp_spins[3].setValue(0.0)

    def _on_launch_wsl2_px4(self) -> None:
        _, msg = self.hil_bridge.launch_wsl2_px4_sitl(
            px4_dir_wsl=self.edit_wsl_path.text().strip() or "~/PX4-Autopilot",
            airframe=self._airframe_name,
        )
        self.statusBar().showMessage(msg)

    def _on_toggle_record(self, checked: bool) -> None:
        t = self.i18n.tr
        if checked:
            name = self.recorder.start(tag=f"{self._airframe_name}_{self._control_mode.value}", record_video=True)
            self.btn_record.setText(t("btn_stop_rec"))
            self.statusBar().showMessage(f"Recording: {name}")
        else:
            saved = self.recorder.stop()
            self.btn_record.setText(t("btn_record"))
            if saved:
                self.statusBar().showMessage(f"Saved: {saved}")

    # =========================================================================
    # Keyboard Flight (WASD / RF / QE)
    # =========================================================================
    def keyPressEvent(self, event: QKeyEvent) -> None:
        self._pressed_keys.add(event.key())
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        self._pressed_keys.discard(event.key())
        super().keyReleaseEvent(event)

    def _apply_keyboard_flight(self, dt_wall: float) -> None:
        if not self._pressed_keys or self._backend_mode != BackendMode.MANUAL_SOFT_PX4:
            return
        flight_keys = {Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D, Qt.Key_R, Qt.Key_F, Qt.Key_Q, Qt.Key_E}
        if not (self._pressed_keys & flight_keys):
            return
        # Auto-arm smoothly if user presses R (climb) from ground
        if not self.quad.state.armed:
            if Qt.Key_R in self._pressed_keys:
                self._on_quick_takeoff()
            return

        self._manual_landing = False
        if self._control_mode != ControlMode.POSITION:
            self.cmb_mode.setCurrentText("position")
        spd = 2.8 * dt_wall
        yaw_step_deg = 70.0 * dt_wall
        yaw = math.radians(self._sp_spins[3].value())
        fwd = (1.0 if Qt.Key_W in self._pressed_keys else 0.0) - (1.0 if Qt.Key_S in self._pressed_keys else 0.0)
        right = (1.0 if Qt.Key_D in self._pressed_keys else 0.0) - (1.0 if Qt.Key_A in self._pressed_keys else 0.0)
        down = (1.0 if Qt.Key_F in self._pressed_keys else 0.0) - (1.0 if Qt.Key_R in self._pressed_keys else 0.0)
        dyaw = (1.0 if Qt.Key_E in self._pressed_keys else 0.0) - (1.0 if Qt.Key_Q in self._pressed_keys else 0.0)

        dn = (fwd * math.cos(yaw) - right * math.sin(yaw)) * spd
        de = (fwd * math.sin(yaw) + right * math.cos(yaw)) * spd
        dd = down * (1.8 * dt_wall)
        self._sp_spins[0].setValue(self._sp_spins[0].value() + dn)
        self._sp_spins[1].setValue(self._sp_spins[1].value() + de)
        self._sp_spins[2].setValue(self._sp_spins[2].value() + dd)
        if abs(dyaw) > 0:
            ny = ((self._sp_spins[3].value() + dyaw * yaw_step_deg + 180.0) % 360.0) - 180.0
            self._sp_spins[3].setValue(ny)

    # =========================================================================
    # Smooth Decoupled 60 FPS Simulation / Render / Telemetry Loop
    # =========================================================================
    def _on_tick(self) -> None:
        now = time.perf_counter()
        dt_wall = min(max(now - self._last_wall, 0.001), 0.05)
        self._last_wall = now
        self._fps_ema = 0.88 * self._fps_ema + 0.12 * (1.0 / max(now - self._last_render_wall, 1e-4))
        self._last_render_wall = now

        self._apply_keyboard_flight(dt_wall)

        if self._running:
            dt_phys = 0.004  # 250 Hz RK4
            if self._backend_mode == BackendMode.WSL2_PX4_SITL:
                for _ in range(4):
                    sensors = self.quad.get_noisy_sensors()
                    u_motor, armed, ok = self.hil_bridge.exchange_step(self.quad.state, sensors)
                    if not ok:
                        break
                    self.quad.state.armed = armed
                    self.quad.step(u_motor, dt=dt_phys)
            else:
                self._phys_accum = min(self._phys_accum + dt_wall * self._speed_mult, 0.04 * self._speed_mult)
                max_steps = 25
                steps_done = 0
                while self._phys_accum >= dt_phys and steps_done < max_steps:
                    if self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
                        if steps_done % 5 == 0:
                            mode, act, armed = self.mav_server.poll(self.quad.state)
                            self._last_mav_cmd = (mode, act, armed)
                        mode, act, armed = getattr(self, "_last_mav_cmd", (ControlMode.MOTOR, np.zeros(4), False))
                        self.quad.state.armed = armed
                        u = self.ctrl.compute_motor_commands(self.quad.state, act, mode, dt_phys) if armed else np.zeros(4)
                    else:
                        # Manual Soft PX4: auto-disarm on ground after landing
                        if self._manual_landing and self.quad.state.on_ground and abs(self.quad.state.vel_ned[2]) < 0.15:
                            self.quad.state.armed = False
                            self._manual_landing = False
                        if self.quad.state.armed:
                            u = self.ctrl.compute_motor_commands(
                                self.quad.state, self._manual_action, self._control_mode, dt_phys
                            )
                        else:
                            u = np.zeros(4, dtype=np.float64)
                    self.quad.step(u, dt=dt_phys)
                    self._phys_accum -= dt_phys
                    steps_done += 1

        st = self.quad.state
        self.backend.sync_pose(st.pos_ned, st.quat_frd_to_ned)
        contacts = self.backend.get_collision_contacts(ignore_floor=True)
        collided = len(contacts) > 0
        hits = [str(c["obstacle"]) for c in contacts]

        # Real physical collision bounce + crash disarm (just like Gazebo / real flight!)
        if collided and self.chk_crash.isChecked():
            primary = max(contacts, key=lambda c: float(c["penetration_m"]))
            self.quad.apply_collision_impulse(
                normal_ned=primary["normal_ned"],
                penetration_m=float(primary["penetration_m"]),
                restitution=0.35,
                crash_disarm=True,
            )
            if self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
                self.mav_server.armed = False
                self.mav_server.fsm = FlightFSM.DISARMED
            st = self.quad.state
            self.backend.sync_pose(st.pos_ned, st.quat_frd_to_ned)

        self.viewport.set_drone_pose_mj(ned_to_mujoco_pos(st.pos_ned), st.euler_rpy[2])

        # Update HUD (display true AGL height above ground = 0.00m when landed!)
        t = self.i18n.tr
        r, p, y = (math.degrees(a) for a in st.euler_rpy)
        spd = float(np.linalg.norm(st.vel_ned))
        agl = max(0.0, -float(st.pos_ned[2]) - self.spec.landing_gear_height)
        if self._backend_mode == BackendMode.WSL2_PX4_SITL:
            link_str = f"WSL2 SITL ({self.hil_bridge.peer_label})"
        elif self._backend_mode == BackendMode.MAVLINK_SOFT_PX4:
            link_str = f"MAVLink :14540 [{self.mav_server.fsm.value}]"
        else:
            link_str = f"SoftPX4 [{self._control_mode.value.upper()}]"

        if st.crashed:
            state_str = f"{t('hud_crashed')}" + (f" [{hits[0]}]" if hits else "")
        elif collided:
            state_str = f"{t('hud_hit')} ({hits[0]})"
        elif not st.armed:
            state_str = t("hud_ground")
        else:
            state_str = t("hud_clear")

        hud = [
            f"HeavenJo | {self.spec.name.upper()} | {self._speed_mult}× | {self._fps_ema:4.1f} {t('hud_fps')}",
            f"{t('hud_link')}: {link_str}",
            f"{t('hud_pos')}: [{st.pos_ned[0]:+6.2f}, {st.pos_ned[1]:+6.2f}, {st.pos_ned[2]:+6.2f}] m",
            f"{t('hud_vel')}: {spd:5.2f} m/s | {t('hud_alt')}: {agl:5.2f} m",
            f"{t('hud_rpy')}: [{r:+6.1f}, {p:+6.1f}, {y:+6.1f}] deg",
            f"{t('hud_col')}: {state_str} | {t('hud_bat')}: {st.battery_voltage:.1f}V",
        ]
        self.viewport.set_hud_lines(hud)
        frame = self.viewport.render_frame()

        if self.recorder.recording:
            self.recorder.add_sample(st, frame_rgb=frame)

        # Decoupled 10 Hz Unified Single-Context FPV RGB + Metric Depth (100% resize-safe!)
        if self.right_panel.isVisible() and self.chk_vision.isChecked() and (now - self._last_vision_wall) >= 0.10:
            self._last_vision_wall = now
            res = self.viewport.render_fpv_rgb_and_depth(max_depth_m=10.0)
            if res is not None:
                fpv_rgb, raw_d = res
                self.lbl_fpv.set_rgb_array(fpv_rgb)
                self.lbl_depth.set_rgb_array(_depth_to_rgb(raw_d))

        # Decoupled 10 Hz Telemetry Curves + Rotor Gauges + Status Pill
        if self.right_panel.isVisible() and (now - self._last_plot_wall) >= 0.10:
            self._last_plot_wall = now
            self._update_telemetry(st, r, p, y)
            self._refresh_status_pill()

    def _clear_telemetry_buffers(self) -> None:
        self._t_buf.clear()
        for d in self._pos_buf:
            d.clear()
        for d in self._rpy_buf:
            d.clear()

    def _update_telemetry(self, st, roll_d: float, pitch_d: float, yaw_d: float) -> None:
        for i, bar in enumerate(self._mot_bars):
            bar.setValue(int(round(st.motor_omega[i])))

        if self._t_buf and st.sim_time < self._t_buf[-1]:
            self._clear_telemetry_buffers()

        self._t_buf.append(st.sim_time)
        self._pos_buf[0].append(st.pos_ned[0])
        self._pos_buf[1].append(st.pos_ned[1])
        self._pos_buf[2].append(max(0.0, -float(st.pos_ned[2]) - self.spec.landing_gear_height))
        self._rpy_buf[0].append(roll_d)
        self._rpy_buf[1].append(pitch_d)
        self._rpy_buf[2].append(yaw_d)

        t_arr = np.fromiter(self._t_buf, dtype=np.float64)
        self._c_pn.setData(t_arr, np.fromiter(self._pos_buf[0], dtype=np.float64))
        self._c_pe.setData(t_arr, np.fromiter(self._pos_buf[1], dtype=np.float64))
        self._c_alt.setData(t_arr, np.fromiter(self._pos_buf[2], dtype=np.float64))
        self._c_r.setData(t_arr, np.fromiter(self._rpy_buf[0], dtype=np.float64))
        self._c_p.setData(t_arr, np.fromiter(self._rpy_buf[1], dtype=np.float64))
        self._c_y.setData(t_arr, np.fromiter(self._rpy_buf[2], dtype=np.float64))

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.recorder.stop()
        self.mav_server.stop()
        self.hil_bridge.stop()
        self.viewport.close_renderer()
        self.backend.close()
        super().closeEvent(event)
