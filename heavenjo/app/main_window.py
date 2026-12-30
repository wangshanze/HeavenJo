"""HeavenJo Desktop Studio — Sleek Bilingual (中/EN) High-FPS Aerospace Cockpit.

Features:
  - Zero blank space edge-to-edge 3-column layout with collapsible right telemetry panel
  - Full live bilingual switching: 双语 (中/EN) | 中文 | English
  - Smooth ~45-60 FPS decoupled physics/rendering/plotting cadence (no Qt UI stalls!)
  - Real analytical mouse Orbit / Pan / Zoom + Follow-Drone mode + WASD/RF/QE keyboard flight
  - Built-in Soft PX4, MAVLink UDP :14540, and one-click WSL2 PX4 SITL TCP :4560 lockstep
"""

from __future__ import annotations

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
QPushButton#btnSitl:checked {
    background-color: #238636;
    border-color: #3fb950;
    color: #ffffff;
}
QPushButton#btnRecord:checked {
    background-color: #da3633;
    border-color: #f85149;
    color: #ffffff;
}
QPushButton#btnCamPill {
    padding: 4px 10px;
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
QProgressBar::chunk {
    background-color: #2f81f7;
    border-radius: 3px;
}
QStatusBar {
    background-color: #11161f;
    border-top: 1px solid #212836;
    color: #8b949e;
    font-size: 11px;
}
"""


def _depth_to_rgb(depth_m: np.ndarray, max_m: float = 10.0) -> np.ndarray:
    """Convert metric depth (H, W) into a crisp turbo-like RGB preview (H, W, 3) uint8."""
    norm = np.clip(depth_m / max(max_m, 1e-3), 0.0, 1.0)
    inv = 1.0 - norm
    r = np.clip(1.5 - np.abs(2.0 * inv - 1.5), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(2.0 * inv - 1.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(2.0 * inv - 0.5), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class _AspectImageLabel(QLabel):
    """Expanding preview label that fills its allocated cell cleanly with no blank side gap."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setMinimumSize(110, 88)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setFixedHeight(108)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(
            "background-color: #0d121a; border: 1px solid #212836; border-radius: 6px; color: #6e7681;"
        )

    def set_rgb_array(self, rgb: np.ndarray) -> None:
        h, w, _ = rgb.shape
        qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.width() - 4, self.height() - 4, Qt.KeepAspectRatio, Qt.FastTransformation
        )
        self.setPixmap(pix)


class HeavenJoMainWindow(QMainWindow):
    """Main desktop cockpit window for HeavenJo Studio."""

    def __init__(self, airframe: str = "x500", scene: str = "slalom_tilted_gap", lang: str = "dual"):
        super().__init__()
        self.i18n = Translator(lang)
        self.resize(1360, 800)
        self.setStyleSheet(STUDIO_STYLESHEET)

        # Core simulation state
        self._airframe_name = airframe
        self._scene_source: str = scene
        self.spec = get_airframe_spec(airframe)
        self.quad = Quad6DoF(self.spec)
        self.ctrl = SoftPX4Controller(self.spec)
        self.backend = MuJoCoVisualBackend(scene=scene, airframe=airframe, rgb_size=(160, 160), depth_size=(48, 64))

        # Networking & recording
        self.mav_server = VirtualPX4Server(client_host="127.0.0.1", client_port=14540, server_port=14580)
        self.hil_bridge = PX4HILBridge(PX4HILConfig(transport="tcp", tcp_host="0.0.0.0", tcp_port=4560))
        self.recorder = FlightRecorder(Path.cwd() / "recordings")

        # Runtime flags
        self._running = True
        self._use_mavlink_udp = False
        self._use_wsl2_sitl = False
        self._control_mode = ControlMode.POSITION
        self._manual_action = np.array([1.0, 0.0, -1.5, 0.0], dtype=np.float64)
        self._speed_mult = 1
        self._pressed_keys: set[int] = set()

        # Frame-pacing & FPS tracking (smooth decoupled cadence!)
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

        # Smooth ~60 FPS timer (16 ms) with non-blocking decoupled physics/vision/plot cadences
        self._timer = QTimer(self)
        self._timer.setInterval(16)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # =========================================================================
    # UI Construction (Zero Blank Space, Edge-to-Edge Aerospace Cockpit)
    # =========================================================================
    def _build_ui(self) -> None:
        root = QWidget(self)
        root_v = QVBoxLayout(root)
        root_v.setContentsMargins(0, 0, 0, 0)
        root_v.setSpacing(0)
        self.setCentralWidget(root)

        # --- 1. Top Header Bar (compact to fit cleanly on 1080p/150% HiDPI laptops) ---
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(44)
        top_h = QHBoxLayout(top_bar)
        top_h.setContentsMargins(10, 5, 10, 5)
        top_h.setSpacing(6)

        self.lbl_brand = QLabel("✦ HeavenJo")
        self.lbl_brand.setStyleSheet("font-size: 15px; font-weight: 700; color: #58a6ff; background: transparent;")
        self.lbl_tag = QLabel()
        self.lbl_tag.setVisible(False)
        top_h.addWidget(self.lbl_brand)
        top_h.addSpacing(6)

        # Transport controls right in header
        self.btn_play = QPushButton()
        self.btn_play.setObjectName("btnPrimary")
        self.btn_play.clicked.connect(self._on_toggle_play)
        self.btn_reset = QPushButton()
        self.btn_reset.clicked.connect(lambda: self._reload_sim(reset_buffers=True))
        self.btn_takeoff = QPushButton()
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
        self.cmb_speed.setFixedWidth(64)
        self.cmb_speed.currentIndexChanged.connect(self._on_speed_changed)
        top_h.addWidget(self.lbl_speed)
        top_h.addWidget(self.cmb_speed)

        top_h.addStretch(1)

        # Backend Status Pill
        self.lbl_status_pill = QLabel()
        self.lbl_status_pill.setStyleSheet(
            "background-color: #162235; border: 1px solid #2f81f7; border-radius: 11px; "
            "padding: 3px 10px; color: #79c0ff; font-weight: 600; font-size: 11px;"
        )
        top_h.addWidget(self.lbl_status_pill)

        # Toggle Right Telemetry Panel
        self.btn_toggle_right = QPushButton()
        self.btn_toggle_right.setCheckable(True)
        self.btn_toggle_right.setChecked(True)
        self.btn_toggle_right.toggled.connect(self._on_toggle_right_panel)
        top_h.addWidget(self.btn_toggle_right)

        # Bilingual Switcher (双语 | 中文 | EN)
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItem("双语 中/EN", "dual")
        self.cmb_lang.addItem("中文", "zh")
        self.cmb_lang.addItem("English", "en")
        self.cmb_lang.setFixedWidth(104)
        idx = self.cmb_lang.findData(self.i18n.mode)
        if idx >= 0:
            self.cmb_lang.setCurrentIndex(idx)
        self.cmb_lang.currentIndexChanged.connect(self._on_language_changed)
        top_h.addWidget(self.cmb_lang)

        root_v.addWidget(top_bar)

        # --- 2. Main 3-Column Splitter (fills 100% remaining space edge-to-edge) ---
        self.splitter = QSplitter(Qt.Horizontal, root)
        self.splitter.setChildrenCollapsible(False)
        root_v.addWidget(self.splitter, 1)

        # ==== LEFT INSPECTOR ====
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        left_scroll.setMinimumWidth(255)
        left_scroll.setMaximumWidth(320)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(8, 6, 8, 8)
        left_layout.setSpacing(6)

        # Card 1: Airframe & Scene
        self.grp_env = QGroupBox()
        f_env = QFormLayout(self.grp_env)
        f_env.setSpacing(7)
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

        # Card 2: Flight Backend & PX4 Link
        self.grp_backend = QGroupBox()
        v_net = QVBoxLayout(self.grp_backend)
        v_net.setSpacing(7)

        self.btn_mavlink = QPushButton()
        self.btn_mavlink.setCheckable(True)
        self.btn_mavlink.toggled.connect(self._on_toggle_mavlink)
        v_net.addWidget(self.btn_mavlink)

        self.btn_sitl = QPushButton()
        self.btn_sitl.setObjectName("btnSitl")
        self.btn_sitl.setCheckable(True)
        self.btn_sitl.toggled.connect(self._on_toggle_wsl2_sitl)
        v_net.addWidget(self.btn_sitl)

        wsl_row = QHBoxLayout()
        self.edit_wsl_path = QLineEdit("~/PX4-Autopilot")
        self.btn_launch_wsl = QPushButton()
        self.btn_launch_wsl.clicked.connect(self._on_launch_wsl2_px4)
        wsl_row.addWidget(self.edit_wsl_path, 1)
        wsl_row.addWidget(self.btn_launch_wsl)
        v_net.addLayout(wsl_row)
        left_layout.addWidget(self.grp_backend)

        # Card 3: Control Mode & Setpoints
        self.grp_control = QGroupBox()
        f_ctrl = QFormLayout(self.grp_control)
        f_ctrl.setSpacing(7)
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

        # ==== CENTER 3D STAGE (100% edge-to-edge MuJoCo Viewport + Camera Bar) ====
        center_box = QWidget()
        center_v = QVBoxLayout(center_box)
        center_v.setContentsMargins(0, 0, 0, 0)
        center_v.setSpacing(0)

        self.viewport = MuJoCoViewportWidget(center_box)
        self.viewport.cameraModeChanged.connect(self._sync_cam_buttons)
        center_v.addWidget(self.viewport, 1)

        # Sleek Bottom Camera Switcher Bar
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

        center_v.addWidget(cam_bar)
        self.splitter.addWidget(center_box)

        # ==== RIGHT TELEMETRY & VISION PANEL (Expands cleanly, zero right blank!) ====
        self.right_panel = QWidget()
        self.right_panel.setMinimumWidth(330)
        right_v = QVBoxLayout(self.right_panel)
        right_v.setContentsMargins(8, 8, 10, 10)
        right_v.setSpacing(8)

        # Vision Card (FPV RGB + D435i Depth filling 50% / 50% edge-to-edge)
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

        # Compact 2x2 Rotor Live Bar Gauges (saves vertical space so plots stay spacious!)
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

        # 2 Crisp High-Performance PyQtGraph Charts (antialias=False -> 5x faster!)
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
        self.splitter.setSizes([275, 725, 360])

        self.setStatusBar(QStatusBar(self))

    # =========================================================================
    # Bilingual Language Application
    # =========================================================================
    def _on_language_changed(self) -> None:
        self.i18n.mode = str(self.cmb_lang.currentData())
        self._apply_language()
        self._configure_setpoint_widgets(self.cmb_mode.currentText(), preserve_values=True)

    def _apply_language(self) -> None:
        t = self.i18n.tr
        self.setWindowTitle(t("app_title", compact=True))
        self.lbl_tag.setText(t("tagline"))
        self.btn_play.setText(t("btn_pause", compact=True) if self._running else t("btn_play", compact=True))
        self.btn_reset.setText(t("btn_reset", compact=True))
        self.btn_takeoff.setText(t("btn_takeoff", compact=True))
        self.btn_hover.setText(t("btn_hover", compact=True))
        self.btn_land.setText(t("btn_land", compact=True))
        self.btn_record.setText(t("btn_stop_rec", compact=True) if self.recorder.recording else t("btn_record", compact=True))
        self.lbl_speed.setText(t("lbl_speed", compact=True))
        self.btn_toggle_right.setText(t("btn_toggle_right", compact=True))

        # Escape & as && for Qt QGroupBox titles
        self.grp_env.setTitle(t("grp_env").replace("&", "&&"))
        self.lbl_airframe.setText(t("lbl_airframe", compact=True) + ":")
        self.lbl_scene.setText(t("lbl_scene", compact=True) + ":")
        self.btn_import.setText(t("btn_import_xml", compact=True))

        self.grp_backend.setTitle(t("grp_backend").replace("&", "&&"))
        self.btn_mavlink.setText(t("btn_mavlink", compact=True))
        self.btn_sitl.setText(t("btn_sitl", compact=True))
        self.btn_launch_wsl.setText(t("btn_launch_wsl", compact=True))

        self.grp_control.setTitle(t("grp_control").replace("&", "&&"))
        self.lbl_ctrl_mode.setText(t("lbl_ctrl_mode", compact=True) + ":")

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
            btn.setText(t(cam_keys[mode], compact=True))
        self.btn_focus.setText(t("btn_focus", compact=True))
        self.chk_collision.setText(t("chk_collision", compact=True))
        # Keep bottom-left hint single-line & crisp
        from .i18n import STRINGS
        zh_h, en_h = STRINGS["viewport_hint"]
        self.viewport.set_footer_hint(en_h if self.i18n.mode == "en" else zh_h)

        self.grp_vision.setTitle(t("grp_vision").replace("&", "&&"))
        self.chk_vision.setText(t("chk_vision", compact=True))
        self.lbl_fpv_title.setText(t("lbl_fpv", compact=True))
        self.lbl_depth_title.setText(t("lbl_depth", compact=True))
        self.grp_motors.setTitle(t("grp_motors").replace("&", "&&"))
        self.plot_pos.setTitle(t("plot_pos", compact=True), color="#79c0ff", size="9pt")
        self.plot_att.setTitle(t("plot_att", compact=True), color="#79c0ff", size="9pt")

        self._refresh_status_pill()

    def _refresh_status_pill(self) -> None:
        t = self.i18n.tr
        if self._use_wsl2_sitl:
            if self.hil_bridge.connected:
                self.lbl_status_pill.setText("● " + t("status_sitl_ok", compact=True))
                self.lbl_status_pill.setStyleSheet(
                    "background-color: #132a1d; border: 1px solid #3fb950; border-radius: 11px; "
                    "padding: 3px 10px; color: #56d364; font-weight: 600; font-size: 11px;"
                )
            else:
                self.lbl_status_pill.setText("● " + t("status_sitl_wait", compact=True))
                self.lbl_status_pill.setStyleSheet(
                    "background-color: #2b2111; border: 1px solid #d29922; border-radius: 11px; "
                    "padding: 3px 10px; color: #e3b341; font-weight: 600; font-size: 11px;"
                )
        elif self._use_mavlink_udp:
            self.lbl_status_pill.setText(f"● {t('status_mav', compact=True)} [{self.mav_server.fsm.value}]")
            self.lbl_status_pill.setStyleSheet(
                "background-color: #1d1a35; border: 1px solid #a371f7; border-radius: 11px; "
                "padding: 3px 10px; color: #d2a8ff; font-weight: 600; font-size: 11px;"
            )
        else:
            self.lbl_status_pill.setText("● " + t("status_soft", compact=True))
            self.lbl_status_pill.setStyleSheet(
                "background-color: #162235; border: 1px solid #2f81f7; border-radius: 11px; "
                "padding: 3px 10px; color: #79c0ff; font-weight: 600; font-size: 11px;"
            )

    # =========================================================================
    # Simulation Lifecycle & Control Callbacks
    # =========================================================================
    def _reload_sim(self, reset_buffers: bool = True) -> None:
        self.spec = get_airframe_spec(self._airframe_name)
        self.quad = Quad6DoF(self.spec)
        self.ctrl = SoftPX4Controller(self.spec)
        self.quad.reset(pos_ned=np.array([1.0, 0.0, -1.5]), hover_init=True, armed=True)
        self.ctrl.reset(0.0)

        self.backend.close()
        self.backend = MuJoCoVisualBackend(
            scene=self._scene_source, airframe=self._airframe_name, rgb_size=(160, 160), depth_size=(48, 64)
        )
        self.backend.sync_pose(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned)
        self.viewport.set_drone_pos_mj(ned_to_mujoco_pos(self.quad.state.pos_ned))
        self.viewport.bind_model(self.backend.mj_model, self.backend.mj_data)

        if reset_buffers:
            self._t_buf.clear()
            for d in self._pos_buf:
                d.clear()
            for d in self._rpy_buf:
                d.clear()

        for bar in self._mot_bars:
            bar.setMaximum(int(self.spec.max_rot_velocity * 1.05))

        self._manual_action = np.array([1.0, 0.0, -1.5, 0.0], dtype=np.float64)
        self._configure_setpoint_widgets(self.cmb_mode.currentText(), preserve_values=False)
        self.statusBar().showMessage(
            f"Loaded {self.spec.name} ({self.spec.px4_airframe_id}) | Scene: {self._scene_source}"
        )

    def _configure_setpoint_widgets(self, mode_str: str, preserve_values: bool = False) -> None:
        self._control_mode = ControlMode(mode_str)
        t = self.i18n.tr
        st = self.quad.state
        cfg = {
            "position": [
                (t("sp_north", compact=True), -20.0, 30.0, 0.25, float(st.pos_ned[0])),
                (t("sp_east", compact=True), -20.0, 20.0, 0.25, float(st.pos_ned[1])),
                (t("sp_down", compact=True), -12.0, -0.2, 0.20, float(st.pos_ned[2])),
                (t("sp_yaw", compact=True), -180.0, 180.0, 5.0, float(math.degrees(st.euler_rpy[2]))),
            ],
            "velocity": [
                (t("sp_vx", compact=True), -8.0, 8.0, 0.25, 0.0),
                (t("sp_vy", compact=True), -8.0, 8.0, 0.25, 0.0),
                (t("sp_vz", compact=True), -3.0, 1.5, 0.20, 0.0),
                (t("sp_yawrate", compact=True), -120.0, 120.0, 5.0, 0.0),
            ],
            "attitude": [
                (t("sp_thrust", compact=True), 0.0, 1.0, 0.02, float(self.spec.hover_throttle)),
                (t("sp_roll", compact=True), -45.0, 45.0, 2.0, 0.0),
                (t("sp_pitch", compact=True), -45.0, 45.0, 2.0, 0.0),
                (t("sp_yaw", compact=True), -180.0, 180.0, 5.0, float(math.degrees(st.euler_rpy[2]))),
            ],
            "ctbr": [
                (t("sp_c", compact=True), 0.0, float(self.spec.max_specific_thrust), 0.2, float(GRAVITY)),
                (t("sp_wx", compact=True), -180.0, 180.0, 5.0, 0.0),
                (t("sp_wy", compact=True), -180.0, 180.0, 5.0, 0.0),
                (t("sp_yawrate", compact=True), -120.0, 120.0, 5.0, 0.0),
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
        self.btn_play.setText(t("btn_pause", compact=True) if self._running else t("btn_play", compact=True))

    def _on_quick_takeoff(self) -> None:
        self.quad.state.armed = True
        if self._use_mavlink_udp:
            p = self.quad.state.pos_ned
            self.mav_server.armed = True
            self.mav_server.takeoff_target_ned = np.array([p[0], p[1], -1.5], dtype=np.float64)
            self.mav_server.hold_yaw = self.quad.state.euler_rpy[2]
            self.mav_server.fsm = FlightFSM.TAKEOFF
            self._refresh_status_pill()
            return
        self.cmb_mode.setCurrentText("position")
        p = self.quad.state.pos_ned
        self._sp_spins[0].setValue(float(p[0]))
        self._sp_spins[1].setValue(float(p[1]))
        self._sp_spins[2].setValue(-1.5)

    def _on_quick_hover(self) -> None:
        if self._use_mavlink_udp:
            p = self.quad.state.pos_ned
            self.mav_server.armed = True
            self.mav_server.hold_pos_ned = np.array([p[0], p[1], min(p[2], -0.5)], dtype=np.float64)
            self.mav_server.hold_yaw = self.quad.state.euler_rpy[2]
            self.mav_server.fsm = FlightFSM.HOLD
            self._refresh_status_pill()
            return
        self.cmb_mode.setCurrentText("position")
        p = self.quad.state.pos_ned
        self._sp_spins[0].setValue(float(p[0]))
        self._sp_spins[1].setValue(float(p[1]))
        self._sp_spins[2].setValue(float(min(p[2], -0.4)))

    def _on_quick_land(self) -> None:
        if self._use_mavlink_udp:
            self.mav_server.fsm = FlightFSM.LAND
            self._refresh_status_pill()
            return
        self.cmb_mode.setCurrentText("velocity")
        self._sp_spins[0].setValue(0.0)
        self._sp_spins[1].setValue(0.0)
        self._sp_spins[2].setValue(0.6)
        self._sp_spins[3].setValue(0.0)

    def _on_toggle_mavlink(self, checked: bool) -> None:
        if checked and self._use_wsl2_sitl:
            self.btn_sitl.setChecked(False)
        self._use_mavlink_udp = checked
        if checked:
            # Keep drone smoothly hovering in HOLD instead of suddenly disarming mid-air!
            st = self.quad.state
            if st.armed and not st.on_ground:
                self.mav_server.armed = True
                self.mav_server.hold_pos_ned = st.pos_ned.copy()
                self.mav_server.hold_yaw = st.euler_rpy[2]
                self.mav_server.fsm = FlightFSM.HOLD
            self.mav_server.start()
            self.statusBar().showMessage(
                "虚拟 PX4 MAVLink :14540 已开启 — 保持悬停等待 pymavlink 脚本接入 (udpin:0.0.0.0:14540)"
            )
        else:
            self.mav_server.stop()
            # Re-arm cleanly for manual Soft PX4 flight when leaving MAVLink mode
            self.quad.state.armed = True
        self._refresh_status_pill()

    def _on_toggle_wsl2_sitl(self, checked: bool) -> None:
        if checked and self._use_mavlink_udp:
            self.btn_mavlink.setChecked(False)
        self._use_wsl2_sitl = checked
        if checked:
            self.quad.reset(pos_ned=np.array([1.0, 0.0, 0.0]), hover_init=False, armed=False)
            self._clear_telemetry_buffers()
            self.hil_bridge.start()
            self.statusBar().showMessage("WSL2 PX4 SITL TCP :4560 listening (Lockstep mode)")
        else:
            self.hil_bridge.stop()
            self.quad.state.armed = True
            self.statusBar().showMessage("Returned to Built-in Soft PX4")
        self._refresh_status_pill()

    def _on_launch_wsl2_px4(self) -> None:
        if not self._use_wsl2_sitl:
            self.btn_sitl.setChecked(True)
        _, msg = self.hil_bridge.launch_wsl2_px4_sitl(
            px4_dir_wsl=self.edit_wsl_path.text().strip() or "~/PX4-Autopilot",
            airframe=self._airframe_name,
        )
        self.statusBar().showMessage(msg)

    def _on_toggle_record(self, checked: bool) -> None:
        t = self.i18n.tr
        if checked:
            name = self.recorder.start(tag=f"{self._airframe_name}_{self._control_mode.value}", record_video=True)
            self.btn_record.setText(t("btn_stop_rec", compact=True))
            self.statusBar().showMessage(f"Recording: {name}")
        else:
            saved = self.recorder.stop()
            self.btn_record.setText(t("btn_record", compact=True))
            if saved:
                self.statusBar().showMessage(f"Saved: {saved}")

    # =========================================================================
    # Smooth Keyboard Flight (WASD / RF / QE)
    # =========================================================================
    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key_F and not (event.modifiers() & Qt.ControlModifier) and not self._pressed_keys:
            pass
        self._pressed_keys.add(event.key())
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        self._pressed_keys.discard(event.key())
        super().keyReleaseEvent(event)

    def _apply_keyboard_flight(self, dt_wall: float) -> None:
        if not self._pressed_keys or self._use_mavlink_udp or self._use_wsl2_sitl:
            return
        flight_keys = {Qt.Key_W, Qt.Key_S, Qt.Key_A, Qt.Key_D, Qt.Key_R, Qt.Key_F, Qt.Key_Q, Qt.Key_E}
        if not (self._pressed_keys & flight_keys):
            return
        # Move position setpoint smoothly in drone's yaw heading frame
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
            if self._use_wsl2_sitl:
                for _ in range(4):
                    sensors = self.quad.get_noisy_sensors()
                    u_motor, armed, ok = self.hil_bridge.exchange_step(self.quad.state, sensors)
                    if not ok:
                        break
                    self.quad.state.armed = armed
                    self.quad.step(u_motor, dt=dt_phys)
            else:
                self._phys_accum = min(self._phys_accum + dt_wall * self._speed_mult, 0.04 * self._speed_mult)
                # Cap max substeps per UI frame so UI stays silky smooth even at 10x speed
                max_steps = 25
                steps_done = 0
                while self._phys_accum >= dt_phys and steps_done < max_steps:
                    if self._use_mavlink_udp:
                        if steps_done % 5 == 0:
                            mode, act, armed = self.mav_server.poll(self.quad.state)
                            self._last_mav_cmd = (mode, act, armed)
                        mode, act, armed = getattr(self, "_last_mav_cmd", (ControlMode.MOTOR, np.zeros(4), False))
                        self.quad.state.armed = armed
                        u = self.ctrl.compute_motor_commands(self.quad.state, act, mode, dt_phys) if armed else np.zeros(4)
                    else:
                        u = self.ctrl.compute_motor_commands(
                            self.quad.state, self._manual_action, self._control_mode, dt_phys
                        )
                    self.quad.step(u, dt=dt_phys)
                    self._phys_accum -= dt_phys
                    steps_done += 1

        st = self.quad.state
        self.backend.sync_pose(st.pos_ned, st.quat_frd_to_ned)
        self.viewport.set_drone_pos_mj(ned_to_mujoco_pos(st.pos_ned))
        collided, hits = self.backend.check_collision(ignore_floor=True)

        # Update HUD
        t = self.i18n.tr
        r, p, y = (math.degrees(a) for a in st.euler_rpy)
        spd = float(np.linalg.norm(st.vel_ned))
        link_str = (
            f"WSL2 SITL ({self.hil_bridge.peer_label})"
            if self._use_wsl2_sitl
            else (f"MAVLink [{self.mav_server.fsm.value}]" if self._use_mavlink_udp else f"SoftPX4 [{self._control_mode.value.upper()}]")
        )
        col_str = f"{t('hud_hit', compact=True)} ({hits[0]})" if collided else t("hud_clear", compact=True)
        hud = [
            f"HeavenJo | {self.spec.name.upper()} | {self._speed_mult}× | {self._fps_ema:4.1f} {t('hud_fps', compact=True)}",
            f"{t('hud_link', compact=True)}: {link_str}",
            f"{t('hud_pos', compact=True)} : [{st.pos_ned[0]:+6.2f}, {st.pos_ned[1]:+6.2f}, {st.pos_ned[2]:+6.2f}] m",
            f"{t('hud_vel', compact=True)} : {spd:5.2f} m/s | {t('hud_alt', compact=True)}: {-st.pos_ned[2]:5.2f} m",
            f"{t('hud_rpy', compact=True)} : [{r:+6.1f}, {p:+6.1f}, {y:+6.1f}] deg",
            f"{t('hud_col', compact=True)} : {col_str} | {t('hud_bat', compact=True)}: {st.battery_voltage:.1f}V",
        ]
        self.viewport.set_hud_lines(hud)
        frame = self.viewport.render_frame()

        if self.recorder.recording:
            self.recorder.add_sample(st, frame_rgb=frame)

        # Decoupled 10 Hz Vision Preview (only when right panel & preview toggle are active!)
        if self.right_panel.isVisible() and self.chk_vision.isChecked() and (now - self._last_vision_wall) >= 0.10:
            self._last_vision_wall = now
            fpv_rgb = self.backend.render_rgb("fpv_cam")
            self.lbl_fpv.set_rgb_array(fpv_rgb)
            raw_d, _ = self.backend.render_depth("fpv_cam")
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

        # Guard against backward time jumps on reset/mode switch
        if self._t_buf and st.sim_time < self._t_buf[-1]:
            self._clear_telemetry_buffers()

        self._t_buf.append(st.sim_time)
        self._pos_buf[0].append(st.pos_ned[0])
        self._pos_buf[1].append(st.pos_ned[1])
        self._pos_buf[2].append(-st.pos_ned[2])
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
