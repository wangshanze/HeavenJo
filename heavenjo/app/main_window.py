"""HeavenJo Desktop Main Window (PySide6 + MuJoCo + PyQtGraph + MAVLink / WSL2 SITL).

Shares the EXACT same `Quad6DoF` + `SoftPX4Controller` + `MuJoCoVisualBackend` engine
used by headless RL/VLA/JEPA training.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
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
from heavenjo.mavlink import FlightFSM, PX4HILBridge, PX4HILConfig, VirtualPX4Server
from heavenjo.sim import BUILTIN_SCENES, MuJoCoVisualBackend
from .recorder import FlightRecorder
from .viewport import MuJoCoViewportWidget


DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #0d1117;
    color: #e6edf3;
    font-family: "Segoe UI", "Microsoft YaHei UI", sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #30363d;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 8px;
    font-weight: 600;
    color: #79c0ff;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
}
QPushButton {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 5px;
    padding: 6px 10px;
    color: #e6edf3;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #58a6ff;
}
QPushButton:checked {
    background-color: #1f6feb;
    border-color: #58a6ff;
    color: #ffffff;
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
QComboBox, QDoubleSpinBox, QLineEdit {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 4px;
    padding: 4px 6px;
    color: #e6edf3;
}
QStatusBar {
    background-color: #161b22;
    border-top: 1px solid #30363d;
    color: #8b949e;
}
"""


def _depth_to_rgb(depth_m: np.ndarray, max_m: float = 10.0) -> np.ndarray:
    """Convert metric depth (H, W) into a crisp turbo-like RGB preview (H, W, 3) uint8."""
    norm = np.clip(depth_m / max(max_m, 1e-3), 0.0, 1.0)
    inv = 1.0 - norm  # Closer obstacles brighter/warmer
    r = np.clip(1.5 - np.abs(2.0 * inv - 1.5), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(2.0 * inv - 1.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(2.0 * inv - 0.5), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


class HeavenJoMainWindow(QMainWindow):
    """Main desktop cockpit window for HeavenJo."""

    def __init__(self, airframe: str = "x500", scene: str = "slalom_tilted_gap"):
        super().__init__()
        self.setWindowTitle("HeavenJo — Accelerated MuJoCo Quadrotor Studio")
        self.resize(1440, 860)
        self.setStyleSheet(DARK_STYLESHEET)

        # Core simulation state
        self._airframe_name = airframe
        self._scene_source: str = scene
        self.spec = get_airframe_spec(airframe)
        self.quad = Quad6DoF(self.spec)
        self.ctrl = SoftPX4Controller(self.spec)
        self.backend = MuJoCoVisualBackend(scene=scene, airframe=airframe)

        # Networking backends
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
        self._frame_counter = 0

        # Telemetry ring buffers (last 300 samples = 10s at 30 Hz UI update)
        self._buf_len = 300
        self._t_buf = deque(maxlen=self._buf_len)
        self._pos_buf = [deque(maxlen=self._buf_len) for _ in range(3)]
        self._rpy_buf = [deque(maxlen=self._buf_len) for _ in range(3)]
        self._mot_buf = [deque(maxlen=self._buf_len) for _ in range(4)]

        self._build_ui()
        self._reload_sim(reset_buffers=True)

        # 50 Hz simulation & UI tick timer (20 ms)
        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._on_tick)
        self._timer.start()

    # =========================================================================
    # UI Construction
    # =========================================================================
    def _build_ui(self) -> None:
        splitter = QSplitter(Qt.Horizontal, self)
        self.setCentralWidget(splitter)

        # --- Left Panel: Controls ---
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(295)
        left_scroll.setMaximumWidth(340)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(8)

        # 1. Airframe & Scene Group
        grp_env = QGroupBox("Airframe && Scene (MuJoCo)")
        f_env = QFormLayout(grp_env)

        self.cmb_airframe = QComboBox()
        self.cmb_airframe.addItems(list(BUILTIN_AIRFRAMES.keys()))
        self.cmb_airframe.setCurrentText(self._airframe_name)
        self.cmb_airframe.currentTextChanged.connect(self._on_airframe_changed)
        f_env.addRow("Airframe:", self.cmb_airframe)

        self.cmb_scene = QComboBox()
        self.cmb_scene.addItems(list(BUILTIN_SCENES.keys()))
        if self._scene_source in BUILTIN_SCENES:
            self.cmb_scene.setCurrentText(self._scene_source)
        self.cmb_scene.currentTextChanged.connect(self._on_scene_changed)
        f_env.addRow("Scene:", self.cmb_scene)

        btn_import = QPushButton("Import Custom MuJoCo XML...")
        btn_import.clicked.connect(self._on_import_xml)
        f_env.addRow(btn_import)

        self.cmb_camera = QComboBox()
        self.cmb_camera.addItems(list(MuJoCoViewportWidget.CAMERA_MODES))
        self.cmb_camera.currentTextChanged.connect(lambda m: self.viewport.set_camera_mode(m))
        f_env.addRow("3D View:", self.cmb_camera)

        self.chk_collision = QCheckBox("Show Collision Envelope")
        self.chk_collision.toggled.connect(lambda v: self.viewport.set_show_collision(v))
        f_env.addRow(self.chk_collision)

        left_layout.addWidget(grp_env)

        # 2. Flight Backend & WSL2 SITL Group
        grp_net = QGroupBox("Flight Backend && PX4 Link")
        v_net = QVBoxLayout(grp_net)

        self.lbl_backend_status = QLabel("Mode: Built-in Soft PX4 (In-Memory)")
        self.lbl_backend_status.setStyleSheet(
            "background-color: #161b22; border: 1px solid #30363d; border-radius: 4px; padding: 6px; color: #79c0ff;"
        )
        v_net.addWidget(self.lbl_backend_status)

        self.btn_mavlink = QPushButton("Enable MAVLink UDP :14540 (Soft PX4)")
        self.btn_mavlink.setCheckable(True)
        self.btn_mavlink.toggled.connect(self._on_toggle_mavlink)
        v_net.addWidget(self.btn_mavlink)

        self.btn_sitl = QPushButton("Connect WSL2 PX4 SITL (TCP :4560)")
        self.btn_sitl.setObjectName("btnSitl")
        self.btn_sitl.setCheckable(True)
        self.btn_sitl.toggled.connect(self._on_toggle_wsl2_sitl)
        v_net.addWidget(self.btn_sitl)

        wsl_row = QHBoxLayout()
        self.edit_wsl_path = QLineEdit("~/PX4-Autopilot")
        self.edit_wsl_path.setToolTip("Path to compiled PX4-Autopilot inside WSL2")
        self.btn_launch_wsl = QPushButton("Launch WSL2")
        self.btn_launch_wsl.clicked.connect(self._on_launch_wsl2_px4)
        wsl_row.addWidget(self.edit_wsl_path, 1)
        wsl_row.addWidget(self.btn_launch_wsl)
        v_net.addLayout(wsl_row)

        left_layout.addWidget(grp_net)

        # 3. Flight Control & Setpoints Group
        grp_ctrl = QGroupBox("Control && Time Acceleration")
        v_ctrl = QVBoxLayout(grp_ctrl)

        row_play = QHBoxLayout()
        self.btn_play = QPushButton("Pause")
        self.btn_play.clicked.connect(self._on_toggle_play)
        self.btn_reset = QPushButton("Reset")
        self.btn_reset.clicked.connect(lambda: self._reload_sim(reset_buffers=True))
        self.btn_record = QPushButton("Record")
        self.btn_record.setObjectName("btnRecord")
        self.btn_record.setCheckable(True)
        self.btn_record.toggled.connect(self._on_toggle_record)
        row_play.addWidget(self.btn_play)
        row_play.addWidget(self.btn_reset)
        row_play.addWidget(self.btn_record)
        v_ctrl.addLayout(row_play)

        row_quick = QHBoxLayout()
        btn_to = QPushButton("Takeoff 1.5m")
        btn_to.clicked.connect(self._on_quick_takeoff)
        btn_hov = QPushButton("Hover")
        btn_hov.clicked.connect(self._on_quick_hover)
        btn_land = QPushButton("Land")
        btn_land.clicked.connect(self._on_quick_land)
        row_quick.addWidget(btn_to)
        row_quick.addWidget(btn_hov)
        row_quick.addWidget(btn_land)
        v_ctrl.addLayout(row_quick)

        f_ctrl = QFormLayout()
        self.cmb_mode = QComboBox()
        self.cmb_mode.addItems(["position", "velocity", "attitude", "ctbr"])
        self.cmb_mode.currentTextChanged.connect(self._on_mode_changed)
        f_ctrl.addRow("Control Mode:", self.cmb_mode)

        self.cmb_speed = QComboBox()
        self.cmb_speed.addItems(["1x (Real-Time)", "2x", "5x", "10x (Made in Heaven)"])
        self.cmb_speed.currentIndexChanged.connect(self._on_speed_changed)
        f_ctrl.addRow("Sim Speed:", self.cmb_speed)

        self._sp_labels: list[QLabel] = []
        self._sp_spins: list[QDoubleSpinBox] = []
        for i in range(4):
            lbl = QLabel(f"Ch {i}:")
            spin = QDoubleSpinBox()
            spin.setDecimals(2)
            spin.setRange(-50.0, 50.0)
            spin.setSingleStep(0.2)
            spin.valueChanged.connect(self._on_setpoint_changed)
            self._sp_labels.append(lbl)
            self._sp_spins.append(spin)
            f_ctrl.addRow(lbl, spin)

        v_ctrl.addLayout(f_ctrl)
        left_layout.addWidget(grp_ctrl)
        left_layout.addStretch(1)

        left_scroll.setWidget(left_container)
        splitter.addWidget(left_scroll)

        # --- Center: Interactive 3D MuJoCo Viewport ---
        self.viewport = MuJoCoViewportWidget(self)
        splitter.addWidget(self.viewport)

        # --- Right Panel: FPV/Depth + Real-Time PyQtGraph Plots ---
        right_panel = QWidget()
        right_panel.setMinimumWidth(340)
        right_panel.setMaximumWidth(460)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(6, 8, 8, 8)
        right_layout.setSpacing(6)

        grp_cam = QGroupBox("Onboard Vision (FPV RGB + D435i Depth)")
        h_cam = QHBoxLayout(grp_cam)
        self.lbl_fpv = QLabel("FPV")
        self.lbl_fpv.setFixedSize(160, 140)
        self.lbl_fpv.setAlignment(Qt.AlignCenter)
        self.lbl_fpv.setStyleSheet("background-color: #161b22; border: 1px solid #30363d;")
        self.lbl_depth = QLabel("Depth")
        self.lbl_depth.setFixedSize(160, 140)
        self.lbl_depth.setAlignment(Qt.AlignCenter)
        self.lbl_depth.setStyleSheet("background-color: #161b22; border: 1px solid #30363d;")
        h_cam.addWidget(self.lbl_fpv)
        h_cam.addWidget(self.lbl_depth)
        right_layout.addWidget(grp_cam)

        pg.setConfigOptions(antialias=True, background="#161b22", foreground="#c9d1d9")

        self.plot_pos = pg.PlotWidget(title="Position NED (m)")
        self.plot_pos.addLegend(offset=(5, 5))
        self.plot_pos.showGrid(x=True, y=True, alpha=0.25)
        self._c_pn = self.plot_pos.plot(pen=pg.mkPen("#ff7b72", width=1.8), name="N")
        self._c_pe = self.plot_pos.plot(pen=pg.mkPen("#3fb950", width=1.8), name="E")
        self._c_alt = self.plot_pos.plot(pen=pg.mkPen("#58a6ff", width=1.8), name="Alt(-D)")
        right_layout.addWidget(self.plot_pos, 1)

        self.plot_att = pg.PlotWidget(title="Attitude RPY (deg)")
        self.plot_att.addLegend(offset=(5, 5))
        self.plot_att.showGrid(x=True, y=True, alpha=0.25)
        self._c_r = self.plot_att.plot(pen=pg.mkPen("#ff7b72", width=1.8), name="Roll")
        self._c_p = self.plot_att.plot(pen=pg.mkPen("#d29922", width=1.8), name="Pitch")
        self._c_y = self.plot_att.plot(pen=pg.mkPen("#a371f7", width=1.8), name="Yaw")
        right_layout.addWidget(self.plot_att, 1)

        self.plot_mot = pg.PlotWidget(title="Rotor Speeds (rad/s)")
        self.plot_mot.showGrid(x=True, y=True, alpha=0.25)
        colors = ("#58a6ff", "#3fb950", "#f0883e", "#f778ba")
        self._c_mot = [self.plot_mot.plot(pen=pg.mkPen(c, width=1.5)) for c in colors]
        right_layout.addWidget(self.plot_mot, 1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setStretchFactor(2, 0)

        self.setStatusBar(QStatusBar(self))
        self._configure_setpoint_widgets("position")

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
        self.backend = MuJoCoVisualBackend(scene=self._scene_source, airframe=self._airframe_name)
        self.backend.sync_pose(self.quad.state.pos_ned, self.quad.state.quat_frd_to_ned)
        self.viewport.bind_model(self.backend.mj_model, self.backend.mj_data)

        if reset_buffers:
            self._t_buf.clear()
            for d in self._pos_buf:
                d.clear()
            for d in self._rpy_buf:
                d.clear()
            for d in self._mot_buf:
                d.clear()

        self._manual_action = np.array([1.0, 0.0, -1.5, 0.0], dtype=np.float64)
        self._configure_setpoint_widgets(self.cmb_mode.currentText())
        self.statusBar().showMessage(
            f"Loaded airframe={self.spec.name} ({self.spec.px4_airframe_id}) | scene={self._scene_source}"
        )

    def _configure_setpoint_widgets(self, mode_str: str) -> None:
        self._control_mode = ControlMode(mode_str)
        st = self.quad.state
        cfg = {
            "position": [
                ("North X (m):", -20.0, 30.0, 0.25, float(st.pos_ned[0])),
                ("East Y (m):", -20.0, 20.0, 0.25, float(st.pos_ned[1])),
                ("Down Z (m):", -12.0, -0.2, 0.20, float(st.pos_ned[2])),
                ("Yaw (deg):", -180.0, 180.0, 5.0, float(math.degrees(st.euler_rpy[2]))),
            ],
            "velocity": [
                ("Vx N (m/s):", -8.0, 8.0, 0.25, 0.0),
                ("Vy E (m/s):", -8.0, 8.0, 0.25, 0.0),
                ("Vz D (m/s):", -3.0, 1.5, 0.20, 0.0),
                ("YawRate (deg/s):", -120.0, 120.0, 5.0, 0.0),
            ],
            "attitude": [
                ("Thrust [0..1]:", 0.0, 1.0, 0.02, float(self.spec.hover_throttle)),
                ("Roll (deg):", -45.0, 45.0, 2.0, 0.0),
                ("Pitch (deg):", -45.0, 45.0, 2.0, 0.0),
                ("Yaw (deg):", -180.0, 180.0, 5.0, float(math.degrees(st.euler_rpy[2]))),
            ],
            "ctbr": [
                ("Spec Thrust (m/s²):", 0.0, float(self.spec.max_specific_thrust), 0.2, float(GRAVITY)),
                ("RollRate (deg/s):", -180.0, 180.0, 5.0, 0.0),
                ("PitchRate (deg/s):", -180.0, 180.0, 5.0, 0.0),
                ("YawRate (deg/s):", -120.0, 120.0, 5.0, 0.0),
            ],
        }[mode_str]

        for i, (label, lo, hi, step, val) in enumerate(cfg):
            self._sp_labels[i].setText(label)
            sp = self._sp_spins[i]
            sp.blockSignals(True)
            sp.setRange(lo, hi)
            sp.setSingleStep(step)
            sp.setValue(val)
            sp.blockSignals(False)
        self._on_setpoint_changed()

    def _on_setpoint_changed(self) -> None:
        v = [sp.value() for sp in self._sp_spins]
        if self._control_mode == ControlMode.POSITION:
            self._manual_action = np.array([v[0], v[1], v[2], math.radians(v[3])], dtype=np.float64)
        elif self._control_mode == ControlMode.VELOCITY:
            self._manual_action = np.array([v[0], v[1], v[2], math.radians(v[3])], dtype=np.float64)
        elif self._control_mode == ControlMode.ATTITUDE:
            self._manual_action = np.array(
                [v[0], math.radians(v[1]), math.radians(v[2]), math.radians(v[3])], dtype=np.float64
            )
        elif self._control_mode == ControlMode.CTBR:
            self._manual_action = np.array(
                [v[0], math.radians(v[1]), math.radians(v[2]), math.radians(v[3])], dtype=np.float64
            )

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
        self._configure_setpoint_widgets(mode_str)

    def _on_speed_changed(self, idx: int) -> None:
        self._speed_mult = (1, 2, 5, 10)[idx]

    def _on_toggle_play(self) -> None:
        self._running = not self._running
        self.btn_play.setText("Pause" if self._running else "Resume")

    def _on_quick_takeoff(self) -> None:
        self.quad.state.armed = True
        self.cmb_mode.setCurrentText("position")
        p = self.quad.state.pos_ned
        self._sp_spins[0].setValue(float(p[0]))
        self._sp_spins[1].setValue(float(p[1]))
        self._sp_spins[2].setValue(-1.5)

    def _on_quick_hover(self) -> None:
        self.cmb_mode.setCurrentText("position")
        p = self.quad.state.pos_ned
        self._sp_spins[0].setValue(float(p[0]))
        self._sp_spins[1].setValue(float(p[1]))
        self._sp_spins[2].setValue(float(min(p[2], -0.4)))

    def _on_quick_land(self) -> None:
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
            self.mav_server.start()
            self.lbl_backend_status.setText("Mode: Virtual PX4 MAVLink UDP :14540")
            self.statusBar().showMessage("Virtual PX4 MAVLink server active (connect via udpin:0.0.0.0:14540)")
        else:
            self.mav_server.stop()
            if not self._use_wsl2_sitl:
                self.lbl_backend_status.setText("Mode: Built-in Soft PX4 (In-Memory)")

    def _on_toggle_wsl2_sitl(self, checked: bool) -> None:
        if checked and self._use_mavlink_udp:
            self.btn_mavlink.setChecked(False)
        self._use_wsl2_sitl = checked
        if checked:
            # Start drone on ground ready for PX4 EKF2 lockstep boot
            self.quad.reset(pos_ned=np.array([1.0, 0.0, 0.0]), hover_init=False, armed=False)
            self.hil_bridge.start()
            self.lbl_backend_status.setText(f"SITL Lockstep: {self.hil_bridge.peer_label}")
            self.statusBar().showMessage("WSL2 PX4 SITL TCP :4560 listener open. Waiting for PX4...")
        else:
            self.hil_bridge.stop()
            self.lbl_backend_status.setText("Mode: Built-in Soft PX4 (In-Memory)")
            self.statusBar().showMessage("Disconnected PX4 SITL; returned to built-in Soft PX4.")

    def _on_launch_wsl2_px4(self) -> None:
        if not self._use_wsl2_sitl:
            self.btn_sitl.setChecked(True)
        ok, msg = self.hil_bridge.launch_wsl2_px4_sitl(
            px4_dir_wsl=self.edit_wsl_path.text().strip() or "~/PX4-Autopilot",
            airframe=self._airframe_name,
        )
        self.statusBar().showMessage(msg)

    def _on_toggle_record(self, checked: bool) -> None:
        if checked:
            name = self.recorder.start(tag=f"{self._airframe_name}_{self._control_mode.value}", record_video=True)
            self.btn_record.setText("Stop Rec")
            self.statusBar().showMessage(f"Recording started: {name}")
        else:
            saved = self.recorder.stop()
            self.btn_record.setText("Record")
            if saved:
                self.statusBar().showMessage(f"Saved trajectory & video: {saved}")

    # =========================================================================
    # Main 50 Hz Simulation & Render Tick
    # =========================================================================
    def _on_tick(self) -> None:
        if self._running:
            dt_phys = 0.004  # 250 Hz physics
            if self._use_wsl2_sitl:
                # Software-in-the-Loop Lockstep via TCP 4560
                self.lbl_backend_status.setText(f"SITL Lockstep: {self.hil_bridge.peer_label}")
                for _ in range(5):
                    sensors = self.quad.get_noisy_sensors()
                    u_motor, armed, ok = self.hil_bridge.exchange_step(self.quad.state, sensors)
                    if not ok:
                        break
                    self.quad.state.armed = armed
                    self.quad.step(u_motor, dt=dt_phys)
            else:
                ticks = 5 * self._speed_mult
                for k in range(ticks):
                    if self._use_mavlink_udp:
                        if k % 5 == 0:
                            mode, act, armed = self.mav_server.poll(self.quad.state)
                            self._last_mav_cmd = (mode, act, armed)
                        mode, act, armed = getattr(self, "_last_mav_cmd", (ControlMode.MOTOR, np.zeros(4), False))
                        self.quad.state.armed = armed
                        u = self.ctrl.compute_motor_commands(self.quad.state, act, mode, dt_phys) if armed else np.zeros(4)
                    else:
                        u = self.ctrl.compute_motor_commands(self.quad.state, self._manual_action, self._control_mode, dt_phys)
                    self.quad.step(u, dt=dt_phys)

        st = self.quad.state
        self.backend.sync_pose(st.pos_ned, st.quat_frd_to_ned)
        collided, hits = self.backend.check_collision(ignore_floor=True)

        # Update HUD lines
        r, p, y = (math.degrees(a) for a in st.euler_rpy)
        spd = float(np.linalg.norm(st.vel_ned))
        backend_tag = (
            f"WSL2 SITL ({self.hil_bridge.peer_label})"
            if self._use_wsl2_sitl
            else (f"MAVLink :14540 [{self.mav_server.fsm.value}]" if self._use_mavlink_udp else f"SoftPX4 [{self._control_mode.value.upper()}]")
        )
        hud = [
            f"HeavenJo | {self.spec.name.upper()} | {self._speed_mult}x",
            f"Link: {backend_tag}",
            f"NED : [{st.pos_ned[0]:+6.2f}, {st.pos_ned[1]:+6.2f}, {st.pos_ned[2]:+6.2f}] m",
            f"Vel : {spd:5.2f} m/s | Alt: {-st.pos_ned[2]:5.2f} m",
            f"RPY : [{r:+6.1f}, {p:+6.1f}, {y:+6.1f}] deg",
            f"Col : {'HIT ' + hits[0] if collided else 'CLEAR'} | Bat: {st.battery_voltage:.1f}V",
        ]
        self.viewport.set_hud_lines(hud)
        frame = self.viewport.render_frame()

        if self.recorder.recording:
            self.recorder.add_sample(st, frame_rgb=frame)

        # Update FPV/Depth & Telemetry curves at ~17 Hz (every 3 ticks) to keep UI buttery smooth
        self._frame_counter += 1
        if self._frame_counter % 3 == 0:
            self._update_vision_and_plots(st, r, p, y)

    def _update_vision_and_plots(self, st, roll_d: float, pitch_d: float, yaw_d: float) -> None:
        # FPV RGB & Depth previews
        fpv_rgb = self.backend.render_rgb("fpv_cam")
        fh, fw, _ = fpv_rgb.shape
        q_fpv = QImage(fpv_rgb.data, fw, fh, 3 * fw, QImage.Format_RGB888)
        self.lbl_fpv.setPixmap(QPixmap.fromImage(q_fpv).scaled(self.lbl_fpv.size(), Qt.KeepAspectRatio))

        raw_d, _ = self.backend.render_depth("fpv_cam")
        d_rgb = _depth_to_rgb(raw_d)
        dh, dw, _ = d_rgb.shape
        q_dep = QImage(d_rgb.data, dw, dh, 3 * dw, QImage.Format_RGB888)
        self.lbl_depth.setPixmap(QPixmap.fromImage(q_dep).scaled(self.lbl_depth.size(), Qt.KeepAspectRatio))

        # Telemetry curves
        self._t_buf.append(st.sim_time)
        self._pos_buf[0].append(st.pos_ned[0])
        self._pos_buf[1].append(st.pos_ned[1])
        self._pos_buf[2].append(-st.pos_ned[2])  # Display Altitude (+up)
        self._rpy_buf[0].append(roll_d)
        self._rpy_buf[1].append(pitch_d)
        self._rpy_buf[2].append(yaw_d)
        for i in range(4):
            self._mot_buf[i].append(st.motor_omega[i])

        t_arr = np.fromiter(self._t_buf, dtype=np.float64)
        self._c_pn.setData(t_arr, np.fromiter(self._pos_buf[0], dtype=np.float64))
        self._c_pe.setData(t_arr, np.fromiter(self._pos_buf[1], dtype=np.float64))
        self._c_alt.setData(t_arr, np.fromiter(self._pos_buf[2], dtype=np.float64))
        self._c_r.setData(t_arr, np.fromiter(self._rpy_buf[0], dtype=np.float64))
        self._c_p.setData(t_arr, np.fromiter(self._rpy_buf[1], dtype=np.float64))
        self._c_y.setData(t_arr, np.fromiter(self._rpy_buf[2], dtype=np.float64))
        for i in range(4):
            self._c_mot[i].setData(t_arr, np.fromiter(self._mot_buf[i], dtype=np.float64))

    def closeEvent(self, event) -> None:
        self._timer.stop()
        self.recorder.stop()
        self.mav_server.stop()
        self.hil_bridge.stop()
        self.viewport.close_renderer()
        self.backend.close()
        super().closeEvent(event)
