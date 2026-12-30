"""Bilingual (Chinese / English / Dual) internationalization module for HeavenJo Studio."""

from __future__ import annotations

from typing import Dict, Tuple

# Each key maps to (zh, en) — kept concise so dual mode fits cleanly even on 150% HiDPI laptops
STRINGS: Dict[str, Tuple[str, str]] = {
    "app_title": ("HeavenJo — 轻量高速 MuJoCo 无人机仿真平台", "HeavenJo — Accelerated MuJoCo Quadrotor Studio"),
    "tagline": ("造于 MuJoCo · 加速超越实时", "Made in MuJoCo · Beyond Real-Time"),
    # Top toolbar (compact)
    "btn_play": ("继续", "Play"),
    "btn_pause": ("暂停", "Pause"),
    "btn_reset": ("重置", "Reset"),
    "btn_takeoff": ("起飞", "Takeoff"),
    "btn_hover": ("悬停", "Hover"),
    "btn_land": ("降落", "Land"),
    "btn_record": ("录制", "Rec"),
    "btn_stop_rec": ("停止", "Stop"),
    "lbl_speed": ("倍速", "Spd"),
    "btn_toggle_right": ("遥测", "Plots"),
    # Left panel groups
    "grp_env": ("机型与场景", "Airframe & Scene"),
    "lbl_airframe": ("机型", "Drone"),
    "lbl_scene": ("场景", "Scene"),
    "btn_import_xml": ("导入 XML 场景...", "Import XML..."),
    "grp_backend": ("飞控与 PX4 链路", "Flight Backend"),
    "btn_mavlink": ("虚拟 PX4 UDP :14540", "Soft PX4 :14540"),
    "btn_sitl": ("连接 WSL2 SITL :4560", "WSL2 SITL :4560"),
    "btn_launch_wsl": ("启动", "Launch"),
    "grp_control": ("控制模式与期望", "Control & Setpoint"),
    "lbl_ctrl_mode": ("模式", "Mode"),
    "grp_kbd": ("键鼠操作", "Controls"),
    "kbd_hint": (
        "左键拖动: 旋转 | 右键拖动: 平移 | 滚轮: 缩放\n双击画面: 聚焦 | WASD: 水平 | R/F: 升降 | Q/E: 偏航",
        "L-Drag: Orbit | R-Drag: Pan | Scroll: Zoom\nDbl-Click: Focus | WASD: Move | R/F: Alt | Q/E: Yaw",
    ),
    # Setpoint labels (compact)
    "sp_north": ("北 X (m)", "North X"),
    "sp_east": ("东 Y (m)", "East Y"),
    "sp_down": ("地 Z (m)", "Down Z"),
    "sp_yaw": ("偏航 (°)", "Yaw (°)"),
    "sp_vx": ("Vx (m/s)", "Vx North"),
    "sp_vy": ("Vy (m/s)", "Vy East"),
    "sp_vz": ("Vz (m/s)", "Vz Down"),
    "sp_yawrate": ("偏航率(°/s)", "YawRate"),
    "sp_thrust": ("油门[0-1]", "Thrust"),
    "sp_roll": ("滚转 (°)", "Roll (°)"),
    "sp_pitch": ("俯仰 (°)", "Pitch (°)"),
    "sp_c": ("比推力", "Thrust c"),
    "sp_wx": ("滚转率", "RollRate"),
    "sp_wy": ("俯仰率", "PitchRate"),
    # Viewport floating controls
    "cam_follow": ("跟随", "Follow"),
    "cam_orbit": ("自由", "Orbit"),
    "cam_overview": ("俯瞰", "Overview"),
    "cam_chase": ("尾随", "Chase"),
    "cam_fpv": ("第一视角", "FPV"),
    "btn_focus": ("聚焦", "Focus"),
    "chk_collision": ("碰撞体", "ColBox"),
    "viewport_hint": (
        "左键旋转 · 右键平移 · 滚轮缩放 · 双击聚焦 · WASD/RF/QE 试飞",
        "L-Drag Orbit · R-Drag Pan · Scroll Zoom · Dbl-Click Focus · WASD/RF/QE",
    ),
    # Right panel
    "grp_vision": ("机载视觉", "Onboard Vision"),
    "chk_vision": ("预览", "Live"),
    "lbl_fpv": ("机载 RGB", "FPV RGB"),
    "lbl_depth": ("米制深度", "Depth"),
    "grp_motors": ("四旋翼转速 (rad/s)", "Rotors (rad/s)"),
    "plot_pos": ("位置与高度 NED (m)", "Position & Alt (m)"),
    "plot_att": ("姿态角 RPY (°)", "Attitude RPY (°)"),
    # Backend pills
    "status_soft": ("内置软飞控", "Soft PX4"),
    "status_mav": ("虚拟 PX4 :14540", "MAVLink :14540"),
    "status_sitl_wait": ("SITL 等待 :4560", "SITL Wait :4560"),
    "status_sitl_ok": ("SITL 已锁步", "SITL Linked"),
    # HUD labels
    "hud_link": ("链路", "Link"),
    "hud_pos": ("位置", "NED"),
    "hud_vel": ("速度", "Vel"),
    "hud_alt": ("高度", "Alt"),
    "hud_rpy": ("姿态", "RPY"),
    "hud_col": ("碰撞", "Col"),
    "hud_clear": ("安全", "CLEAR"),
    "hud_hit": ("碰撞", "HIT"),
    "hud_bat": ("电压", "Bat"),
    "hud_fps": ("帧率", "FPS"),
}


class Translator:
    """Supports 'dual' (中/EN), 'zh' (中文), and 'en' (English) live UI switching."""

    MODES = ("dual", "zh", "en")

    def __init__(self, mode: str = "dual"):
        self.mode = mode if mode in self.MODES else "dual"

    def tr(self, key: str, compact: bool = False) -> str:
        zh, en = STRINGS.get(key, (key, key))
        if self.mode == "zh":
            return zh
        if self.mode == "en":
            return en
        if compact:
            return f"{zh}/{en}"
        return f"{zh} · {en}"
