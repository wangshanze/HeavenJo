"""Clean Chinese / English internationalization module for HeavenJo Studio."""

from __future__ import annotations

from typing import Dict, Tuple

STRINGS: Dict[str, Tuple[str, str]] = {
    "app_title": ("HeavenJo — 轻量高速 MuJoCo 无人机仿真平台", "HeavenJo — Accelerated MuJoCo Quadrotor Studio"),
    # Top toolbar
    "btn_play": ("继续", "Play"),
    "btn_pause": ("暂停", "Pause"),
    "btn_reset": ("重置", "Reset"),
    "btn_takeoff": ("起飞 1.5m", "Takeoff 1.5m"),
    "btn_hover": ("悬停", "Hover"),
    "btn_land": ("降落", "Land"),
    "btn_record": ("录制", "Record"),
    "btn_stop_rec": ("停止录制", "Stop Rec"),
    "lbl_speed": ("倍速", "Speed"),
    "btn_toggle_right": ("遥测面板", "Telemetry"),
    # Left panel — Airframe & Scene
    "grp_env": ("机型与场景", "Airframe & Scene"),
    "lbl_airframe": ("机型", "Airframe"),
    "lbl_scene": ("场景", "Scene"),
    "btn_import_xml": ("导入自定义 MuJoCo XML...", "Import Custom MuJoCo XML..."),
    # Left panel — Clear 3-Way Flight Backend Selector
    "grp_backend": ("控制源与飞控模式", "Flight Control Source"),
    "backend_manual": ("① 界面手控（内置软 PX4）", "1. Manual UI (Built-in Soft PX4)"),
    "backend_mavlink": ("② 外部脚本（内置软 PX4 · UDP 14540）", "2. Python MAVLink (Soft PX4 · :14540)"),
    "backend_sitl": ("③ 真 PX4 仿真（WSL2 SITL · TCP 4560）", "3. Real PX4 Firmware (WSL2 SITL · :4560)"),
    "desc_manual": (
        "当前由下方「手动控制」和键盘 WASD/RF/QE 直接控制内置软 PX4 飞行；点顶部「起飞 1.5m」从地面起飞。",
        "Controlled by the Manual panel below & WASD/RF/QE via built-in Soft PX4. Click Takeoff to lift off.",
    ),
    "desc_mavlink": (
        "内置软 PX4 已开放 UDP 14540，等待你的 pymavlink 脚本接入控制（下方手动面板已锁定防冲突）。",
        "Built-in Soft PX4 listening on UDP 14540 for your pymavlink script (manual panel locked).",
    ),
    "desc_sitl": (
        "内置软飞控已旁路，由 WSL2 真实 PX4 固件通过 TCP 4560 锁步驱动电机；外部脚本连 PX4 的 14540。",
        "Soft PX4 bypassed. Real PX4 in WSL2 drives motors over TCP 4560 lockstep; connect scripts to PX4 :14540.",
    ),
    "btn_launch_wsl": ("一键启动 WSL2 PX4", "Launch WSL2 PX4"),
    # Left panel — Manual Control
    "grp_control": ("手动控制与期望值", "Manual Control & Setpoints"),
    "lbl_ctrl_mode": ("控制模式", "Mode"),
    "grp_kbd": ("键鼠快捷操作", "Shortcuts"),
    "kbd_hint": (
        "左键拖动: 旋转视角 | 右键拖动: 平移 | 滚轮: 缩放\n双击画面: 聚焦飞机 | WASD: 水平飞 | R/F: 升降 | Q/E: 偏航",
        "L-Drag: Orbit | R-Drag: Pan | Scroll: Zoom\nDbl-Click: Focus | WASD: Move | R/F: Alt | Q/E: Yaw",
    ),
    # Setpoint labels
    "sp_north": ("北向 X (m)", "North X (m)"),
    "sp_east": ("东向 Y (m)", "East Y (m)"),
    "sp_down": ("地向 Z (m)", "Down Z (m)"),
    "sp_yaw": ("偏航角 (°)", "Yaw (deg)"),
    "sp_vx": ("北向速度 (m/s)", "Vx North (m/s)"),
    "sp_vy": ("东向速度 (m/s)", "Vy East (m/s)"),
    "sp_vz": ("垂向速度 (m/s)", "Vz Down (m/s)"),
    "sp_yawrate": ("偏航角速率 (°/s)", "Yaw Rate (°/s)"),
    "sp_thrust": ("归一化油门 [0-1]", "Thrust [0-1]"),
    "sp_roll": ("滚转角 (°)", "Roll (deg)"),
    "sp_pitch": ("俯仰角 (°)", "Pitch (deg)"),
    "sp_c": ("比推力 c (m/s²)", "Spec Thrust (m/s²)"),
    "sp_wx": ("滚转速率 (°/s)", "Roll Rate (°/s)"),
    "sp_wy": ("俯仰速率 (°/s)", "Pitch Rate (°/s)"),
    # Viewport camera bar
    "cam_follow": ("跟随旋转", "Follow"),
    "cam_orbit": ("自由视角", "Orbit"),
    "cam_overview": ("全局俯瞰", "Overview"),
    "cam_chase": ("尾随视角", "Chase"),
    "cam_fpv": ("机载第一视角", "FPV"),
    "btn_focus": ("聚焦飞机", "Focus"),
    "chk_collision": ("碰撞体", "ColBox"),
    "chk_crash": ("真实撞机", "Crash Physics"),
    "viewport_hint": (
        "左键旋转 · 右键平移 · 滚轮缩放 · 双击聚焦 · WASD/RF/QE 试飞",
        "L-Drag Orbit · R-Drag Pan · Scroll Zoom · Dbl-Click Focus · WASD/RF/QE Fly",
    ),
    # Right panel
    "grp_vision": ("机载视觉（前视 RGB + D435i 深度）", "Onboard Vision (FPV RGB + D435i Depth)"),
    "chk_vision": ("开启预览", "Live Preview"),
    "lbl_fpv": ("机载 RGB", "FPV RGB"),
    "lbl_depth": ("米制深度 (0.5–10m)", "Metric Depth (0.5–10m)"),
    "grp_motors": ("四旋翼实时转速 (rad/s)", "Rotor Speeds (rad/s)"),
    "plot_pos": ("位置与高度 NED (m)", "Position & Altitude (m)"),
    "plot_att": ("姿态角 RPY (°)", "Attitude RPY (deg)"),
    # Status pills
    "status_manual_ground": ("内置软 PX4 · 地面待命", "Soft PX4 · Standby"),
    "status_manual_fly": ("内置软 PX4 · 飞行中", "Soft PX4 · Flying"),
    "status_mav": ("虚拟 PX4 :14540", "MAVLink :14540"),
    "status_sitl_wait": ("WSL2 SITL 等待连接 :4560", "WSL2 SITL Waiting :4560"),
    "status_sitl_ok": ("WSL2 PX4 SITL 已锁步", "WSL2 PX4 SITL Connected"),
    # HUD labels
    "hud_link": ("模式", "Mode"),
    "hud_pos": ("位置", "NED"),
    "hud_vel": ("速度", "Vel"),
    "hud_alt": ("高度", "Alt"),
    "hud_rpy": ("姿态", "RPY"),
    "hud_col": ("状态", "State"),
    "hud_clear": ("安全", "CLEAR"),
    "hud_hit": ("碰撞", "HIT"),
    "hud_crashed": ("已撞机(请重置)", "CRASHED (Reset)"),
    "hud_ground": ("地面待命", "GROUND"),
    "hud_bat": ("电压", "Bat"),
    "hud_fps": ("帧率", "FPS"),
}


class Translator:
    """Clean two-language switcher: 'zh' (中文) or 'en' (English)."""

    MODES = ("zh", "en")

    def __init__(self, mode: str = "zh"):
        self.mode = mode if mode in self.MODES else "zh"

    def tr(self, key: str) -> str:
        zh, en = STRINGS.get(key, (key, key))
        return zh if self.mode == "zh" else en
