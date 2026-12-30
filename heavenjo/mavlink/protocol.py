"""Shared PX4 MAVLink v2 protocol constants and bitfield helpers."""

from __future__ import annotations

# PX4 Custom Main Modes (from PX4-Autopilot src/modules/commander/px4_custom_mode.h)
PX4_CUSTOM_MAIN_MODE_MANUAL = 1
PX4_CUSTOM_MAIN_MODE_ALTCTL = 2
PX4_CUSTOM_MAIN_MODE_POSCTL = 3
PX4_CUSTOM_MAIN_MODE_AUTO = 4
PX4_CUSTOM_MAIN_MODE_ACRO = 5
PX4_CUSTOM_MAIN_MODE_OFFBOARD = 6
PX4_CUSTOM_MAIN_MODE_STABILIZED = 7

# PX4 Custom Sub Modes (under AUTO)
PX4_CUSTOM_SUB_MODE_AUTO_READY = 1
PX4_CUSTOM_SUB_MODE_AUTO_TAKEOFF = 2
PX4_CUSTOM_SUB_MODE_AUTO_LOITER = 3
PX4_CUSTOM_SUB_MODE_AUTO_MISSION = 4
PX4_CUSTOM_SUB_MODE_AUTO_RTL = 5
PX4_CUSTOM_SUB_MODE_AUTO_LAND = 6

# MAV_MODE_FLAG bits
MAV_MODE_FLAG_CUSTOM_MODE_ENABLED = 1
MAV_MODE_FLAG_SAFETY_ARMED = 128

# SET_POSITION_TARGET_LOCAL_NED type_mask bitflags
POS_MASK_IGNORE_PX = 1 << 0
POS_MASK_IGNORE_PY = 1 << 1
POS_MASK_IGNORE_PZ = 1 << 2
POS_MASK_IGNORE_VX = 1 << 3
POS_MASK_IGNORE_VY = 1 << 4
POS_MASK_IGNORE_VZ = 1 << 5
POS_MASK_IGNORE_AFX = 1 << 6
POS_MASK_IGNORE_AFY = 1 << 7
POS_MASK_IGNORE_AFZ = 1 << 8
POS_MASK_FORCE = 1 << 9
POS_MASK_IGNORE_YAW = 1 << 10
POS_MASK_IGNORE_YAW_RATE = 1 << 11

# Common composite masks
POS_MASK_POSITION_ONLY = (
    POS_MASK_IGNORE_VX | POS_MASK_IGNORE_VY | POS_MASK_IGNORE_VZ
    | POS_MASK_IGNORE_AFX | POS_MASK_IGNORE_AFY | POS_MASK_IGNORE_AFZ
    | POS_MASK_IGNORE_YAW_RATE
)
POS_MASK_VELOCITY_ONLY = (
    POS_MASK_IGNORE_PX | POS_MASK_IGNORE_PY | POS_MASK_IGNORE_PZ
    | POS_MASK_IGNORE_AFX | POS_MASK_IGNORE_AFY | POS_MASK_IGNORE_AFZ
    | POS_MASK_IGNORE_YAW
)

# SET_ATTITUDE_TARGET type_mask bitflags
ATT_MASK_IGNORE_ROLL_RATE = 1 << 0
ATT_MASK_IGNORE_PITCH_RATE = 1 << 1
ATT_MASK_IGNORE_YAW_RATE = 1 << 2
ATT_MASK_IGNORE_THRUST = 1 << 6
ATT_MASK_IGNORE_ATTITUDE = 1 << 7

# CTBR mask: ignore quaternion attitude, execute body rates + collective thrust
ATT_MASK_CTBR = ATT_MASK_IGNORE_ATTITUDE
# Attitude-only mask: ignore body rates, execute quaternion attitude + collective thrust
ATT_MASK_ATTITUDE_ONLY = ATT_MASK_IGNORE_ROLL_RATE | ATT_MASK_IGNORE_PITCH_RATE | ATT_MASK_IGNORE_YAW_RATE


def encode_px4_custom_mode(main_mode: int, sub_mode: int = 0) -> int:
    """Pack PX4 (main_mode, sub_mode) into MAVLink HEARTBEAT custom_mode uint32."""
    return ((int(main_mode) & 0xFF) << 16) | ((int(sub_mode) & 0xFF) << 24)


def decode_px4_custom_mode(custom_mode: int) -> tuple[int, int]:
    """Unpack MAVLink HEARTBEAT custom_mode uint32 into (main_mode, sub_mode)."""
    main_mode = (int(custom_mode) >> 16) & 0xFF
    sub_mode = (int(custom_mode) >> 24) & 0xFF
    return main_mode, sub_mode
