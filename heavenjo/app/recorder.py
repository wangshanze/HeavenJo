"""Lightweight flight trajectory (.npz) and video (.mp4) recorder for HeavenJo Desktop."""

from __future__ import annotations

import time
from pathlib import Path
from typing import List, Optional

import numpy as np

from heavenjo.core.quad_6dof import QuadState


class FlightRecorder:
    """Records 50Hz state trajectories to `.npz` and optional viewport frames to `.mp4`."""

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.recording: bool = False
        self._session_name: str = ""
        self._times: List[float] = []
        self._pos: List[np.ndarray] = []
        self._vel: List[np.ndarray] = []
        self._quat: List[np.ndarray] = []
        self._omega: List[np.ndarray] = []
        self._motor: List[np.ndarray] = []
        self._bat_v: List[float] = []
        self._video_writer = None
        self._video_size: Optional[tuple[int, int]] = None
        self._video_path: Optional[Path] = None

    def start(self, tag: str = "flight", record_video: bool = True, fps: int = 30) -> str:
        ts = time.strftime("%Y%m%d_%H%M%S")
        self._session_name = f"heavenjo_{tag}_{ts}"
        self._times.clear()
        self._pos.clear()
        self._vel.clear()
        self._quat.clear()
        self._omega.clear()
        self._motor.clear()
        self._bat_v.clear()
        self._video_writer = None
        self._video_size = None
        self._video_path = (self.out_dir / f"{self._session_name}.mp4") if record_video else None
        self._fps = int(fps)
        self.recording = True
        return self._session_name

    def add_sample(self, state: QuadState, frame_rgb: Optional[np.ndarray] = None) -> None:
        if not self.recording:
            return
        self._times.append(float(state.sim_time))
        self._pos.append(state.pos_ned.copy())
        self._vel.append(state.vel_ned.copy())
        self._quat.append(state.quat_frd_to_ned.copy())
        self._omega.append(state.omega_frd.copy())
        self._motor.append(state.motor_omega.copy())
        self._bat_v.append(float(state.battery_voltage))

        if frame_rgb is not None and self._video_path is not None:
            try:
                import cv2

                bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                if self._video_writer is None:
                    h, w = bgr.shape[:2]
                    self._video_size = (w, h)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    self._video_writer = cv2.VideoWriter(str(self._video_path), fourcc, self._fps, self._video_size)
                elif (bgr.shape[1], bgr.shape[0]) != self._video_size:
                    bgr = cv2.resize(bgr, self._video_size, interpolation=cv2.INTER_AREA)
                self._video_writer.write(bgr)
            except Exception:
                self._video_path = None

    def stop(self) -> Optional[Path]:
        if not self.recording:
            return None
        self.recording = False
        if self._video_writer is not None:
            self._video_writer.release()
            self._video_writer = None

        if not self._times:
            return None
        npz_path = self.out_dir / f"{self._session_name}.npz"
        np.savez_compressed(
            npz_path,
            sim_time=np.array(self._times, dtype=np.float64),
            pos_ned=np.stack(self._pos, axis=0),
            vel_ned=np.stack(self._vel, axis=0),
            quat_frd_to_ned=np.stack(self._quat, axis=0),
            omega_frd=np.stack(self._omega, axis=0),
            motor_omega=np.stack(self._motor, axis=0),
            battery_voltage=np.array(self._bat_v, dtype=np.float64),
        )
        return npz_path
