# HeavenJo

**HeavenJo: Accelerate Your Aerial Simulation — Lightweight MuJoCo Quadrotor Engine for RL, VLA, and PX4 Sim2Real.**

> *"Made in MuJoCo. Accelerated beyond real-time."*  
> **“造于 MuJoCo，加速超越实时。”**

---

## Why HeavenJo?

Traditional PX4 + Gazebo + ROS 2 stacks are heavy, slow (<1× real-time), non-deterministic, and painful on Windows. **HeavenJo** decouples high-speed physics/rendering from heavy middleware:

- **Zero ROS, Zero Gazebo, Native Windows & Linux**: Pure Python + MuJoCo C engine.
- **Kernel & GUI Decoupled**:
  - **Headless Mode (`import heavenjo`)**: Standard `gymnasium.Env` API running thousands of physics steps per second for RL, JEPA / World Models, and VLA training & benchmarking.
  - **Desktop App (`HeavenJo.exe`, PySide6 + MuJoCo)**: Interactive 3D viewer, FPV RGB-D preview, live telemetry plots, video/trajectory export, and one-click **WSL2 PX4 SITL** toggle (in progress).
- **Official PX4-Aligned Dynamics & Built-in Airframes**:
  - Built-in official PX4 models: **Holybro X500 (`x500`, `4001_gz_x500`)** and **3DR Iris (`iris`, `10015_gazebo-classic_iris`)**.
  - 6-DoF rigid-body + asymmetric first-order motor lag ($\tau_{\uparrow}/\tau_{\downarrow}$) + rotor drag + rolling moment + linear/quadratic body drag + battery voltage sag + IMU/odometry noise.
  - 1:1 PX4-style cascaded soft flight controller (`POSITION` / `VELOCITY` / `ATTITUDE` / `CTBR` / `MOTOR`) with canonical reduced-attitude quaternion control and pseudo-inverse control allocation.
- **Unified MAVLink & Sim2Real Ready**:
  - Native **NED / FRD** coordinate convention end-to-end (no ENU/FLU sign headaches).
  - Switch seamlessly between Built-in Soft PX4 (UDP `14540`), WSL2/Linux PX4 SITL (TCP `4560` lockstep), Windows USB PX4 HITL (`COMx`), and real PX4 flight controllers (`/dev/ttyTHS1`).
- **Native MuJoCo XML Compatibility**:
  - Load any standalone MuJoCo `.xml` scene directly, or compose arbitrary **Scene XML + Airframe XML** freely.

---

## Architecture & Communication Overview

```text
                ┌──────────────────────────────────────────────────────┐
                │   Your Algorithm (RL / JEPA / VLA / VLM-DiffMPC)     │
                └──────────────────────────┬───────────────────────────┘
                                           │
          ┌────────────────────────────────┴────────────────────────────────┐
          │ Headless Training (Python API)      MAVLink Offboard (pymavlink)│
          │ env.step(action, mode=...)          UDP 14540 (Sim) / Serial    │
          ▼                                     ▼                           │
┌─────────────────────────────┐      ┌─────────────────────────────────────┐│
│  HeavenJo Core (In-Memory)  │      │ Channel ②: Offboard Control Link    ││
│  • frames.py (NED<->NWU)    │      │  → SET_POSITION_TARGET_LOCAL_NED    ││
│  • quad_6dof.py (PX4 6-DoF) │      │  → SET_ATTITUDE_TARGET (CTBR)       ││
│  • soft_px4.py (PX4 Loops)  │      │  ← ODOMETRY / HEARTBEAT / BATTERY   ││
│  • thrust_mapper.py         │      └──────────────────┬──────────────────┘│
└─────────────┬───────────────┘                         │
              │                                         ▼
              │                         ┌───────────────────────────────┐
              │                         │  Soft PX4 (Windows Built-in)  │
              │                         │     OR WSL2/Linux PX4 SITL    │
              │                         │     OR Real PX4 (USB/Serial)  │
              │                         └───────────────▲───────────────┘
              │                                         │ Channel ① (SITL/HITL):
              ▼                                         │ TCP 4560 / USB COM
┌───────────────────────────────────────────────────────┴───────────────┐
│   MuJoCo Visual & Collision Backend (RGB / Metric Depth / 3D SDF)     │
│   Built-in Airframes: x500, iris  |  Scenes: courtyard, slalom_gap    │
└───────────────────────────────────────────────────────────────────────┘
```

---

## Quick Start

```bash
pip install -e .
```

### Headless Gym Usage

```python
import numpy as np
from heavenjo import HeavenJoEnv, ControlMode

env = HeavenJoEnv(
    airframe="x500",          # "x500" or "iris"
    scene="courtyard_pillars", # "courtyard_pillars", "slalom_tilted_gap", or path to any .xml
    control_mode=ControlMode.VELOCITY,
    render_rgb=False,
    render_depth=False,
)
obs, info = env.reset()
for _ in range(250):
    # [vx, vy, vz, yaw_rate] in NED / FRD
    obs, reward, terminated, truncated, info = env.step(np.array([1.0, 0.0, 0.0, 0.0]))
    if terminated or truncated:
        break
env.close()
```

---

## Roadmap

- [x] **M0**: Repository scaffold & official PX4 parameter provenance
- [x] **M1**: Official PX4-aligned core (`frames`, `quad_6dof`, `soft_px4`, `thrust_mapper`), 2 PX4 airframes (`x500`, `iris`), 2 demo scenes, MuJoCo backend & `HeavenJoEnv`
- [x] **M2**: Built-in MAVLink UDP 14540 virtual PX4 server + `pymavlink` universal client + lightweight WSL2 PX4 SITL TCP 4560 lockstep bridge
- [x] **M3**: PySide6 desktop GUI (`HeavenJo.exe`) with 3D viewport, FPV/Depth, telemetry plots, recording, and one-click WSL2 SITL button
- [ ] **M4**: USB PX4 HITL field tests, RealSense D435i real-flight module, automated SITL calibration button, and Diff-VLC / JEPA adapters

---

## License

MIT License
