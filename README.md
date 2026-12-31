<p align="center">
  <img src="assets/icons/heavenjo-mark-transparent-1024.png" alt="HeavenJo" width="160" />
</p>

<h1 align="center">HeavenJo</h1>

<p align="center">
  <strong>Made in MuJoCo. Accelerated beyond real-time.</strong>
</p>

<p align="center">
  <strong>One Rust Simulation Core. One Python Research API. One Native Visual Studio.</strong><br/>
  High-speed, high-fidelity quadrotor simulation platform for RL, World Models, autonomous flight, and PX4 Sim-to-Real.<br/>
  <sub>一个 Rust 仿真内核，一套 Python 科研接口，一个可视化桌面程序。</sub>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/release-v0.2.0-2F7CF6?style=flat-square" alt="Release v0.2.0" />
  <img src="https://img.shields.io/badge/core-Rust_1.8x-DEA584?style=flat-square&logo=rust&logoColor=white" alt="Rust Core" />
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/license-MIT-3FB950?style=flat-square" alt="MIT License" />
  <br/>
  <img src="https://img.shields.io/badge/Windows-Native_Studio-0078D6?style=flat-square&logo=windows&logoColor=white" alt="Windows" />
  <img src="https://img.shields.io/badge/WSL2-PX4_SITL-FCC624?style=flat-square&logo=linux&logoColor=black" alt="WSL2 PX4 SITL" />
  <img src="https://img.shields.io/badge/MuJoCo-HiDPI_4xMSAA-4B5563?style=flat-square" alt="MuJoCo" />
  <img src="https://img.shields.io/badge/PyO3-NumPy_Batch_RL-A78BFA?style=flat-square" alt="PyO3 Batch RL" />
</p>

---

[Airframe import and model sources](docs/AIRFRAMES_AND_SCENES.md) | [SoftPX4 and PX4 SITL measurements](docs/PX4_PARITY.md) | [Real2Sim plan](docs/REAL2SIM_PLAN.md)

## Unified Architecture (`v0.2.0`)

```text
        Python Research API (heavenjo)          HeavenJo Studio (HeavenJo.exe)
        ──────────────────────────────          ──────────────────────────────
        Gymnasium (HeavenJoEnv)                 3D HiDPI 4xMSAA MuJoCo Viewport
        Vectorized RL (HeavenJoVecEnv)          Scene & Adaptive XML Import
        World Models / PyTorch Export           Manual / MAV / WSL2 SITL Modes
        Custom Algorithms & Rewards             Onboard FPV RGB & D435i Depth
        Pure-pymavlink Client                   Real-time Plots & Console Log
                     │                                        │
                     │ PyO3 + Contiguous NumPy (GIL-free)     │ Native Rust
                     ▼                                        ▼
        ┌────────────────────────────────────────────────────────────────────┐
        │                  HeavenJo Rust Core (heavenjo-core)                │
        │  6DoF RK4 · Motor Lag · Compliant Ground · SoftPX4 · 3-Layer CTBR  │
        │  Canonical Airframes · Sensor Saturation · Domain Randomization    │
        │  Rayon CPU Batch Sim · Virtual PX4 UDP · PID-Owned PX4 SITL Bridge │
        └────────────────────────────────────────────────────────────────────┘
```

- **Single Authoritative Physics Kernel (`crates/heavenjo-core`)**: All 6-DoF rigid-body RK4 dynamics, N-rotor control allocation (`4`–`8` rotors via Moore-Penrose pseudo-inverse), motor lag, aerodynamics, compliant landing-gear contact & crash detection, SoftPX4 cascaded control (`POS / VEL / ATT / CTBR / CTBR_NORM / MOTOR`), 3-layer CTBR thrust mapping, hardware-realistic `±16g / ±2000°/s` sensor saturation, domain randomization, and **5 official PX4 airframes** (`x500` `4001_gz_x500`, `iris` `10015_gazebo-classic_iris`, `px4vision` `4006_gz_px4vision`, `typhoon_h480` `6011_gazebo-classic_typhoon_h480` 6-rotor hex, and `qav250` `4052_holybro_qav250`) live exclusively in Rust Core.
- **Zero Silent Fallback**: `heavenjo` requires the compiled `heavenjo_rs` extension and raises `ImportError` if absent—guaranteeing bit-exact parity across RL training, Studio visualization, and PX4 SITL validation.
- **Decoupled MuJoCo Visual & Collision Backend**: MuJoCo renders 3D/FPV RGB/D435i metric depth and evaluates exact obstacle distances via `mj_forward` only—never double-integrating drone physics. Built-in scenes include `slalom_tilted_gap`, `courtyard_pillars`, `warehouse_logistics`, and `industrial_park`.
- **Detailed Design Docs**: See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [docs/AIRFRAMES_AND_SCENES.md](docs/AIRFRAMES_AND_SCENES.md).

---

## Three Operating Modes

### Mode A: High-Speed Headless Research (RL & World Models — CPU Multi-Threaded)

```python
from heavenjo import GRAVITY, HeavenJoEnv, HeavenJoVecEnv, DomainRandConfig
import numpy as np

# 1. Single-env Gymnasium API (no GUI, no MAVLink, no WSL2)
env = HeavenJoEnv(airframe="x500", control_mode="ctbr", physics_hz=250, control_hz=50)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(np.array([GRAVITY, 0.0, 0.0, 0.0]))

# 2. High-throughput Rayon CPU parallel batch simulator (contiguous NumPy, GIL-free)
vec = HeavenJoVecEnv(
    num_envs=1024,
    airframe="x500",
    control_mode="ctbr",
    physics_hz=250,
    control_hz=50,
    domain_rand=DomainRandConfig(enabled=True, mass_scale_range=(0.85, 1.15)),
)
vec.reset_all()
res = vec.step_batch(np.tile([GRAVITY, 0.0, 0.0, 0.0], (1024, 1)))
# Separated Ground Truth (res.ground_truth) vs Sensor Observation (res.observations, res.imu)
```

Run the included Mode A benchmark example:
```powershell
python examples/03_vec_env_rl_benchmark.py
```

### Mode B: Interactive Visualization & Algorithm Debugging (`HeavenJo.exe`)

Launch the standalone Windows desktop Studio (or `cargo run --release -p heavenjo-studio`):
- Switch to **MAV** (`Virtual PX4 UDP :14540`) and click **演示飞行 / Run Demo**, or run your own pure-`pymavlink` script:
```powershell
python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540
```

### Mode C: High-Fidelity Official PX4 SITL Validation (`WSL2 · TCP :4560`)

Switch Studio to **SITL** and click **启动 WSL2 PX4 / Launch PX4** (PID/PGID-owned isolated PX4 instance, zero global `pkill`), then connect identical pure-`pymavlink` offboard code over UDP `:14540`.

---

## Installation & Development

```powershell
# Install Python wheels (after building or from release artifacts)
pip install dist/heavenjo_rs-0.2.0-cp310-cp310-win_amd64.whl dist/heavenjo-0.2.0-py3-none-any.whl

# Or build from source
maturin develop --release -m crates/heavenjo-py/Cargo.toml
pip install --no-deps -e .

# Run Rust & Python automated test suites
cargo test -p heavenjo-core --release
pytest -v tests/
```

---

## License

MIT License
