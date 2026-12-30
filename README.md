# HeavenJo

**HeavenJo: Unified Rust Core + Python Research API — High-Speed Quadrotor Platform for RL, World Models, and PX4 Sim-to-Real.**

> *"Made in MuJoCo. Accelerated beyond real-time."*  
> **“一个 Rust 仿真内核，一套 Python 科研接口，一个可视化桌面程序。”**

---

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

- **Single Authoritative Physics Kernel (`crates/heavenjo-core`)**: All 6-DoF rigid-body RK4 dynamics, motor lag, aerodynamics, compliant landing-gear contact & crash detection, SoftPX4 cascaded control (`POS / VEL / ATT / CTBR / CTBR_NORM / MOTOR`), 3-layer CTBR thrust mapping, hardware-realistic `±16g / ±2000°/s` sensor saturation, domain randomization, and canonical PX4 airframe presets (`x500` `4001_gz_x500` & `iris` `10015_gazebo-classic_iris`) live exclusively in Rust Core.
- **Zero Silent Fallback**: `heavenjo` requires the compiled `heavenjo_rs` extension and raises `ImportError` if absent—guaranteeing bit-exact parity across RL training, Studio visualization, and PX4 SITL validation.
- **Decoupled MuJoCo Visual & Collision Backend**: MuJoCo renders 3D/FPV RGB/D435i metric depth and evaluates exact obstacle distances via `mj_forward` only—never double-integrating drone physics.
- **Detailed Design Docs**: See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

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
