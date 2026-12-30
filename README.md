# HeavenJo

**HeavenJo: Accelerate Your Aerial Simulation — Native Rust + MuJoCo Quadrotor Engine for RL, VLA, and PX4 Sim2Real.**

> *"Made in MuJoCo. Accelerated beyond real-time."*  
> **“造于 MuJoCo，加速超越实时。”**

---

## Architecture (v0.2 Native Rust Engine)

- **Native Rust Core (`crates/heavenjo-core`)**: Official PX4-aligned 6-DoF rigid-body & asymmetric motor dynamics (`x500` `4001_gz_x500` & `iris` `10015_gazebo-classic_iris`), 1:1 PX4 cascaded SoftPX4 controller (`POS / VEL / ATT / CTBR / MOTOR`), Rayon parallel batch simulation, pure-Rust MAVLink v2 UDP `:14540` Virtual PX4 server, and TCP `:4560` WSL2 PX4 SITL lockstep bridge.
- **Zero-Copy MuJoCo GPU Renderer (`crates/heavenjo-sim`)**: ABI-exact C shim directly loading `mujoco.dll` at runtime; renders 3D scenes straight onto the native OpenGL framebuffer with zero CPU pixel copy + exact `mj_geomDistance` collision detection (mocap-vs-mocap + static walls) + resize-safe linear metric FPV depth.
- **Native 120–144 FPS Desktop Studio (`crates/heavenjo-studio` → `HeavenJo.exe`)**: Built with `eframe/egui` + `egui_plot` + native OpenGL (`glow`). Clean 中文 / English UI, 3-way Flight Control Source (`Manual Soft PX4` / `Python MAVLink :14540` / `WSL2 PX4 SITL :4560`), real physical crash bounce & disarm, horizon-leveled Chase camera, and smooth mouse Orbit/Pan/Zoom + WASD/RF/QE flight.
- **Native Python RL / VLA / JEPA Bindings (`crates/heavenjo-py` → `import heavenjo_rs`)**: PyO3 + Rayon extension giving Python/PyTorch/Gymnasium scripts **100×–1000× real-time** simulation speed with zero ROS and zero Gazebo.

---

## Quick Start

### 1. Launch Native Rust Desktop Studio (`HeavenJo.exe`)
```powershell
cargo run --release -p heavenjo-studio
```
Or build the standalone native binary (`dist/HeavenJo.exe` + `mujoco.dll` + `assets/`):
```powershell
cargo build --release -p heavenjo-studio
```

### 2. High-Speed Python RL / JEPA Bindings (`heavenjo_rs`)
```powershell
maturin develop --release -m crates/heavenjo-py/Cargo.toml
```

```python
import heavenjo_rs

# Single quadrotor (>1,000x real-time on 1 CPU core!)
sim = heavenjo_rs.RustQuadSim("x500")
sim.reset([0.0, 0.0, -1.5], hover_init=True, armed=True)
state_13d = sim.step([2.0, 0.0, 0.0, 0.0], mode="velocity")

# Multi-threaded Rayon batch simulator (millions of physics steps/sec!)
vec = heavenjo_rs.RustBatchQuadSim(256, airframe="x500")
vec.reset_all([0.0, 0.0, -1.5], hover_init=True)
states = vec.step_batch([[2.0, 0.0, 0.0, 0.0]] * 256, mode="velocity")
```

### 3. Universal `pymavlink` Offboard Control (Sim / WSL2 SITL / Real PX4)
Switch HeavenJo Studio to **② Python MAVLink (`UDP :14540`)** (or **③ WSL2 PX4 SITL (`TCP :4560`)**), then run:
```powershell
python examples/02_mavlink_offboard_demo.py --url udpin:0.0.0.0:14540
```

---

## License

MIT License
