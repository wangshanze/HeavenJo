# HeavenJo Architecture & Developer Guide / 架构与开发文档

## 1. Unified Architecture Overview / 统一架构总览

HeavenJo follows a **Single-Kernel, Dual-Frontend** architecture:
**One Rust Simulation Core (`heavenjo-core`), One Python Research API (`heavenjo`), One Native Desktop Studio (`HeavenJo.exe`).**

```text
        Python Research API (heavenjo)          HeavenJo Studio (HeavenJo.exe)
        ──────────────────────────────          ──────────────────────────────
        Gymnasium (HeavenJoEnv)                 3D HiDPI 4xMSAA MuJoCo Viewport
        Vectorized RL (HeavenJoVecEnv)          Scene & Adaptive XML Import
        World Models / PyTorch Export           Interactive Manual / MAV / SITL
        Reward / Termination / Logging          Onboard FPV RGB & D435i Depth
        MAVLink Client (pymavlink)              Real-time Telemetry & Console Log
                     │                                        │
                     │ PyO3 + Contiguous NumPy (GIL-free)     │ Native Rust
                     ▼                                        ▼
        ┌────────────────────────────────────────────────────────────────────┐
        │                  HeavenJo Rust Core (heavenjo-core)                │
        │                                                                    │
        │  6DoF RK4 Dynamics      Motor Lag & Drag     Compliant Ground      │
        │  SoftPX4 Controller     3-Layer CTBR Map     Battery Sag Model     │
        │  Canonical Airframes    Sensor Saturation    Domain Randomization  │
        │  Rayon CPU Batch Sim    Virtual PX4 UDP      PID-Owned PX4 SITL    │
        └────────────────────────────────────────────────────────────────────┘
                                          │
                                          │ Pose Sync ONLY (mj_forward, NEVER mj_step)
                                          ▼
        ┌────────────────────────────────────────────────────────────────────┐
        │            MuJoCo Visual & Geometric Collision Backend             │
        │    RGB / Metric Depth Rendering + Exact Obstacle Signed Distance   │
        └────────────────────────────────────────────────────────────────────┘
```

### Strict Architectural Invariants / 架构硬约束
1. **Single Authoritative Physics Kernel**: All 6-DoF rigid-body RK4 dynamics, motor lag, aerodynamics, compliant landing-gear contact, SoftPX4 control loops, 3-layer CTBR thrust mapping, sensor noise/saturation, domain randomization, and canonical airframe specs (`x500`, `iris`) live exclusively in `crates/heavenjo-core`.
2. **Zero Silent Fallback**: `heavenjo/_rust_core.py` requires the compiled `heavenjo_rs` PyO3 extension and raises an explicit `ImportError` if absent—never silently falling back to a duplicate Python dynamics engine.
3. **Decoupled MuJoCo Boundary**: `MuJoCoVisualBackend` (Python) and `heavenjo-sim` (Rust) use MuJoCo **solely** for 3D scene rendering (`mj_forward` on a `mocap="true"` body) and geometric obstacle distance/collision checks (`mj_geomDistance`). MuJoCo **never** integrates drone physics.
4. **True Physics vs Sensor Measurement Separation**: `QuadState` stores exact unclipped inertial acceleration (`acc_ned`) and specific force (`imu_accel_frd`) conserving discrete touchdown impulse. `SensorModel` applies realistic noise, bias, and hardware full-scale clipping (`±16g`, `±2000 deg/s`) without ever altering physical truth.
5. **PID/PGID-Owned PX4 Lifecycle**: WSL2 PX4 SITL runs in an isolated session (`setsid`) and per-instance working directory (`-i <id> -w <dir>`). Shutdown signals **only** the owned PID/PGID (`SIGTERM` → wait → `SIGKILL`), never global `pkill`.

---

## 2. Three Operating Modes / 三种标准运行方式

| Mode | Pipeline | Target Use Case | Dependencies |
|---|---|---|---|
| **Mode A: High-Speed Headless Research** | `Policy -> HeavenJoEnv / HeavenJoVecEnv -> PyO3 -> Rust BatchQuadSim` | RL, World Models, JEPA, Domain Randomization (20M+ CPU physics steps/s) | Python + `heavenjo_rs` (Zero GUI, zero MAVLink, zero WSL2) |
| **Mode B: Visualization & Debugging** | `Python / UI -> Rust Core / MAVLink UDP :14540 -> SoftPX4 -> HeavenJo Studio` | Interactive flight, RGB/D435i depth preview, pure-`pymavlink` algorithm debugging | `HeavenJo.exe` (standalone portable) |
| **Mode C: High-Fidelity Autopilot Verification** | `Policy -> MAVLink UDP :14540 -> Official PX4 SITL -> TCP :4560 -> Rust Physics` | EKF2 estimation, real PX4 Commander/Controller, Sim-to-Real validation | `HeavenJo.exe` or `RustSitlSim` + WSL2 PX4 |

---

## 3. Unified 3-Layer CTBR Physics / CTBR 三层物理语义

All control interfaces maintain identical physical semantics across `x500`, `iris`, and custom airframes:
1. **Physical Specific Thrust $c$ [$\text{m/s}^2$]** (`ControlMode.CTBR`): hover equilibrium is always $c = g = 9.80665\ \text{m/s}^2$, $\omega_{\text{req}} = \sqrt{mc / (N k_f)}$.
2. **Motor Command $u \in [0, 1]$** (`ControlMode.MOTOR` / `HIL_ACTUATOR_CONTROLS`): $\omega_{\text{cmd}}(u, V) = (\omega_{\text{idle}} + u(\omega_{\max} - \omega_{\text{idle}})) \cdot s_V$.
3. **PX4 Normalized Collective Thrust $T_{\text{norm}} \in [0, 1]$** (`ControlMode.CTBR_NORM` / `SET_ATTITUDE_TARGET.thrust` / `MPC_THR_HOVER`): aligned 1:1 with PX4 `FunctionMotors.hpp` ($k = \text{THR\_MDL\_FAC} = 1.0$):
   $$T_{\text{norm}}(u; k) = k u^2 + (1 - k) u$$

| Airframe | Mass (kg) | Hover $\omega$ (rad/s) | Hover Motor $u$ | Hover Normalized $T_{\text{norm}}$ ($k=1.0$) |
|---|---:|---:|---:|---:|
| `x500` (`4001_gz_x500`) | 2.0643 | 769.43 | 0.728744 | 0.531068 |
| `iris` (`10015_gazebo-classic_iris`) | 1.5350 | 802.75 | 0.702746 | 0.493852 |

---

## 4. Building from Source & Packaging / 编译与打包

```powershell
# 1. Build & install native Rust Python extension (PyO3 + NumPy)
maturin develop --release -m crates/heavenjo-py/Cargo.toml

# 2. Build Python wheels into dist/
maturin build --release -m crates/heavenjo-py/Cargo.toml --out dist
python -m pip wheel --no-deps --wheel-dir dist .

# 3. Run Rust core unit tests & Python core test suite
cargo test -p heavenjo-core --release
pytest -v tests/

# 4. Build standalone Windows HeavenJo Studio & portable ZIP
cargo build --release -p heavenjo-studio
powershell -ExecutionPolicy Bypass -File scripts/package_rust_release.ps1
```

## 5. 研究计划

[Real2Sim 机型辨识与三方验证计划](REAL2SIM_PLAN.md)
