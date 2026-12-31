# HeavenJo Official PX4 Airframes & Test Scenes Reference

This document records the primary upstream PX4-Autopilot references, verified physical and controller parameters, explicit modeling approximations, and visual/navigation specifications for all built-in airframes and scenes in HeavenJo.

---

## 1. Official PX4 Airframes (5 Distinct Vehicles)

All built-in airframe specifications are defined once in Rust Core (`crates/heavenjo-core/src/airframes.rs`) and shared identically across `heavenjo-core`, `heavenjo-py` (`heavenjo_rs`), `heavenjo-sim`, `heavenjo-studio`, Python (`heavenjo`), Virtual MAVLink, and WSL2 PX4 SITL.

**Primary Upstream Reference**: `PX4/PX4-Autopilot` (verified locally at commit `ff5b948436`).

### 1.1 Summary Comparison

| Key | Official PX4 Airframe ID | Class & Topology | Rotors | Mass (kg) | Inertia Diag `(Ixx, Iyy, Izz)` (kg·m²) | `kf` (N/(rad/s)²) | `w_idle / w_max` (rad/s) | `THR_MDL_FAC` | `u_hover` | `T_hover` (`MPC_THR_HOVER`) | Max Specific Thrust (m/s², TWR) | Battery | `MAV_TYPE` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `x500` | `4001_gz_x500` | Holybro X500 v2 500mm Symmetric-X Quad | 4 | 2.064 | `(0.02384, 0.02384, 0.04390)` | `8.54858e-6` | `150 / 1000` | 1.00 | 0.729 | 0.531 | 16.56 (1.69x) | 4S 4300mAh | 2 (Quad) |
| `iris` | `10015_gazebo-classic_iris` | 3DR Iris Wide Asymmetric-X Quad | 4 | 1.535 | `(0.03002, 0.02947, 0.05644)` | `5.84000e-6` | `100 / 1100` | 1.00 | 0.703 | 0.494 | 18.41 (1.88x) | 3S 3500mAh | 2 (Quad) |
| `px4vision` | `4006_gz_px4vision` | Holybro PX4Vision 284mm Compact Vision Quad | 4 | 1.520 | `(0.02938, 0.03041, 0.05673)` | `8.54858e-6` | `150 / 1000` | 0.30 | 0.600 | 0.528 | 22.50 (2.29x) | 4S 3300mAh | 2 (Quad) |
| `typhoon_h480` | `6011_gazebo-classic_typhoon_h480` | Yuneec Typhoon H480 486mm Hexarotor-X | 6 | 2.665 | `(0.03462, 0.03675, 0.03512)` | `8.54858e-6` | `100 / 1500` | 1.00 | 0.438 | 0.192 | 43.30 (4.42x) | 4S 5400mAh | 13 (Hex) |
| `qav250` | `4052_holybro_qav250` | Holybro QAV250 250mm Agile FPV Racer | 4 | 0.560 | `(0.00290, 0.00330, 0.00560)` | `1.95000e-6` | `150 / 2000` | 0.30 | 0.373 | 0.302 | 55.71 (5.68x) | 4S 1500mAh | 2 (Quad) |

*(Note: `T_hover = k * u_hover^2 + (1 - k) * u_hover` with `k = THR_MDL_FAC`, computed analytically by `heavenjo_core::ThrustMapper`.)*

### 1.2 Upstream Sources, Verified Gains & Documented Approximations

1. **`x500` (`4001_gz_x500`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d-posix/airframes/4001_gz_x500`, `Tools/simulation/gz/models/x500_base/model.sdf`.
   - **Geometry (FRD)**: 4 symmetric-X rotors at `(±0.174, ±0.174, -0.060)` m; `km = 0.016`, `rotor_drag = 8.06428e-5`, `tau_up/down = 0.0125 / 0.025 s`, `collision_radius = 0.34 m`, `landing_gear_height = 0.08 m`.
   - **Visual**: Official Holybro X500 v2 STL meshes (`assets/drones/x500/x500.xml`).

2. **`iris` (`10015_gazebo-classic_iris`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d-posix/airframes/10015_gazebo-classic_iris`, `Tools/simulation/gazebo-classic/sitl_gazebo-classic/models/iris/iris.sdf.jinja`.
   - **Geometry (FRD)**: Wide asymmetric-X rotors at `(+0.13, ±0.22, -0.023)` and `(-0.13, ±0.20, -0.023)` m; `km = 0.06`, `rotor_drag = 1.75e-4`, `collision_radius = 0.31 m`, `landing_gear_height = 0.12 m`.
   - **Visual**: `assets/drones/iris/iris.xml`.

3. **`px4vision` (`4006_gz_px4vision`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d-posix/airframes/4006_gz_px4vision`, `Tools/simulation/gz/models/px4vision/model.sdf`.
   - **Verified physical parameters**: `base_link = 1.5 kg` + `4 × 0.005 kg` rotors = `1.520 kg`; parallel-axis composite inertia `(0.029376, 0.030410, 0.056725)` kg·m²; compact FRD rotor positions `(±0.0935, ±0.107, -0.030)` m (284 mm diagonal); `kf = 8.54858e-6`, `km = 0.06`, `tau_up/down = 0.0125 / 0.025 s`, `rotor_drag = 8.06428e-4`, `rolling_moment = 1e-6`.
   - **Verified PX4 gains (`4006_gz_px4vision`)**: `THR_MDL_FAC = 0.3`, `MC_ROLLRATE_D = MC_PITCHRATE_D = 0.0015`, `MC_YAWRATE_P = 0.30`, `MPC_XY_VEL_MAX = 5.0`, `MPC_XY_VEL_P_ACC = 1.58`, `MPC_Z_VEL_P_ACC = 5.0`, `MPC_Z_VEL_I_ACC = 3.0`, `BAT1_N_CELLS = 4`.
   - **Approximations**: Upstream `4006_gz_px4vision` sets `SIM_GZ_EC_MIN = 150` and `SIM_GZ_EC_MAX = 1100`, while `px4vision/model.sdf`'s `gz-sim-multicopter-motor-model-system` clamps at `<maxRotVelocity>1000</maxRotVelocity>`; HeavenJo uses `w_idle = 150.0, w_max = 1000.0` matching the SDF actuator saturation limit. Visual geometry (`assets/drones/px4vision/px4vision.xml`) uses lightweight procedural MJCF matching the compact 284 mm chassis and front stereo depth visor.

4. **`typhoon_h480` (`6011_gazebo-classic_typhoon_h480`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d-posix/airframes/6011_gazebo-classic_typhoon_h480`, `Tools/simulation/gazebo-classic/sitl_gazebo-classic/models/typhoon_h480/typhoon_h480.sdf.jinja`.
   - **Verified physical parameters**: 6-rotor Hexarotor-X (`CA_ROTOR_COUNT = 6`, `MAV_TYPE = 13`) using exact Moore-Penrose pseudo-inverse allocation (`B^+ = B^T (B B^T)^-1`) in `heavenjo_core::PX4ControlAllocator`. Total mass sums all 14 SDF links (`base_link 2.02 + 4×cgo3_gimbal 0.40 + 2×legs 0.20 + imu 0.015 + 6×rotors 0.030 = 2.665 kg`); composite diagonal inertia `(0.034618, 0.036752, 0.035117)` kg·m² is computed via parallel-axis theorem about the system CoM. Motor constants from SDF: `kf = 8.54858e-6`, `km = 0.06`, `w_max = 1500.0`, `tau_up/down = 0.0125 / 0.025 s`, `rotor_drag = 8.06428e-4`, `landing_gear_height = 0.21 m` (matching SDF leg `z = -0.207 m`).
   - **Verified PX4 gains (`6011_gazebo-classic_typhoon_h480`)**: `MC_ROLL_P = MC_PITCH_P = 9.0`, `MC_ROLLRATE_P = MC_PITCHRATE_P = 0.08`, `MC_ROLLRATE_I = MC_PITCHRATE_I = 0.04`, `MC_ROLLRATE_D = MC_PITCHRATE_D = 0.001`, `MPC_XY_VEL_P_ACC = 3.0`, `MPC_XY_VEL_I_ACC = 4.0`.
   - **Approximations**: (a) The 3-axis CGO3 gimbal and retractable legs are rigidized into the single 6-DoF rigid body with exact composite mass/inertia (no articulated gimbal or landing-gear servo joints). (b) Upstream SDF rotor poses carry a `~1 mm` CAD mesh origin offset relative to `base_link` inertial CoM; HeavenJo centers the 6 rotors symmetrically at exact 60° Hex-X angles on the SDF arm radius `R = 0.242705 m` (`z = -0.082219 m`), matching `6011`'s exact `CA_ROTOR0..5` direction ratios `(0, ±1), (±0.866025, ±0.5)` and eliminating artificial open-loop pitch bias. Visual geometry (`assets/drones/typhoon_h480/typhoon_h480.xml`) uses procedural MJCF with 6 angled booms, T-skids, and underslung CGO3 camera sphere.

5. **`qav250` (`4052_holybro_qav250`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d/airframes/4052_holybro_qav250` (and upstream PX4 reference `https://docs.px4.io/main/en/frames_multicopter/holybro_qav250_pixhawk4_mini`).
   - **Verified PX4 gains (`4052_holybro_qav250`)**: `THR_MDL_FAC = 0.3`, `BAT1_N_CELLS = 4`, `MC_ROLL_P = MC_PITCH_P = 8.0`, `MC_YAW_P = 4.0`, `MC_ROLLRATE_MAX = MC_PITCHRATE_MAX = 1200 deg/s`, `MC_YAWRATE_MAX = 600 deg/s`, `MC_ROLLRATE_P = 0.076`, `MC_ROLLRATE_I = 0.30`, `MC_ROLLRATE_D = 0.0012`, `MC_PITCHRATE_P = 0.082`, `MC_PITCHRATE_I = 0.35`, `MC_PITCHRATE_D = 0.0012`, `MC_YAWRATE_P = 0.25`, `MC_YAWRATE_I = 0.30`, `IMU_DGYRO_CUTOFF = 45 Hz`, `MPC_THR_MIN = 0.05`, `MPC_Z_VEL_I_ACC = 1.7`, square-X PX4 rotor numbering.
   - **Approximations**: `4052_holybro_qav250` is an official PX4 hardware airframe (no upstream Gazebo SDF exists in `PX4-Autopilot`). Physical parameters are modeled from the Holybro QAV250 Pixhawk4-Mini kit geometry: exact 250 mm diagonal wheelbase `(±0.0884, ±0.0884, -0.025)` m, `0.560 kg` AUW with 4S 1500 mAh LiPo, `I = (0.0029, 0.0033, 0.0056)` kg·m², and 2205/5-inch propulsion (`kf = 1.95e-6`, `w_max = 2000 rad/s`, `tau_up/down = 0.009 / 0.018 s`, analytical `T_hover = 0.302` closely matching upstream `MPC_THR_HOVER = 0.25`). Visual geometry (`assets/drones/qav250/qav250.xml`) models the slim dual-plate carbon frame, red standoffs/motors, top-mounted 4S pack, front FPV lens, and rear VTX antenna.

### 1.3 WSL2 PX4 SITL Integration Notes
`heavenjo_core::PX4HilBridge::spawn_owned_wsl2_px4` launches real PX4 SITL (`PX4_SIM_MODEL=none_iris`, TCP lockstep `:4560+i`) and injects per-airframe `CA_ROTOR_COUNT`, `CA_ROTOR{i}_{PX,PY,KM}`, `PWM_MAIN_FUNC{1..N}` (enabling channels 5 & 6 for 6-rotor `typhoon_h480`), `MAV_TYPE`, `THR_MDL_FAC`, `MPC_THR_HOVER`, `BAT1_N_CELLS`, and all upstream rate/attitude/position PID gains. All 5 built-in airframes (`x500`, `iris`, `px4vision`, `typhoon_h480`, `qav250`) pass closed-loop `02_mavlink_offboard_demo.py` flights on real WSL2 PX4 SITL firmware.

### 1.4 Visual Airframe Lineup
Preview render comparing all 5 airframes at identical camera scale (`0.95 m` tracking distance):
- `docs/images/preview_airframes_lineup.png`

---

## 2. Built-in Test Scenes (4 Scenes, 20 Aircraft × Scene Pairs)

| Key | XML File | Environment | Usable Default Start (NED) | Default `goal_marker` (NED) | Primary Collision Test Obstacle (NED) |
| --- | --- | --- | --- | --- | --- |
| `slalom_tilted_gap` | `assets/scenes/slalom_tilted_gap.xml` | Indoor Slalom & Tilted Narrow Gap | `[1.0, 0.0, -1.5]` | `[14.5, 0.0, -1.65]` | `geom_pole_1` at `[4.0, -0.55, -1.5]` |
| `courtyard_pillars` | `assets/scenes/courtyard_pillars.xml` | Open Courtyard with Pillars | `[1.0, 0.0, -1.5]` | `[13.5, 0.0, -1.60]` | `geom_pillar_1` at `[4.0, -0.55, -1.5]` |
| `warehouse_logistics` | `assets/scenes/warehouse_logistics.xml` | Indoor Warehouse Logistics Center (32 m × 20 m × 8.5 m) | `[1.0, 0.0, -1.5]` | `[24.5, 0.0, -2.20]` | `aisle_cargo_1` at `[9.8, -1.20, -0.70]` |
| `industrial_park` | `assets/scenes/industrial_park.xml` | Outdoor Sunlit Industrial Park (48 m × 36 m compound) | `[1.0, 0.0, -1.5]` | `[28.0, 0.0, -3.00]` | `silo_1` at `[6.6, 8.40, -3.0]` |

### 2.1 Warehouse Logistics Center (`warehouse_logistics`)
- **Layout**: 32 m × 20 m × 8.5 m indoor fulfillment center with 3 west-wall loading dock bays (sectional doors, rubber bumpers, steel bollards, dock levelers, red/green dock traffic lights), inbound UAV launch box & zebra crosswalk at `x ∈ [0, 4]`, central forklift aisle (`y ∈ [-2.15, +2.15]`) and cross-aisle (`x ∈ [13.8, 16.6]`), varied-height selective steel pallet racks (2-tier 2.8 m, 3-tier 4.0 m, 4-tier 5.4 m, and 6.0 m north perimeter racks) populated with wooden Europallets, cardboard cartons, blue logistics totes, shrink-wrapped loads, wooden crates, and red drums, plus an overhead yellow aisle gantry (`4.1 m` clear height) and high-bay LED trusses.
- **Flyable Route**: Launch cleanly from `[1.0, 0.0, -1.5]` NED (`0` initial collisions for all 5 airframes including `typhoon_h480` `r = 0.38 m`), fly east down the main aisle weaving around offset staged pallet stacks at `x = 9.8` and `x = 18.2` (or over them above `2.0 m` AGL) and under the `4.1 m` gantry to the outbound dispatch goal `[24.5, 0.0, -2.2]`.
- **Cutaway & Optics**: South wall and roof deck/trusses are in MuJoCo `group="1"` (automatically hidden in `overview_cam`, visible in `fpv_cam`); `<statistic extent="18"/>` and `znear = 0.003` guarantee `5.4 cm` near-plane clearance for crisp depth maps.
- **Preview Renders**:
  - Overview: `docs/images/preview_warehouse_overview.png`
  - FPV RGB + Metric Depth: `docs/images/preview_warehouse_fpv.png`

### 2.2 Outdoor Industrial Park (`industrial_park`)
- **Layout**: Sunlit outdoor industrial processing and logistics park with an infinite natural horizon ground plane (`size="0 0 0.1"`), paved asphalt main service road (`y ∈ [-3.1, +3.1]`) and cross-road (`x ∈ [14.8, 19.6]`) with white shoulders, dashed yellow centerlines, and a painted `H` launch helipad at `(1.0, 0.0)`. Surrounded by a Main Fabrication Hall (bay doors, clerestory windows, rooftop HVAC chillers, exhaust stack), a 3-silo + horizontal pressure vessel Tank Farm inside a concrete containment bund, an elevated Overhead Steel Pipe Bridge spanning the service road (`5.0 m` flight clearance) carrying color-coded steam/gas/water pipelines, stacked 20 ft shipping containers, an electrical substation transformer yard, streetlights, roadside equipment skid, a Control & Ops Building with comms dish, and multi-layered trees & trimmed hedges.
- **Flyable Route**: Launch cleanly from the painted `H` helipad at `[1.0, 0.0, -1.5]` NED, fly east down the wide 6.2 m asphalt corridor cleanly underneath the `5.0 m` overhead pipe bridge (or climb over buildings/silos for aerial inspection) to the East Utility Yard goal `[28.0, 0.0, -3.0]`.
- **Optics**: `<statistic extent="22"/>` and `znear = 0.002` guarantee `4.4 cm` near-plane clearance with zero horizon clipping.
- **Preview Renders**:
  - Overview: `docs/images/preview_industrial_overview.png`
  - FPV RGB + Metric Depth: `docs/images/preview_industrial_fpv.png`
