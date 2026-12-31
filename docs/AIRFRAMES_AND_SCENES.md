# HeavenJo PX4 Airframes and Test Scenes

This document records the primary upstream PX4-Autopilot references, verified physical and controller parameters, explicit modeling approximations, and visual/navigation specifications for all built-in airframes and scenes in HeavenJo.

---

## 1. Five simulated airframes based on PX4 presets

All built-in airframe specifications are defined once in Rust Core (`crates/heavenjo-core/src/airframes.rs`) and shared identically across `heavenjo-core`, `heavenjo-py` (`heavenjo_rs`), `heavenjo-sim`, `heavenjo-studio`, Python (`heavenjo`), Virtual MAVLink, and WSL2 PX4 SITL.

The upstream reference is [PX4-Autopilot at ff5b948436](https://github.com/PX4/PX4-Autopilot/tree/ff5b9484369b714763db9638517c08df0c242237). The airframe IDs identify the source presets. Mass properties, thrust mapping and control allocation below describe the HeavenJo simulation. Body drag, battery discharge, collision spheres and landing contact are approximations. Each simulation uses one rigid body with diagonal inertia. The rotor yaw coefficient used for allocation is separate from the physical motor moment constant.

### 1.1 Summary Comparison

| Key | Official PX4 Airframe ID | Class & Topology | Rotors | Mass (kg) | Inertia Diag `(Ixx, Iyy, Izz)` (kg·m²) | `kf` (N/(rad/s)²) | `w_idle / w_max` (rad/s) | `THR_MDL_FAC` | `u_hover` | `T_hover` (`MPC_THR_HOVER`) | Max Specific Thrust (m/s², TWR) | Battery | `MAV_TYPE` |
| --- | --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `x500` | `4001_gz_x500` | Holybro X500 v2 500mm Symmetric-X Quad | 4 | 2.064 | `(0.02385, 0.02385, 0.04389)` | `8.54858e-6` | `150 / 1000` | 1.00 | 0.729 | 0.531 | 16.56 (1.69x) | 4S 4300mAh | 2 (Quad) |
| `iris` | `10015_gazebo-classic_iris` | 3DR Iris Wide Asymmetric-X Quad | 4 | 1.535 | `(0.03002, 0.02947, 0.05645)` | `5.84000e-6` | `100 / 1100` | 1.00 | 0.703 | 0.494 | 18.41 (1.88x) | 3S 3500mAh | 2 (Quad) |
| `px4vision` | `4006_gz_px4vision` | Holybro PX4Vision 284mm Compact Vision Quad | 4 | 1.520 | `(0.02938, 0.03041, 0.05673)` | `8.54858e-6` | `150 / 1000` | 0.30 | 0.600 | 0.528 | 22.50 (2.29x) | 4S 3300mAh | 2 (Quad) |
| `typhoon_h480` | `6011_gazebo-classic_typhoon_h480` | Yuneec Typhoon H480 486mm Hexarotor-X | 6 | 2.665 | `(0.03462, 0.03675, 0.03512)` | `8.54858e-6` | `100 / 1500` | 1.00 | 0.438 | 0.192 | 43.30 (4.42x) | 4S 5400mAh | 13 (Hex) |
| `qav250` | `4052_holybro_qav250` | Holybro QAV250 250mm Agile FPV Racer | 4 | 0.560 | `(0.00290, 0.00330, 0.00560)` | `1.95000e-6` | `150 / 2000` | 0.30 | 0.373 | 0.302 | 55.71 (5.68x) | 4S 1500mAh | 2 (Quad) |

*(Note: `T_hover = k * u_hover^2 + (1 - k) * u_hover` with `k = THR_MDL_FAC`, computed analytically by `heavenjo_core::ThrustMapper`.)*

### 1.2 Upstream Sources, Verified Gains & Documented Approximations

1. **`x500` (`4001_gz_x500`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d-posix/airframes/4001_gz_x500`, `Tools/simulation/gz/models/x500_base/model.sdf`.
   - **Geometry (FRD)**: 4 symmetric-X rotors at `(±0.174, ±0.174, -0.060)` m; `km = 0.016`, `rotor_drag = 8.06428e-5`, `tau_up/down = 0.0125 / 0.025 s`, `collision_radius = 0.34 m`, `landing_gear_height = 0.08 m`.
   - The model uses the SDF arm positions for allocation. Inertia adds the four rotor masses as point loads to the base diagonal. Firmware allocator coordinates and individual link inertia tensors can differ.
   - **Visual**: Official Holybro X500 v2 STL meshes (`assets/drones/x500/x500.xml`).

2. **`iris` (`10015_gazebo-classic_iris`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d-posix/airframes/10015_gazebo-classic_iris`, `Tools/simulation/gazebo-classic/sitl_gazebo-classic/models/iris/iris.sdf.jinja`.
   - **Geometry (FRD)**: Wide asymmetric-X rotors at `(+0.13, ±0.22, -0.023)` and `(-0.13, ±0.20, -0.023)` m; `km = 0.06`, `rotor_drag = 1.75e-4`, `collision_radius = 0.31 m`, `landing_gear_height = 0.12 m`.
   - The model follows the unequal SDF front and rear arm spans for allocation. Its diagonal inertia includes the point loads of the rotors. The IMU contributes to mass only.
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
   - **Approximations**: (a) The 3-axis CGO3 gimbal and retractable legs are rigidized into the single 6-DoF rigid body using the sum of link masses and an approximate diagonal inertia from link offsets (no articulated gimbal or landing-gear servo joints). (b) Upstream SDF rotor poses carry a `~1 mm` CAD mesh origin offset relative to `base_link` inertial CoM; HeavenJo centers the 6 rotors symmetrically at exact 60° Hex-X angles on the SDF arm radius `R = 0.242705 m` (`z = -0.082219 m`), matching `6011`'s exact `CA_ROTOR0..5` direction ratios `(0, ±1), (±0.866025, ±0.5)` and eliminating artificial open-loop pitch bias. Visual geometry (`assets/drones/typhoon_h480/typhoon_h480.xml`) uses procedural MJCF with 6 angled booms, T-skids, and underslung CGO3 camera sphere.

5. **`qav250` (`4052_holybro_qav250`)**
   - **Upstream files**: `ROMFS/px4fmu_common/init.d/airframes/4052_holybro_qav250` (and upstream PX4 reference `https://docs.px4.io/main/en/frames_multicopter/holybro_qav250_pixhawk4_mini`).
   - **Verified PX4 gains (`4052_holybro_qav250`)**: `THR_MDL_FAC = 0.3`, `BAT1_N_CELLS = 4`, `MC_ROLL_P = MC_PITCH_P = 8.0`, `MC_YAW_P = 4.0`, `MC_ROLLRATE_MAX = MC_PITCHRATE_MAX = 1200 deg/s`, `MC_YAWRATE_MAX = 600 deg/s`, `MC_ROLLRATE_P = 0.076`, `MC_ROLLRATE_I = 0.30`, `MC_ROLLRATE_D = 0.0012`, `MC_PITCHRATE_P = 0.082`, `MC_PITCHRATE_I = 0.35`, `MC_PITCHRATE_D = 0.0012`, `MC_YAWRATE_P = 0.25`, `MC_YAWRATE_I = 0.30`, `IMU_DGYRO_CUTOFF = 45 Hz`, `MPC_THR_MIN = 0.05`, `MPC_Z_VEL_I_ACC = 1.7`, square-X PX4 rotor numbering.
   - **Approximations**: `4052_holybro_qav250` is an official PX4 hardware airframe (no upstream Gazebo SDF exists in `PX4-Autopilot`). Physical parameters are modeled from the Holybro QAV250 Pixhawk4-Mini kit geometry: exact 250 mm diagonal wheelbase `(±0.0884, ±0.0884, -0.025)` m, `0.560 kg` AUW with 4S 1500 mAh LiPo, `I = (0.0029, 0.0033, 0.0056)` kg·m², and 2205/5-inch propulsion (`kf = 1.95e-6`, `w_max = 2000 rad/s`, `tau_up/down = 0.009 / 0.018 s`, analytical `T_hover = 0.302` compared with upstream `MPC_THR_HOVER = 0.25`). Visual geometry (`assets/drones/qav250/qav250.xml`) models the slim dual-plate carbon frame, red standoffs/motors, top-mounted 4S pack, front FPV lens, and rear VTX antenna.

### 1.3 Flight tests and model selection

WSL2 runs the PX4 SITL executable with `PX4_SIM_MODEL=none_iris` and a TCP lockstep connection on port `4560 + instance_id`. HeavenJo supplies dynamics and overrides rotor geometry, output assignments, vehicle type, thrust mapping, battery cell count and selected controller gains. This exercises the firmware with the HeavenJo plant. Loading an upstream Gazebo world or validating physical USB hardware is outside this test.

The H480 uses six independent motor outputs including PWM channels 5 and 6. The allocator forms a four-row effectiveness matrix from the FRD arms and yaw coefficients, applies its pseudoinverse and normalizes the resulting columns. Limits and saturation can change the realized wrench. In the Python HIL bridge, `PX4HILConfig.num_rotors` defaults to four before the first exchange. A successful launch uses the chosen specification. Each exchange follows the length of `state.motor_omega`, including serial and disconnected TCP calls.

The standalone demo uses a valid explicit `--hover-thrust` override first. Otherwise it attempts to read `MPC_THR_HOVER` for 1.5 seconds. If the parameter is unavailable, Studio supplies the active model via `--airframe`. For a manual simulation launch, pass the matching name. Without a recognized preset or valid thrust the demo stops before arming. The fallback values are rounded from the simulator thrust mapper and are specific to these presets.

| Preset | Normalized fallback |
| --- | ---: |
| x500 | 0.531068 |
| iris | 0.493852 |
| px4vision | 0.528306 |
| typhoon_h480 | 0.192230 |
| qav250 | 0.302358 |

The 1.5 m demo assumes a local NED origin at launch height. Every fresh accepted position must have finite altitude at or below 2.5 m. Climb requires at least five samples at or above 1.25 m spanning at least 0.8 s of continuous measurement time. HOLD confirmation requires a new armed AUTO/LOITER heartbeat and a fresh in-range position after the request. Exceeding the ceiling fails the run and requests HOLD if armed. The aircraft can keep climbing during braking. This check provides no physical altitude guarantee.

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

### 2.1 Warehouse logistics

The 32 m by 20 m warehouse has an 8.5 m roof, a polished concrete floor, clerestory windows, overhead lights, loading doors and a marked pedestrian crossing. Shelves carry wrapped freight, strapped cartons and totes. Staged loads intrude into opposite sides of the main aisle at N = 9.8 m and 18.2 m. From the default start, follow the centerline north (+N) at 2.5 m above the floor, pass under the 4.1 m gantry, then descend to the dispatch goal. The overview hides the roof and near wall for visibility while their collision geometry stays active.

![Warehouse cutaway](images/preview_warehouse_overview.png)
![Warehouse aisle and depth](images/preview_warehouse_fpv.png)

### 2.2 Industrial park

A 6.2 m asphalt lane connects the launch pad to the utility yard. The processing area includes silos, a pipe bridge with striped supports, a fabrication hall, stacked containers and an operations building. Fencing, roadside planting, a parked vehicle, utility equipment and distant factory facades give visual scale. Follow the centerline north (+N) at 2.4 m under the 5 m pipe bridge and climb to the 3 m goal. Lamp arms are solid. The first arm intersects the vehicle at NED `[4, -2.8, -6.1]` and clears it at `[4, -2.8, -5.5]` for all five models.

![Industrial park overview](images/preview_industrial_overview.png)
![Industrial lane and depth](images/preview_industrial_fpv.png)

### 2.3 Reading the renders

Both overviews show the X500 at the default start. Each paired image uses a level vehicle pose at NED `[5, 0, -1.7]` facing north. The left half is MuJoCo RGB. The right half shows depth clipped to 0 through 10 m, colored from warm near surfaces to dark blue at the far limit using `1 - (depth / 10)^0.72`. These PNGs are illustrative. Use the raw depth array for metric measurements.

Obstacles use simplified collision primitives against the airframe sphere. Painted lines, labels, trim and surface details can appear in RGB and depth without individual contact surfaces. Keep the adjacent `textures` folder with the scene XMLs. The portable package stores these files in `assets/scenes`. The Python wheel bundles the same assets inside `heavenjo/assets` and requires the matching native `heavenjo_rs` wheel.
