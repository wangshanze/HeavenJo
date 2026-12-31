# HeavenJo PX4 Airframes and Test Scenes

This document records the primary upstream PX4-Autopilot references, verified physical and controller parameters, explicit modeling approximations, and visual/navigation specifications for all built-in airframes and scenes in HeavenJo.

---

## 1. Five simulated airframes based on PX4 presets

The [pinned catalog](../assets/px4_catalog.json) contains source paths, firmware defaults, airframe gains to extract, and explicitly supplied approximations. [Resolved records](../assets/airframes.json) contain all five profiles, geometry, mesh references, model source hashes and allocation metadata. Rust embeds these records for offline operation. See the [flight comparison](PX4_PARITY.md) for measured performance.

| Key | Startup | Rotors | Mass kg | Idle + span, limit rad/s | k | Motor trim | Thrust trim | Firmware initial hover |
|---|---|---:|---:|---|---:|---:|---:|---:|
| x500 | 4001_gz_x500 | 4 | 2.064308 | 150 + 850, 1000 | 0 | .728744 | .728744 | .60 |
| iris | 10015_gazebo-classic_iris | 4 | 1.550 | 100 + 1000, 1100 | 0 | .706659 | .706659 | .50 |
| px4vision | 4006_gz_px4vision | 4 | 1.520 | 150 + 950, 1000 | .3 | .537100 | .462513 | .30 |
| typhoon_h480 | 6011_gazebo-classic_typhoon_h480 | 6 | 2.680 | 100 + 1500, 1500 | 0 | .410548 | .410548 | .50 |
| qav250 | 4052_holybro_qav250 | 4 | .560 | 150 + 1850, 2000 | .3 | .372480 | .302358 | .25 |

### Sources and limitations

- [PX4 firmware](https://github.com/PX4/PX4-Autopilot/tree/ff5b9484369b714763db9638517c08df0c242237) at `ff5b9484369b714763db9638517c08df0c242237`. Append each startup filename above to `ROMFS/px4fmu_common/init.d-posix/airframes/`. QAV250 instead comes from `ROMFS/px4fmu_common/init.d/airframes/4052_holybro_qav250`. Defaults are a snapshot of the SITL build's `build/px4_sitl_default/parameters.xml` supplemented by explicit airframe assignments.
- [Gazebo models](https://github.com/PX4/PX4-gazebo-models/tree/bb0b9cf974acf4f1bcb5f5fcf80b88841562dea9) at `bb0b9cf974acf4f1bcb5f5fcf80b88841562dea9`. Under `Tools/simulation/gz/models/` use `x500/model.sdf` with `x500_base/model.sdf` and `px4vision/model.sdf`. The firmware allocation coordinates can differ from the actual rotor locations. The GZ ESC range can exceed motor saturation.
- [Classic simulator](https://github.com/PX4/PX4-SITL_gazebo-classic/tree/f835e077d06eaf09a57d5152fcfb85244b53b77a) at `f835e077d06eaf09a57d5152fcfb85244b53b77a`. Under `Tools/simulation/gazebo-classic/sitl_gazebo-classic/` use `src/gazebo_motor_model.cpp`, `models/iris/iris.sdf.jinja`, `models/typhoon_h480/typhoon_h480.sdf.jinja`, both with `models/gps/gps.sdf` and H480 with `models/sonar/model.sdf`. Classic channel offsets, scaling and axial thrust attenuation apply to those two profiles.
- QAV250 has firmware gains and mixer geometry. A matching upstream simulator plant is unavailable. Its physical parameters are estimates in the catalog. Battery, contact envelope and landing height are project inputs on all five models. Discharge is disabled for the benchmark.
- SDF link masses and rotated inertias are combined at the mass center by the parallel-axis theorem. The plant uses the full symmetric FRD tensor, with inertia_offdiag ordered [Ixy, Ixz, Iyz] in kg m^2. Iris and H480 have Ixz of 0.00002934 and 0.00169601 respectively. Legacy records default to zero cross terms and 40 Hz gyro cutoff. The five imported IMU_GYRO_CUTOFF values in table order are 40, 40, 100, 40 and 120 Hz. Fixed joints approximate articulated attachments. To preserve equal-thrust trim the horizontal mean rotor offset is removed (0.48 mm for Iris and 5.40 mm for H480). Metadata retains the shift and full tensor. Body drag beyond the supplied rotor drag defaults to zero on imported SDF models. The packaged MJCFs supply appearance and collision geometry. Mesh URIs are inventoried, with procedural visuals for new IDs. The renderer does not reproduce every upstream mesh, joint, sensor, contact or aerodynamic plugin.

### Import and persistence

Install matching `heavenjo` and `heavenjo_rs` wheels. The catalog works offline. The default writable directory is `~/.heavenjo/airframes`. Set `HEAVENJO_REGISTRY` to the same absolute path before launching Studio and Python to use another directory. Each new ID is an immutable directory with `profile.json` and `model.xml`. Choose a fresh lowercase ID for revisions. Both processes must see the same assets and registry. Restart a Python process to refresh its model list after external changes.

```python
from pathlib import Path
import heavenjo as hj

print(list(hj.catalog()["models"]))
base = hj.import_airframe("x500")
# Optional digest-checked reimport from the pinned checkout and submodules
fresh = hj.import_airframe("x500", upstream=Path("PX4-Autopilot"), save=False)
assert fresh == base

# Local models use explicit files, parent first. Substitute measured or
# independently chosen contact and battery parameters for your own airframe.
inputs = dict(sdf=["training/model.sdf", "training_base/model.sdf"],
              config="9999_gz_training",
              parameters=dict(collision_radius=.34, landing_gear_height=.08,
                              battery=base["spec"]["battery"]))
record = hj.import_airframe("training", **inputs, save=False)
print(record["metadata"])
hj.register(record)

# An independent custom derivative with procedural geometry
hj.create_airframe("cargo_hex", "typhoon_h480", mass=2.98,
                   inertia_diag=[.041, .043, .046], collision_radius=.41)
```

Run `python examples/import_multirotor.py` twice. The first invocation creates and flies the 2.98 kg survey hexacopter. The second reloads the same profile. Both use the existing binary. The script checks a ground start, 1.5 m hover and a 1 m north response using MuJoCo contacts. To enter parameters in Studio, select a template, open **New model**, edit the JSON in SI units and FRD coordinates, and use **Save and load**. Local SDF conversion is a Python operation. Studio reads the resulting profile.

Only flat SDF link models, explicit include dependencies, parallel vertical rotors, identical propulsion, contiguous 4/6/8 motor indices and numeric PX4 assignments are supported. Provide missing inputs reported by the importer. Rotor direction is +1 for CCW and -1 for CW. Use matching signed CA_KM and supply the allocation coordinates separately if required. Relative frames, mixed motors, tiltrotors, arbitrary shell or Jinja evaluation, mesh conversion and automatic generation of new PX4 firmware startups are unavailable. A local startup requires the corresponding script already installed in the SITL build. A custom derivative supports SoftPX4, MuJoCo and virtual MAVLink only.

Run `python scripts/compare_px4.py after --models cargo_hex` to record its response. Run `python scripts/compare_px4.py live --models training` only for an available matching startup. Keep `HEAVENJO_PX4_SOURCE` pointed at the pinned checkout for all five reimport tests. The checked-in test suite compares the catalog responses against both recorded firmware runs.

### Offboard demo

The demo cross-checks explicitly supplied normalized thrust with the model equilibrium before requesting arm. A different firmware hover estimate requires the corresponding startup ID. During rate control it monitors actual altitude and vertical velocity. On an excursion, when still armed in Offboard with fresh telemetry, the demo replaces the stale rates request, streams a fixed recovery position, checks stability and requests HOLD. A failed mission exits nonzero even after recovery. The 2.5 m demo limit is a detection threshold and cannot guarantee a physical ceiling.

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
