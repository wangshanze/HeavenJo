# SoftPX4 and PX4 SITL comparison

## What ran

Measured on Windows with WSL2, using the [pinned sources and profile mapping](AIRFRAMES_AND_SCENES.md). All five aircraft ran the official PX4 binary over the TCP HIL bridge. PX4 remained the fixed controller reference. Four have upstream simulator startup files. QAV250 uses the hardware script copied to a private SITL ROMFS and an estimated plant. **No native QAV250 simulator reference is available.** All comparisons use HeavenJo dynamics. These measurements cannot establish equivalence to a complete Gazebo world or an actual aircraft.

The bridge sets PX4_SIMULATOR=heavenjo and selects each startup by its filename suffix. GZ scripts need SIM_GZ_EN=0 and sequential PWM_MAIN_FUNC outputs for the bridge. The controller gains and thrust parameters come from the selected firmware startup. Each live comparison queried and checked 33 runtime values including SYS_AUTOSTART, rotor count, first allocation coordinates, final output function, type, thrust mapping, initial hover, spool and ramp times, minimum thrust representative gains, gyro cutoff, GPS delay, estimator noise and predictor timing. The [trace directory](px4-traces/) has each reply set as *_sitl0.json and *_sitl1.json. The launcher does not verify the user's local Git revision. Check it separately.

The reference and both SoftPX4 versions started level at NED origin on the same ground contact model, disarmed for 10 seconds. No added wind or battery discharge. The plant runs at 250 Hz with 50 Hz position commands. The live client streams the first target before arm to qualify for Offboard. Time zero is the arm command. PX4 receives the ground height offset in its local Z setpoint because the estimator zeros at rest. All recorded positions are unmodified plant coordinates. No shift to liftoff, fitted delay, rescaling, filtering or dynamic time warping.

| Seconds | Command |
|---|---|
| 0 to 8 | Ground takeoff to 1.5 m, last two seconds scored separately as the hover window |
| 8 to 12 | North 1 m, altitude 1.9 m, yaw 0.2 rad |
| 12 to 18 | One elliptical turn, 1 m north and 0.8 m east radii, vertical sinusoid of 0.25 m and yaw cosine of 0.2 rad |
| 18 to 24 | Return to the first target and settle |

Before uses the controller and controller-side presets from 8a01290 on the current plant. After uses the registered controller parameters. Each deterministic series ran twice with exact array equality checked. The two independent SITL launches for each model include scheduling and estimator variation. The separate demonstration traces follow the wall-clock mission and are excluded from synchronized error statistics.

## Error against the first firmware run

Each cell gives RMS / maximum. Position and velocity use the three-dimensional norm. Attitude uses the shortest relative rotation angle on SO(3). Links open plots with both controllers and SITL repeatability. [Full data](px4-traces/metrics.json) also contains per-phase errors, both firmware references, peak altitude and vertical speed.

| Model | Version | Position m | Velocity m/s | Attitude deg |
|---|---|---:|---:|---:|
| [X500](px4-traces/x500.png) | Before | 0.5204 / 1.3762 | 0.2623 / 1.1763 | 4.445 / 13.451 |
|  | After | 0.0191 / 0.0429 | 0.0172 / 0.0441 | 0.723 / 1.215 |
|  | SITL repeat | 0.0041 / 0.0071 | 0.0035 / 0.0227 | 0.042 / 0.086 |
| [Iris](px4-traces/iris.png) | Before | 0.5561 / 1.3550 | 0.2421 / 1.0480 | 2.834 / 9.246 |
|  | After | 0.0189 / 0.0402 | 0.0151 / 0.0377 | 0.697 / 1.051 |
|  | SITL repeat | 0.0042 / 0.0082 | 0.0024 / 0.0092 | 0.040 / 0.162 |
| [Vision](px4-traces/px4vision.png) | Before | 0.5604 / 1.4183 | 0.2773 / 1.4623 | 2.427 / 6.867 |
|  | After | 0.0404 / 0.0892 | 0.0275 / 0.0701 | 1.069 / 2.092 |
|  | SITL repeat | 0.0034 / 0.0108 | 0.0027 / 0.0144 | 0.042 / 0.086 |
| [H480](px4-traces/typhoon_h480.png) | Before | 0.4322 / 1.3463 | 0.2696 / 1.1935 | 2.398 / 9.662 |
|  | After | 0.0169 / 0.0359 | 0.0145 / 0.0473 | 0.819 / 1.549 |
|  | SITL repeat | 0.0040 / 0.0128 | 0.0048 / 0.0311 | 0.072 / 0.153 |
| [QAV250](px4-traces/qav250.png) | Before | 0.5248 / 1.4091 | 0.2516 / 1.1482 | 1.744 / 7.116 |
|  | After | 0.0195 / 0.0358 | 0.0163 / 0.0361 | 0.857 / 1.389 |
|  | SITL repeat | 0.0043 / 0.0080 | 0.0033 / 0.0091 | 0.045 / 0.181 |

Each triple below gives before / after / SITL 0. Latency measures 10 cm displacement along the commanded axis. Overshoot measures north displacement beyond 1 m. Settling requires 3D error at most 10 cm for at least the last 0.5 s of the phase, measured from phase onset. A dash means the criterion was missed.

| Model | Liftoff s | Step latency s | Step overshoot cm | Step settle s | Return settle s |
|---|---|---|---|---|---|
| X500 | 0.228 / 3.484 / 3.496 | 0.516 / 0.576 / 0.576 | 11.433 / 13.457 / 12.980 | 3.448 / 3.444 / 3.380 | 3.684 / 3.636 / 3.752 |
| Iris | 0.240 / 4.156 / 4.176 | 0.540 / 0.592 / 0.596 | 8.642 / 8.867 / 7.948 | 2.044 / 3.332 / 3.276 | 2.592 / 2.376 / 2.808 |
| Vision | 0.176 / 3.760 / 3.756 | 0.544 / 0.648 / 0.648 | 5.791 / 6.058 / 5.913 | 2.708 / 2.908 / 2.812 | 3.088 / 3.352 / 3.728 |
| H480 | 0.212 / 2.964 / 2.960 | 0.404 / 0.428 / 0.432 | 1.398 / 0.834 / 0.000 | 1.896 / 2.004 / 2.060 | 1.968 / 1.992 / 2.100 |
| QAV250 | 0.220 / 3.420 / 3.436 | 0.492 / 0.500 / 0.508 | 9.339 / 8.221 / 6.231 | 1.972 / 3.464 / 3.248 | 2.504 / 2.424 / 2.624 |

The largest baseline discrepancy was immediate takeoff. SoftPX4 now models 1 s spool and 3 s ramp, sets initial hover from firmware, transfers the velocity integral at the trim change, limits tilt slew, damps the attitude reference, compensates yaw weight, reduces rate windup and normalizes mixer tilt axes together. Relevant pinned PX4 files include:

- src/modules/mc_pos_control/MulticopterPositionControl.cpp and PositionControl/PositionControl.cpp
- src/modules/mc_att_control/AttitudeControl/AttitudeControl.cpp
- src/lib/rate_control/rate_control.cpp
- src/lib/control_allocation/control_allocation/ControlAllocationPseudoInverse.cpp
- src/lib/mixer_module/functions/FunctionMotors.hpp

### Settling diagnosis and limitations

At 6c86f12 X500, Iris and QAV250 stayed inside the 10 cm sphere for only 488, 472 and 452 ms before the next command. At 11.504 s the norms were 10.10, 10.17 and 10.24 cm. North overshoot combined with residual climb. The old descent clamp also truncated the initial upward speed ramp. The new bound order follows PX4 Takeoff/Takeoff.cpp and math::constrain. The scalar hover estimate follows src/modules/mc_hover_thrust_estimator with a 2 s validity hold, plant velocity differences and previous requested thrust. Airborne resets start at trim. Rate feedback uses the two-pole gyro filter from VehicleAngularVelocity.cpp before differentiation.

Hover and gyro changes alone gave 484, 512 and 448 ms. Including reduced horizontal prediction gave 576, 704 and 604 ms before the final ramp correction. The final windows are 560, 672 and 540 ms against 624, 728 and 756 ms in SITL 0. Both firmware runs and SoftPX4 pass the unchanged final 125 samples test for all five models. Vision and H480 achieved 1096 and 2000 ms in SoftPX4.

The separate *_local.csv.gz logs contain reception time and PX4 boot time. Around 10 s (9.9 to 10.1 s), reported north velocity exceeded truth at reception by 0.017, 0.018 and 0.021 m/s for those three aircraft. Packet timing contributes uncertainty. The observer approximates 10 Hz current HIL GPS tagged earlier by SENS_GPS0_DELAY plus half EKF2_PREDICT_US (15 ms), a two-fix fusion lag and 0.25 s output correction. See ROMFS/px4fmu_common/init.d-posix/px4-rc.mavlinksim, src/modules/sensors/vehicle_gps_position/VehicleGPSPosition.cpp and src/modules/ekf2/EKF/{estimator_interface.cpp,output_predictor/output_predictor.cpp}. The test recomputes reduced constant-acceleration error gains from firmware noise parameters. This affects feedback only. Full EKF2, scheduling, land detection and transport remain approximate. Vision return position RMS is 6.14 cm. Attitude error remains above repeatability and increased slightly on X500, Vision and QAV250 relative to 6c86f12.

The [separate 12 s waypoint](px4-traces/waypoint/) commands NED [2,-1,-2] m and 45 deg yaw from ground. The intermediate Vision result was 5.43 cm against 5 cm. A one-merge exception was authorized for Vision only and was unnecessary. QAV250 also initially missed at 5.15 cm. SoftPX4 now resets horizontal integration during contact or when acceleration demand plus estimated hover rotor drag exceeds the ramp tilt budget. This is a simulator approximation replacing the fixed 200 ms debounce. Final endpoint errors in cm (Soft / one SITL run) were X500 4.81 / 10.19, Iris 4.46 / 9.32, Vision 3.14 / 4.26, H480 0.76 / 1.12, QAV250 4.77 / 7.01. The 5 cm Rust criterion applies to SoftPX4. The reference can miss it on this distinct maneuver.

## H480 wrong thrust and recovery

The reported 1.5 m mission failure near 2.61 m followed by 7.45 m was reproduced approximately on the previous simulator. Sending .531068 gave an abort near 2.53 m and a true 7.350 m peak, 5.720 m/s upward, still 2.665 m after eight seconds. See [baseline](px4-traces/baseline_fault.csv.gz). HOLD alone arrested motion at the wrong height. An intermediate position-only handoff during .95 injection also left high rate-mode thrust active in SITL, reaching [10.984 m](px4-traces/failed_handoff.csv.gz). This failed development trace predates inclusion of GPS mass.

The final profile has trim .410548. Both backends rejected the old explicit thrust before arming. A separate process then corrupted outgoing rate commands after preflight. Recovery replaces the latched setpoint with zero rates and vertical braking, then streams position until distinct fresh updates confirm stability. The mission returns failure and requests HOLD. The harness continues collecting truth for three seconds after exit. No altitude clipping. With disarm, stale telemetry or a pilot mode change, recovery cannot be assumed.

| Backend | Injection | Whole flight peak m | Post-injection min/max vz m/s | Settle s | Final height m | Final vz m/s |
|---|---:|---:|---|---:|---:|---:|
| Virtual | 0.95 | 1.877 | -1.830 / 0.448 | 1.616 | 1.443 | -0.0074 |
| Virtual | 0.10 | 1.468 | -0.219 / 0.860 | 0.964 | 1.461 | -0.0012 |
| SITL | 0.95 | 1.802 | -0.472 / 0.240 | 0.716 | 1.754 | -0.0054 |
| SITL | 0.10 | 1.688 | -0.341 / 0.784 | 0.988 | 1.650 | -0.0063 |

Here vz is positive down. Start timing at the first armed mean motor command within .05 of injection in the last ten seconds before exit. Settling is the first instant from which absolute vz stays below .15 m/s and altitude stays within .10 m of target through capture end. The demo targets 1.5 m in the local frame. SITL zero is approximately .21 m above ground in H480 plant coordinates, hence the target of 1.71 m in its fault table. Virtual uses 1.50 m. Under nominal position, velocity, CTBR and HOLD commands all ten demonstrations confirmed HOLD. Whole-flight peak heights (Virtual / SITL, m) were X500 1.524 / 1.600, Iris 1.499 / 1.612, Vision 1.527 / 1.698, H480 1.504 / 1.754, QAV250 1.607 / 1.833.

## Reproduction

Use the project root, matching release wheels, Python 3.10, NumPy, SciPy, pymavlink, matplotlib, MuJoCo and pytest. Use a clean WSL2 checkout with submodules and a built px4_sitl_default at ~/PX4-Autopilot. Give the test exclusive use of UDP 14540 and TCP 4560. The before run needs the 8a01290 release extension built separately in another worktree with the same Python ABI. The environment variable names the DLL or extracted pyd. The pinned reimport tests expect a checkout visible to Python, including the submodule files listed in the catalog. The scripts overwrite the named measurements.

```powershell
$env:HEAVENJO_BASELINE_DLL = 'D:\baseline\target\release\heavenjo_rs.dll'
$env:HEAVENJO_PX4_SOURCE = 'D:\sources\PX4-Autopilot'
python scripts/compare_px4.py live --runs 2
python scripts/compare_px4.py before --runs 2
python scripts/compare_px4.py after --runs 2
python scripts/report_px4.py
python scripts/compare_px4.py live --waypoint --runs 1
python scripts/compare_px4.py after --waypoint --runs 2
python scripts/check_px4_demo.py
python scripts/check_px4_demo.py --sitl
python scripts/check_recovery.py
python scripts/check_recovery.py --sitl
python -m pytest tests -q
cargo test --release -p heavenjo-core -p heavenjo-sim -p heavenjo-studio
```

The compressed CSV headers identify units by field. Time is seconds, linear states are SI in NED, comparison Euler angles are degrees, and motor values are unitless. The plotted errors always use SITL 0 as reference. Offline tests also compare the new controller against SITL 1. The historical failure and intermediate traces are retained separately. No USB, hardware, or interactive Studio run was performed.

## Verification record

All 21 Rust tests passed. The Python suite passed 114 checks before WSL timed out reading a decoy PID file during startup. The lifecycle harness now signals readiness through its own pipe, scopes cleanup to a unique directory and child, and checks both are gone. Both lifecycle checks passed on rerun, covering 115 distinct passing Python tests across runs. No global WSL restart was used. The two earlier decoy paths were absent on inspection.

The Python tests cover all 20 airframe and scene combinations, five digest-checked reimports, a local SDF and startup pair, and a custom six-rotor derivative. Two fresh processes with locally installed wheels flew the same survey_hex to [1.999062, 0, -1.499428] m. Windows testing used the environment's zlib.dll. No standalone dependency closure or interactive Studio check was made in this pass.
