# SoftPX4 and PX4 SITL comparison

## What ran

Measured on Windows with WSL2, using the [pinned sources and profile mapping](AIRFRAMES_AND_SCENES.md). All five aircraft ran the official PX4 binary over the TCP HIL bridge. PX4 remained the fixed controller reference. Four have upstream simulator startup files. QAV250 uses the hardware script copied to a private SITL ROMFS and an estimated plant. **No native QAV250 simulator reference is available.** All comparisons use HeavenJo dynamics. These measurements cannot establish equivalence to a complete Gazebo world or an actual aircraft.

The bridge sets PX4_SIMULATOR=heavenjo and selects each startup by its filename suffix. GZ scripts need SIM_GZ_EN=0 and sequential PWM_MAIN_FUNC outputs for the bridge. The controller gains and thrust parameters come from the selected firmware startup. Each live comparison queried and checked 15 runtime values including SYS_AUTOSTART, rotor count, first allocation coordinates, final output function, type, thrust mapping, initial hover, spool and ramp times, minimum thrust and representative gains. The [trace directory](px4-traces/) has each reply set as *_sitl0.json and *_sitl1.json. The launcher does not verify the user's local Git revision. Check it separately.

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
| [X500](px4-traces/x500.png) | Before | .5189 / 1.3759 | .2619 / 1.1763 | 4.441 / 13.456 |
| | After | .0267 / .0677 | .0204 / .0823 | .707 / 1.227 |
| | SITL repeat | .0038 / .0106 | .0034 / .0087 | .038 / .097 |
| [Iris](px4-traces/iris.png) | Before | .5561 / 1.3550 | .2421 / 1.0480 | 2.838 / 9.270 |
| | After | .0261 / .0694 | .0207 / .0929 | .709 / 1.072 |
| | SITL repeat | .0038 / .0062 | .0022 / .0089 | .034 / .078 |
| [Vision](px4-traces/px4vision.png) | Before | .5615 / 1.4184 | .2774 / 1.4623 | 2.408 / 6.930 |
| | After | .0419 / .0946 | .0292 / .0710 | 1.023 / 2.071 |
| | SITL repeat | .0040 / .0076 | .0029 / .0107 | .112 / .193 |
| [H480](px4-traces/typhoon_h480.png) | Before | .4335 / 1.3466 | .2697 / 1.1935 | 2.414 / 9.363 |
| | After | .0287 / .0757 | .0217 / .1257 | .839 / 1.310 |
| | SITL repeat | .0026 / .0053 | .0027 / .0146 | .072 / .403 |
| [QAV250 hardware profile](px4-traces/qav250.png) | Before | .5232 / 1.4087 | .2515 / 1.1482 | 1.726 / 7.193 |
| | After | .0273 / .0623 | .0181 / .0660 | .805 / 1.202 |
| | SITL repeat | .0035 / .0062 | .0029 / .0093 | .084 / .303 |

Each triple below gives before / after / SITL 0. Latency measures 10 cm displacement along the commanded axis. Overshoot measures north displacement beyond 1 m. Settling requires 3D error at most 10 cm for at least the last 0.5 s of the phase, measured from phase onset. A dash means the criterion was missed.

| Model | Liftoff s | Step latency s | Step overshoot cm | Step settle s | Return settle s |
|---|---|---|---|---|---|
| X500 | .228 / 3.400 / 3.476 | .516 / .580 / .572 | 11.4 / 14.7 / 12.7 | 3.448 / - / 3.360 | 3.684 / 3.792 / 3.708 |
| Iris | .240 / 3.984 / 4.172 | .540 / .596 / .596 | 8.6 / 9.9 / 8.3 | 2.044 / - / 3.344 | 2.592 / 2.444 / 2.760 |
| Vision | .176 / 3.720 / 3.772 | .544 / .652 / .652 | 5.8 / 6.6 / 5.8 | 2.708 / 2.884 / 2.812 | 3.088 / 3.356 / 3.732 |
| H480 | .212 / 2.908 / 2.976 | .404 / .428 / .432 | 1.4 / 1.5 / 0 | 1.896 / 1.960 / 2.036 | 1.968 / 2.012 / 2.108 |
| QAV250 | .220 / 3.364 / 3.416 | .492 / .500 / .504 | 9.3 / 9.3 / 6.2 | 1.972 / - / 3.232 | 2.504 / 2.496 / 2.692 |

The largest baseline discrepancy was immediate takeoff. SoftPX4 now models 1 s spool and 3 s ramp, sets initial hover from firmware, transfers the velocity integral at the trim change, limits tilt slew, damps the attitude reference, compensates yaw weight, reduces rate windup and normalizes mixer tilt axes together. Relevant pinned PX4 files include:

- src/modules/mc_pos_control/MulticopterPositionControl.cpp and PositionControl/PositionControl.cpp
- src/modules/mc_att_control/AttitudeControl/AttitudeControl.cpp
- src/lib/rate_control/rate_control.cpp
- src/lib/control_allocation/control_allocation/ControlAllocationPseudoInverse.cpp
- src/lib/mixer_module/functions/FunctionMotors.hpp

Remaining differences exceed run-to-run variation. SoftPX4 sees plant truth, uses analytical equilibrium after ramp and approximates ground detection with contact and 200 ms XY integral debounce. It does not reproduce EKF2, the adaptive hover estimator, every limiter, multirate scheduling or MAVLink delay. Iris lifts 188 ms early. Vision has the largest return RMS position error (6.53 cm). A roughly one-degree live yaw offset during departure contributes to attitude error. Three new step responses miss the settling criterion. Even the live X500 and Iris are still climbing in the nominal hover window. The reported improvements apply to this schedule.

## H480 wrong thrust and recovery

The reported 1.5 m mission failure near 2.61 m followed by 7.45 m was reproduced approximately on the previous simulator. Sending .531068 gave an abort near 2.53 m and a true 7.350 m peak, 5.720 m/s upward, still 2.665 m after eight seconds. See [baseline](px4-traces/baseline_fault.csv.gz). HOLD alone arrested motion at the wrong height. An intermediate position-only handoff during .95 injection also left high rate-mode thrust active in SITL, reaching [10.984 m](px4-traces/failed_handoff.csv.gz). This failed development trace predates inclusion of GPS mass.

The final profile has trim .410548. Both backends rejected the old explicit thrust before arming. A separate process then corrupted outgoing rate commands after preflight. Recovery replaces the latched setpoint with zero rates and vertical braking, then streams position until distinct fresh updates confirm stability. The mission returns failure and requests HOLD. The harness continues collecting truth for three seconds after exit. No altitude clipping. With disarm, stale telemetry or a pilot mode change, recovery cannot be assumed.

| Backend | Injection | Whole flight peak m | Post-injection min/max vz m/s | Settle s | Final height m | Final vz m/s |
|---|---:|---:|---|---:|---:|---:|
| Virtual | .95 | 1.898 | -1.825 / .473 | 1.620 | 1.448 | -.0068 |
| Virtual | .10 | 1.483 | -.157 / .725 | .748 | 1.458 | -.0010 |
| SITL | .95 | 1.799 | -.477 / .223 | .712 | 1.754 | -.0057 |
| SITL | .10 | 1.685 | -.351 / .769 | .972 | 1.646 | -.0054 |

Here vz is positive down. Start timing at the first armed mean motor command within .05 of injection in the last ten seconds before exit. Settling is the first instant from which absolute vz stays below .15 m/s and altitude stays within .10 m of target through capture end. The demo targets 1.5 m in the local frame. SITL zero is approximately .21 m above ground in H480 plant coordinates, hence the target of 1.71 m in its fault table. Virtual uses 1.50 m. Under nominal position, velocity, CTBR and HOLD commands all ten demonstrations confirmed HOLD. Whole-flight peak heights (Virtual / SITL, m) were X500 1.523 / 1.603, Iris 1.497 / 1.612, Vision 1.527 / 1.698, H480 1.520 / 1.743, QAV250 1.607 / 1.832.

## Reproduction

Use the project root, matching release wheels, Python 3.10, NumPy, SciPy, pymavlink, matplotlib, MuJoCo and pytest. Use a clean WSL2 checkout with submodules and a built px4_sitl_default at ~/PX4-Autopilot. Give the test exclusive use of UDP 14540 and TCP 4560. The before run needs the 8a01290 release extension built separately in another worktree with the same Python ABI. The environment variable names the DLL or extracted pyd. The pinned reimport tests expect a checkout visible to Python, including the submodule files listed in the catalog. The scripts overwrite the named measurements.

```powershell
$env:HEAVENJO_BASELINE_DLL = 'D:\baseline\target\release\heavenjo_rs.dll'
$env:HEAVENJO_PX4_SOURCE = 'D:\sources\PX4-Autopilot'
python scripts/compare_px4.py live --runs 2
python scripts/compare_px4.py before --runs 2
python scripts/compare_px4.py after --runs 2
python scripts/report_px4.py
python scripts/check_px4_demo.py
python scripts/check_px4_demo.py --sitl
python scripts/check_recovery.py
python scripts/check_recovery.py --sitl
python -m pytest tests -q
cargo test --release -p heavenjo-core -p heavenjo-sim -p heavenjo-studio
```

The compressed CSV headers identify units by field. Time is seconds, linear states are SI in NED, comparison Euler angles are degrees, and motor values are unitless. The plotted errors always use SITL 0 as reference. Offline tests also compare the new controller against SITL 1. The historical failure and intermediate traces are retained separately. No USB, hardware, or interactive Studio run was performed.

## Verification record

Seventeen Rust tests passed across core, sim and Studio. The final Python run passed 112 tests including all five digest-checked reimports and both recorded firmware comparisons. The lifecycle check passed separately before the last run. The last run timed out reading /tmp/heavenjo_decoy_px4_25456.pid and a later retry skipped because WSL returned Wsl/Service/E_UNEXPECTED even for /bin/true. Cleanup of that test decoy remains unconfirmed. No global WSL restart was attempted.

Twenty scene routes reached their goals. The Python backend has a regression for deep cylinder overlap at the industrial silo axis. The native Studio collision shim still uses the underlying MuJoCo query directly. Wheel installation from a local directory without a package index succeeded. Two fresh Python processes flew the same persistent survey_hex derivative with no rebuild, ending at NED [1.998988, 0, -1.499472] m. This is a custom sixth model with generated visuals and no native firmware profile. The Windows portable ZIP was assembled in a separate output directory and the two catalog files and demo script were hash checked. Interactive controls remain unverified.
