"""Reproduce matched-clock PX4/SoftPX4 comparisons. See docs/PX4_PARITY.md."""

import argparse
import gzip
import json
import os
from pathlib import Path
import time
import struct

import numpy as np
import heavenjo_rs as rs

os.environ["MAVLINK20"] = "1"
from pymavlink import mavutil

DT = 0.004
START = 2500
END = 6000
WAYPOINT = False
OUT = Path("docs/px4-traces")
FIELDS = "time,x,y,z,vx,vy,vz,roll,pitch,yaw,armed,crashed"


def command(k):
    if WAYPOINT:
        return [2.0, -1.0, -2.0, np.pi / 4]
    if k < 2000:
        return [0.0, 0.0, -1.5, 0.0]
    if k < 3000:
        return [1.0, 0.0, -1.9, 0.2]
    if k < 4500:
        a = (k - 3000) * DT * np.pi / 3
        return [np.cos(a), 0.8 * np.sin(a), -1.9 + 0.25 * np.sin(a), 0.2 * np.cos(a)]
    return [0.0, 0.0, -1.5, 0.0]


def write(key, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / (key + ".csv.gz")
    with gzip.open(path, "wt") as f:
        np.savetxt(f, rows, header=FIELDS, fmt="%.7f", delimiter=",")
    print(key, "peak", -min(r[3] for r in rows), "end", rows[-1], flush=True)


def sample(k, s):
    return [
        (k + 1) * DT,
        *s["pos_ned"],
        *s["vel_ned"],
        *np.degrees(s["euler_rpy"]),
        int(s["armed"]),
        int(s["crashed"]),
    ]


def live(air, run, root):
    key = f"{air}_sitl{run}"
    sim = rs.RustSitlSim(air, 4560, 0)
    link = mavutil.mavlink_connection("udpin:127.0.0.1:14540", source_system=245)
    spec = json.loads(rs.get_airframe_spec_json(air))
    wanted = [
        "SYS_AUTOSTART",
        "THR_MDL_FAC",
        "MPC_THR_HOVER",
        "CA_ROTOR_COUNT",
        "MC_ROLL_P",
        "MC_ROLLRATE_P",
        "MPC_XY_VEL_P_ACC",
        "MPC_Z_VEL_P_ACC",
        "COM_SPOOLUP_TIME",
        "MPC_TKO_RAMP_T",
        "CA_ROTOR0_PX",
        "CA_ROTOR0_PY",
        "MAV_TYPE",
        "MPC_THR_MIN",
        "MPC_ACC_DECOUPLE",
        "MPC_XY_VEL_I_ACC",
        "MPC_XY_VEL_D_ACC",
        "MPC_XY_P",
        "MPC_VELD_LP",
        "HTE_THR_RANGE",
        "HTE_HT_NOISE",
        "IMU_GYRO_CUTOFF",
        "SENS_GPS0_DELAY",
        "EKF2_PREDICT_US",
        "EKF2_TAU_POS",
        "EKF2_TAU_VEL",
        "EKF2_DELAY_MAX",
        "EKF2_GPS_P_NOISE",
        "EKF2_GPS_V_NOISE",
        "EKF2_ACC_NOISE",
        "EKF2_GYR_NOISE",
        "EKF2_ACC_B_NOISE",
        "PWM_MAIN_FUNC" + str(len(spec["rotors"])),
    ]
    params, logs, rows = {}, [], []
    estimates = []
    try:
        sim.start()
        sim.reset([0.0, 0.0, 0.0], False, False)
        print(sim.launch_wsl2_px4(root), flush=True)
        limit = time.monotonic() + 75
        k = -START
        while k < END:
            logs += sim.drain_px4_logs()
            if time.monotonic() > limit or (k == -START and time.monotonic() > limit - 62):
                raise TimeoutError((air, k, logs[-20:]))
            if not sim.accept_if_pending():
                time.sleep(0.005)
                continue
            while True:
                msg = link.recv_match(blocking=False)
                if msg is None:
                    break
                if (
                    msg.get_type() == "PARAM_VALUE"
                    and msg.get_srcSystem() == 1
                    and msg.get_srcComponent() == 1
                ):
                    val = msg.param_value
                    if msg.param_type == 6:
                        val = struct.unpack("<i", struct.pack("<f", val))[0]
                    params[msg.param_id] = val
                if msg.get_type() == "LOCAL_POSITION_NED" and msg.get_srcSystem() == 1:
                    estimates.append(
                        [k * DT, msg.time_boot_ms, msg.x, msg.y, msg.z, msg.vx, msg.vy, msg.vz]
                    )
                if msg.get_type() == "STATUSTEXT":
                    logs.append(msg.text)
            if k % 125 == 0:
                link.mav.heartbeat_send(6, 8, 0, 0, 4)
            if -1750 <= k < -100 and k % 15 == 0:
                missing = [p for p in wanted if p not in params]
                if missing:
                    link.mav.param_request_read_send(1, 1, missing[0].encode(), -1)
            if k >= -375 and k % 5 == 0:
                x, y, z, yaw = command(k)
                z += spec["landing_gear_height"]  # EKF local zero is the landed vehicle origin
                link.mav.set_position_target_local_ned_send(
                    (k + START) * 4, 1, 1, 1, 2552, x, y, z, 0, 0, 0, 0, 0, 0, yaw, 0
                )
                if k in (-125, -50):
                    link.mav.command_long_send(1, 1, 176, 0, 1, 6, 0, 0, 0, 0, 0)
                if k == 0:
                    print("runtime", params, flush=True)
                    link.mav.command_long_send(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)
            if sim.exchange_step(DT):
                if k >= 0:
                    s = sim.snapshot()
                    rows.append(sample(k, s))
                    if k == 500 and not s["armed"]:
                        raise RuntimeError(("arm failed", logs[-22:]))
                k += 1
        write(key, rows)
        # Diagnostic only. Never substitute estimated states for plant truth.
        with gzip.open(OUT / (key + "_local.csv.gz"), "wt") as f:
            np.savetxt(
                f, estimates, delimiter=",", fmt="%.7f", header="received_s,time_boot_ms,x,y,z,vx,vy,vz"
            )
        assert all(r[-2] and not r[-1] for r in rows[500:])
        assert not set(wanted) - params.keys(), set(wanted) - params.keys()
        assert params["SYS_AUTOSTART"] == int(spec["px4_airframe_id"].split("_")[0])
        assert params["CA_ROTOR_COUNT"] == len(spec["rotors"])
        for field, value in {
            "MC_ROLL_P": spec["gains"]["mc_roll_p"],
            "MC_ROLLRATE_P": spec["gains"]["mc_rollrate_p"],
            "MPC_XY_VEL_P_ACC": spec["gains"]["mpc_xy_vel_p_acc"],
            "MPC_Z_VEL_P_ACC": spec["gains"]["mpc_z_vel_p_acc"],
            "CA_ROTOR0_PX": spec["rotors"][0]["allocation"][0],
            "CA_ROTOR0_PY": spec["rotors"][0]["allocation"][1],
            "COM_SPOOLUP_TIME": 1.0,
            "MPC_TKO_RAMP_T": 3.0,
            "MAV_TYPE": 13 if len(spec["rotors"]) == 6 else 2,
            "MPC_ACC_DECOUPLE": 1,
            "MPC_XY_VEL_I_ACC": spec["gains"]["mpc_xy_vel_i_acc"],
            "MPC_XY_VEL_D_ACC": spec["gains"]["mpc_xy_vel_d_acc"],
            "MPC_XY_P": spec["gains"]["mpc_xy_p"],
            "MPC_VELD_LP": 5.,
            "HTE_THR_RANGE": .2,
            "HTE_HT_NOISE": .0036,
            "MPC_THR_MIN": spec["gains"]["mpc_thr_min"],
            "IMU_GYRO_CUTOFF": spec["gains"]["gyro_cutoff_hz"],
            "SENS_GPS0_DELAY": 10,
            "EKF2_PREDICT_US": 10000,
            "EKF2_TAU_POS": 0.25,
            "EKF2_TAU_VEL": 0.25,
            "EKF2_DELAY_MAX": 200,
            "EKF2_GPS_P_NOISE": 0.5,
            "EKF2_GPS_V_NOISE": 0.3,
            "EKF2_ACC_NOISE": 0.35,
            "EKF2_GYR_NOISE": 0.015,
            "EKF2_ACC_B_NOISE": 0.003,
            wanted[-1]: 100 + len(spec["rotors"]),
        }.items():
            assert np.isclose(params[field], value), (field, params[field], value)
        assert abs(params["THR_MDL_FAC"] - spec["thr_mdl_fac"]) < 1e-5
        assert abs(params["MPC_THR_HOVER"] - spec["firmware_hover"]) < 1e-5
        (OUT / (key + ".json")).write_text(json.dumps(params, indent=2) + "\n")
    finally:
        sim.stop()
        link.close()


def soft(air, before=False):
    raw = rs.get_airframe_spec_json(air)
    dyn = rs.RustQuadDynamics(raw)
    dyn.reset([0.0, 0.0, 0.0], hover_init=False, armed=False)
    for _ in range(START):
        dyn.step([0.0] * len(json.loads(raw)["rotors"]), DT)
    dyn.set_armed(True)
    rows = []
    if before:
        import importlib.util as util
        import importlib.machinery as machinery

        path = os.environ["HEAVENJO_BASELINE_DLL"]
        loader = machinery.ExtensionFileLoader("baseline.heavenjo_rs", path)
        old = util.module_from_spec(util.spec_from_file_location(loader.name, path, loader=loader))
        loader.exec_module(old)
        ctrl = old.RustSoftPX4Controller(old.get_airframe_spec_json(air))
    else:
        ctrl = rs.RustSoftPX4Controller(raw)
    for k in range(END):
        if k % 5 == 0:
            action = command(k)
        if before:
            s = dyn.state_dict()
            motors = ctrl.compute_motor_commands(
                s["pos_ned"],
                s["vel_ned"],
                s["quat_frd_to_ned"],
                s["omega_frd"],
                s["battery_voltage"],
                action,
                "position",
                DT,
            )
        else:
            motors = ctrl.compute_motor_commands_from_dynamics(dyn, action, "position", DT)
        dyn.step(motors, DT)
        s = dyn.state_dict()
        rows.append(sample(k, s))
    return np.array(rows)


if __name__ == "__main__":
    import traceback

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["live", "before", "after"])
    parser.add_argument(
        "--models", nargs="+", default=list(json.loads(Path("assets/airframes.json").read_text("utf8")))
    )
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--root", default="~/PX4-Autopilot")
    parser.add_argument(
        "--waypoint", action="store_true", help="Run the separate 12 s Rust takeoff waypoint"
    )
    args = parser.parse_args()
    if args.waypoint:
        WAYPOINT = True
        END = 3000
        OUT = OUT / "waypoint"
    if args.runs < 1:
        parser.error("runs must be positive")
    failures = []
    for air in args.models:
        try:
            if args.mode == "live":
                for i in range(args.runs):
                    live(air, i, args.root)
            else:
                rows = soft(air, args.mode == "before")
                for repeat in range(1, args.runs):
                    np.testing.assert_array_equal(rows, soft(air, args.mode == "before"))
                assert np.isfinite(rows).all() and rows[:, 10].all() and not rows[:, 11].any()
                write(air + "_" + args.mode, rows)
        except Exception:
            traceback.print_exc()
            failures.append(air)
    if failures:
        raise SystemExit(str(failures))
