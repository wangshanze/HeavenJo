"""Run the normal position, velocity, rate and HOLD mission on all registered catalog models."""

import argparse
import gzip
from pathlib import Path
import json
import numpy as np
import heavenjo_rs as rs
from check_recovery import DEMO

import subprocess as sp
import socket
import time
import sys


def getport():
    with socket.socket(type=socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def fly(air, sitl=False):
    port = 14540 if sitl else getport()
    sim = rs.RustSitlSim(air, 4560, 0) if sitl else rs.RustSoftPx4MavSim(air, port, getport())
    proc = None
    try:
        sim.start()
        sim.reset([1.0, 0.0, 0.0], False, False)
        if sitl:
            print(sim.launch_wsl2_px4("~/PX4-Autopilot"), flush=True)
        t0 = target = time.monotonic()
        track = []
        ended = None
        logs = []
        s = sim.snapshot()
        while time.monotonic() - t0 < 42:
            if sitl:
                if not sim.snapshot()["connected"]:
                    sim.accept_if_pending()
                if not sim.snapshot()["connected"]:
                    if time.monotonic() - t0 > 9:
                        break
                    time.sleep(0.01)
                    continue
                sim.exchange_step(0.004)
                logs += sim.drain_px4_logs()
            else:
                sim.tick(0.004)
            s = sim.snapshot()
            if proc is None and s["sim_time"] >= (7.0 if sitl else 0.25):
                proc = sp.Popen(
                    [
                        sys.executable,
                        "-B",
                        "-u",
                        str(DEMO),
                        "--url",
                        f"udpin:127.0.0.1:{port}",
                        "--airframe",
                        air,
                        "--target-system",
                        "1",
                    ],
                    stdout=sp.PIPE,
                    stderr=sp.STDOUT,
                    text=True,
                )
            if proc is not None:
                track.append(
                    [
                        s["sim_time"],
                        *s["pos_ned"],
                        *s["vel_ned"],
                        *np.degrees(s["euler_rpy"]),
                        s["armed"],
                        s["crashed"],
                        *s["motor_cmd"],
                    ]
                )
                if proc.poll() is not None:
                    if ended is None:
                        ended = time.monotonic()
                    if time.monotonic() - ended >= 1:
                        break
            target = max(time.monotonic() - 0.032, target + 0.004)
            while time.monotonic() < target:
                pass
        if track:
            key = f"{air}_normal_{'sitl' if sitl else 'virtual'}"
            with gzip.open("docs/px4-traces/" + key + ".csv.gz", "wt") as f:
                np.savetxt(
                    f,
                    track,
                    delimiter=",",
                    fmt="%.7f",
                    header="time,x,y,z,vx,vy,vz,roll,pitch,yaw,armed,crashed,"
                    + ",".join("m" + str(i) for i in range(len(track[0]) - 12)),
                )
        if proc:
            if proc.poll() is None:
                proc.terminate()
            log = proc.communicate(timeout=3)[0]
            print(
                "DEMO",
                air,
                sitl,
                "rc",
                proc.returncode,
                (
                    log
                    if proc.returncode
                    else [k for k in log.splitlines() if "Calibrated" in k or "Confirmed" in k]
                ),
            )
        if track:
            a = np.array(track)
            b = a[a[:, 3] < -1.25]
            print(
                "max alt",
                round(-a[:, 3].min(), 3),
                "max vz",
                round(np.abs(a[:, 6]).max(), 3),
                "max bank",
                round(np.abs(a[:, 7:9]).max(), 3),
                "end",
                a[-1, 1:4].round(3),
                "crash",
                a[:, 11].max(),
                "cmd_min",
                b[:, 12:].min(axis=0).round(4) if len(b) else [],
                "range",
                np.ptp(b[:, 12:], axis=0).round(4) if len(b) else [],
                flush=True,
            )
        if not proc or proc.returncode:
            raise RuntimeError((air, logs[-6:]))
        assert "Confirmed HOLD" in log and not a[:, 11].any() and a[-1, 10]
        assert np.isfinite(a).all() and -a[:, 3].min() < 2.5
    finally:
        if proc and proc.poll() is None:
            proc.terminate()
            proc.wait()
        sim.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sitl", action="store_true")
    parser.add_argument(
        "--models", nargs="+", default=list(json.loads(Path("assets/airframes.json").read_text("utf8")))
    )
    args = parser.parse_args()
    Path("docs/px4-traces").mkdir(parents=True, exist_ok=True)
    for air in args.models:
        fly(air, args.sitl)
