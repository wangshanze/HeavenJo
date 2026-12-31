"""Simulation only. Corrupt outgoing rate setpoints inside a disposable demo process."""

import argparse
import gzip
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import heavenjo_rs as rs

DEMO = Path(__file__).resolve().parents[1] / "examples/02_mavlink_offboard_demo.py"
INJECT = """
import runpy,sys
value=float(sys.argv.pop(1))
sys.argv.pop(0)
demo=runpy.run_path(sys.argv[0])
fn=demo['main']
orig=demo['send_ctbr']
def inject(conn,t0,thrust,*rest):
    orig(conn,t0,value,*rest)
fn.__globals__['send_ctbr']=inject
fn()
"""


def port():
    with socket.socket(type=socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check(value, *, sitl=False, prearm=False, demo=DEMO, out=None):
    air = "typhoon_h480"
    udp = 14540 if sitl else port()
    sim = rs.RustSitlSim(air, 4560, 0) if sitl else rs.RustSoftPx4MavSim(air, udp, port())
    proc = None
    rows = []
    try:
        sim.start()
        sim.reset([1.0, 0.0, 0.0], False, False)
        if sitl:
            sim.launch_wsl2_px4("~/PX4-Autopilot")
        end = None
        start = target = time.monotonic()
        while time.monotonic() - start < 50:
            if sitl:
                if not sim.accept_if_pending():
                    time.sleep(0.01)
                    continue
                if not sim.exchange_step(0.004):
                    continue
            else:
                sim.tick(0.004)
            s = sim.snapshot()
            t = s["sim_time"]
            if proc is None and t >= (8.0 if sitl else 0.25):
                args = [sys.executable, "-B", "-u"]
                if not prearm:
                    args += ["-c", INJECT, str(value)]
                args += [
                    str(demo),
                    "--url",
                    f"udpin:127.0.0.1:{udp}",
                    "--airframe",
                    air,
                    "--target-system",
                    "1",
                ]
                if prearm:
                    args += ["--hover-thrust", str(value)]
                proc = subprocess.Popen(
                    args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                )
            rows.append([t, *s["pos_ned"], *s["vel_ned"], s["armed"], s["crashed"], *s["motor_cmd"]])
            if proc is not None and proc.poll() is not None:
                if end is None:
                    end = t
                if t - end >= (1.0 if prearm else 3.0):
                    break
            target = max(time.monotonic() - 0.02, target + 0.004)
            while time.monotonic() < target:
                pass
        assert end is not None, "demo timeout"
        log = proc.communicate(timeout=3)[0]
        a = np.array(rows)
        if out:
            with gzip.open(
                Path(out) / f"fault_{'sitl' if sitl else 'virtual'}_{value}.csv.gz", "wt"
            ) as f:
                np.savetxt(
                    f,
                    a,
                    delimiter=",",
                    fmt="%.7f",
                    header="t,x,y,z,vx,vy,vz,armed,crash,m1,m2,m3,m4,m5,m6",
                )
        print(
            log,
            "peak m",
            -a[:, 3].min(),
            "vz min/max",
            a[:, 6].min(),
            a[:, 6].max(),
            "exit",
            end,
            "end altitude/vz",
            -a[-1, 3],
            a[-1, 6],
            flush=True,
        )
        assert np.isfinite(a).all() and t - end >= (1.0 if prearm else 3.0)
        assert proc.returncode != 0 and "Confirmed HOLD" not in log
        if prearm:
            assert not a[:, 7].any() and "before arming" in log
        else:
            active = a[(a[:, 0] > end - 10) & (a[:, 7] == 1)]
            assert np.any(abs(active[:, 9:].mean(axis=1) - value) < 0.05), "Fault not applied"
            assert "Recovery stabilized" in log and not a[:, 8].any()
            assert a[-1, 7] and np.max(np.abs(a[-250:, 6])) < 0.15
            assert np.max(np.abs(a[-250:, 3] + 1.5)) < 0.35 and -a[:, 3].min() < 2.5
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait()
        sim.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sitl", action="store_true")
    args = parser.parse_args()
    Path("docs/px4-traces").mkdir(parents=True, exist_ok=True)
    check(0.531068, prearm=True, sitl=args.sitl)
    for value in [0.95, 0.1]:
        check(value, sitl=args.sitl, out="docs/px4-traces")
