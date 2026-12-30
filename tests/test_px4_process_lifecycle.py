"""Verify PID/PGID-owned WSL2 PX4 process management NEVER kills unrelated PX4 instances.

Tests:
  1. Static audit: zero `pkill` calls remain in production Rust/Python codebase.
  2. Live WSL2 isolation test (Windows + WSL2):
     - Spawn an independent decoy process in WSL2 (real PX4 SITL instance -i 5 on port 4565).
     - Start, reset, restart, and stop HeavenJo's owned `RustSitlSim` on instance 0 (port 4560).
     - Assert HeavenJo's owned PX4 PID is cleanly terminated AND the independent decoy PX4 PID
       remains alive and untouched throughout the entire lifecycle!
"""

from __future__ import annotations

import os
import re
import subprocess
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_zero_pkill_in_production_codebase() -> None:
    roots = [
        REPO_ROOT / "crates",
        REPO_ROOT / "heavenjo",
        REPO_ROOT / "examples",
    ]
    hits = []
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix not in (".rs", ".py"):
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(txt.splitlines(), 1):
                # Allow comments explaining we do NOT use pkill; forbid executable pkill strings
                stripped = line.strip()
                if stripped.startswith("//") or stripped.startswith("#"):
                    continue
                if re.search(r"\bpkill\b", line):
                    hits.append(f"{p.relative_to(REPO_ROOT)}:{lineno}: {stripped}")
    assert not hits, "Found forbidden global `pkill` in production code:\n" + "\n".join(hits)


def _wsl_is_pid_alive(pid: int) -> bool:
    r = subprocess.run(
        ["wsl.exe", "--exec", "bash", "-lc", f"kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD"],
        capture_output=True,
        text=True,
        timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return "ALIVE" in (r.stdout or "")


def _wsl_has_px4_binary() -> bool:
    if os.name != "nt":
        return False
    try:
        r = subprocess.run(
            ["wsl.exe", "--exec", "bash", "-lc", "test -x ~/PX4-Autopilot/build/px4_sitl_default/bin/px4 && echo YES"],
            capture_output=True,
            text=True,
            timeout=10,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return "YES" in (r.stdout or "")
    except Exception:
        return False


@pytest.mark.skipif(not _wsl_has_px4_binary(), reason="Requires Windows + WSL2 compiled PX4 binary")
def test_owned_px4_lifecycle_preserves_independent_px4_instance() -> None:
    import base64
    import heavenjo_rs

    # 1. Spawn an independent decoy PX4 SITL instance (-i 5, TCP :4565, isolated workdir) via its own Popen
    decoy_workdir = f"/tmp/heavenjo_decoy_px4_{os.getpid()}"
    decoy_pidfile = f"/tmp/heavenjo_decoy_px4_{os.getpid()}.pid"
    decoy_script = (
        f"PX4_ROOT=$(cd ~/PX4-Autopilot && pwd)\n"
        f"mkdir -p \"{decoy_workdir}\"\n"
        f"export PX4_ROOT PX4_SIM_MODEL=none_iris PX4_SIM_HOSTNAME=127.0.0.1\n"
        f"export DECOY_PIDFILE=\"{decoy_pidfile}\" DECOY_WORKDIR=\"{decoy_workdir}\"\n"
        "exec setsid bash -c 'echo $$ > \"$DECOY_PIDFILE\"; "
        "exec \"$PX4_ROOT/build/px4_sitl_default/bin/px4\" -d \"$PX4_ROOT/build/px4_sitl_default/etc\" "
        "-s etc/init.d-posix/rcS -i 5 -w \"$DECOY_WORKDIR\"'\n"
    )
    b64 = base64.b64encode(decoy_script.encode("utf-8")).decode("ascii")
    decoy_proc = subprocess.Popen(
        ["wsl.exe", "--exec", "bash", "-lc", f"echo {b64} | base64 -d | bash"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    decoy_pid = None
    for _ in range(40):
        r = subprocess.run(
            ["wsl.exe", "--exec", "bash", "-lc", f"cat {decoy_pidfile} 2>/dev/null || true"],
            capture_output=True,
            text=True,
            timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        s = (r.stdout or "").strip()
        if s.isdigit():
            decoy_pid = int(s)
            break
        time.sleep(0.1)

    if decoy_pid is None:
        decoy_proc.terminate()
        out = decoy_proc.stdout.read() if decoy_proc.stdout else ""
        pytest.fail(f"Failed to launch independent decoy PX4. Output:\n{out}")
    assert _wsl_is_pid_alive(decoy_pid), "Independent decoy PX4 exited prematurely"

    sim = None
    owned_pid_1 = None
    owned_pid_2 = None
    try:
        # 2. Launch HeavenJo owned SITL instance 0 (port 4560)
        sim = heavenjo_rs.RustSitlSim("x500", 4560, 0)
        sim.start()
        sim.launch_wsl2_px4("~/PX4-Autopilot")

        for _ in range(50):
            owned_pid_1 = sim.wsl_pid()
            if owned_pid_1 is not None:
                break
            time.sleep(0.1)
        assert owned_pid_1 is not None, "Owned PX4 PID was not captured"
        assert owned_pid_1 != decoy_pid
        assert _wsl_is_pid_alive(owned_pid_1)
        assert _wsl_is_pid_alive(decoy_pid), "Launching owned PX4 killed independent decoy PX4!"

        # 3. Restart owned PX4 (simulating GUI Reset + Relaunch) -> owned_pid_1 dies, decoy_pid survives!
        sim.launch_wsl2_px4("~/PX4-Autopilot")
        for _ in range(50):
            owned_pid_2 = sim.wsl_pid()
            if owned_pid_2 is not None and owned_pid_2 != owned_pid_1:
                break
            time.sleep(0.1)
        assert owned_pid_2 is not None and owned_pid_2 != owned_pid_1
        assert not _wsl_is_pid_alive(owned_pid_1), "Previous owned PX4 PID leaked after restart!"
        assert _wsl_is_pid_alive(owned_pid_2)
        assert _wsl_is_pid_alive(decoy_pid), "Restarting owned PX4 killed independent decoy PX4!"

        # 4. Stop owned PX4 -> owned_pid_2 dies, decoy_pid STILL survives!
        sim.stop()
        time.sleep(0.3)
        assert not _wsl_is_pid_alive(owned_pid_2), "Owned PX4 PID still alive after stop()!"
        assert _wsl_is_pid_alive(decoy_pid), "Stopping owned PX4 killed independent decoy PX4!"
    finally:
        if sim is not None:
            sim.stop()
        # Clean up ONLY our own decoy PID
        if decoy_pid is not None:
            subprocess.run(
                [
                    "wsl.exe",
                    "--exec",
                    "bash",
                    "-lc",
                    f"kill -TERM -- -{decoy_pid} 2>/dev/null || kill -TERM {decoy_pid} 2>/dev/null || true; "
                    f"sleep 0.2; kill -KILL -- -{decoy_pid} 2>/dev/null || kill -KILL {decoy_pid} 2>/dev/null || true; "
                    f"rm -rf {decoy_workdir} {decoy_pidfile}",
                ],
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        try:
            decoy_proc.terminate()
            decoy_proc.wait(timeout=2.0)
        except Exception:
            pass
