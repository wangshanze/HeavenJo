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

import base64
import os
import queue
import threading
import uuid
from contextlib import contextmanager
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
    r.check_returncode()
    assert r.stdout.strip() in ("ALIVE", "DEAD"), r.stdout
    return r.stdout.strip() == "ALIVE"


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


@contextmanager
def _independent_px4():
    # Keep a single WSL client for launch, lifetime and cleanup. Starting a
    # second client to poll a pidfile during cold boot could deadlock WSL.
    # The wrapper owns an unreaped child and its unique temporary directory.
    # Closing the Windows pipe also triggers cleanup on early test failures.
    workdir = f"/tmp/heavenjo_decoy_px4_{os.getpid()}_{uuid.uuid4().hex}"
    script = r"""
set -eu
root="$HOME/PX4-Autopilot/build/px4_sitl_default"
dir=WORKDIR
mkdir "$dir"
cleanup() {
    if [[ -n ${child:-} ]]; then
        if [[ -r /proc/$child/cmdline ]] && grep -Fqx "$dir" < <(tr '\0' '\n' < /proc/$child/cmdline); then
            kill -TERM "$child" 2>/dev/null || true
            for i in {1..20}; do
                kill -0 "$child" 2>/dev/null || break
                sleep .05
            done
            if [[ -r /proc/$child/cmdline ]] && grep -Fqx "$dir" < <(tr '\0' '\n' < /proc/$child/cmdline); then
                kill -KILL "$child" 2>/dev/null || true
            fi
        fi
        wait "$child" || true
    fi
    tail -10 "$dir/console.txt" >&2
    rm -rf -- "$dir"
}
trap cleanup EXIT
export PX4_SIM_MODEL=none_iris PX4_SIM_HOSTNAME=127.0.0.1
setsid "$root/bin/px4" -d "$root/etc" -s etc/init.d-posix/rcS -i 5 -w "$dir" \
    </dev/null >"$dir/console.txt" 2>&1 &
child=$!
echo "$child"
read -r _ || true
""".replace("WORKDIR", workdir)
    b64 = base64.b64encode(script.encode()).decode("ascii")
    proc = subprocess.Popen(
        ["wsl.exe", "--exec", "bash", "-lc", f"bash <(echo {b64} | base64 -d)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    pid = None
    try:
        ready = queue.Queue()
        threading.Thread(target=lambda: ready.put(proc.stdout.readline()), daemon=True).start()
        line = ready.get(timeout=30).strip()
        assert line.isdigit(), f"Failed to launch decoy in {workdir}: {line!r}"
        pid = int(line)
        assert _wsl_is_pid_alive(pid), "Independent decoy PX4 exited prematurely"
        yield pid
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=5)
            pytest.fail(f"WSL did not confirm cleanup of {workdir}")
        assert proc.returncode == 0, proc.stderr.read()
        if pid is not None:
            assert not _wsl_is_pid_alive(pid), f"Decoy process {pid} leaked"
        subprocess.run(
            ["wsl.exe", "--exec", "test", "!", "-e", workdir],
            check=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


@pytest.mark.skipif(not _wsl_has_px4_binary(), reason="Requires Windows + WSL2 compiled PX4 binary")
def test_owned_px4_lifecycle_preserves_independent_px4_instance() -> None:
    import heavenjo_rs

    with _independent_px4() as decoy_pid:
        _exercise_owned_sim(heavenjo_rs, decoy_pid)


def _exercise_owned_sim(heavenjo_rs, decoy_pid):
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
