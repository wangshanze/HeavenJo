"""Build standalone Windows `HeavenJo.exe` bundle using PyInstaller.

Usage:
    pip install pyinstaller
    python scripts/build_exe.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    entry = ROOT / "heavenjo" / "app" / "entry.py"
    assets = ROOT / "assets"
    sep = ";" if sys.platform.startswith("win") else ":"
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--windowed",
        "--name",
        "HeavenJo",
        "--add-data",
        f"{assets}{sep}assets",
        "--collect-all",
        "mujoco",
        "--collect-all",
        "pymavlink",
        "--collect-all",
        "pyqtgraph",
        str(entry),
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=str(ROOT))
    print(f"\nBuild complete! Executable located at: {ROOT / 'dist' / 'HeavenJo' / 'HeavenJo.exe'}")


if __name__ == "__main__":
    main()
