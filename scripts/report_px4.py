"""Summarize unshifted plant truth. Does not launch a vehicle or require WSL."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
from scipy.spatial.transform import Rotation

OUT = Path(__file__).resolve().parents[1] / "docs/px4-traces"
PHASES = dict(
    full=(0, 24), departure=(0, 6), hover=(6, 8), step=(8, 12), trajectory=(12, 18), recovery=(18, 24)
)


def compare(a, b):
    np.testing.assert_array_equal(a[:, 0], b[:, 0])
    angles = [Rotation.from_euler("xyz", r[:, 7:10], degrees=True) for r in (a, b)]
    errors = np.array(
        [
            np.linalg.norm(a[:, 1:4] - b[:, 1:4], axis=1),
            np.linalg.norm(a[:, 4:7] - b[:, 4:7], axis=1),
            np.degrees((angles[0].inv() * angles[1]).magnitude()),
        ]
    )
    values = {}
    for phase, (lo, hi) in PHASES.items():
        e = errors[:, lo * 250 : hi * 250]
        values[phase] = dict(rms=np.sqrt((e**2).mean(axis=1)).tolist(), peak=e.max(axis=1).tolist())
    return values, errors


def dynamics(a):
    def crossing(mask):
        return (np.nonzero(mask)[0][0] + 1) * 0.004 if mask.any() else None

    step = a[2000:3000]

    def settling(b, target):
        inside = np.linalg.norm(b[:, 1:4] - target, axis=1) <= 0.10
        mask = np.logical_and.accumulate(inside[::-1])[::-1]
        mask[-124:] = False
        return crossing(mask)

    return dict(
        takeoff_10cm_s=crossing(a[:2000, 3] < a[0, 3] - 0.1),
        step_10cm_s=crossing(step[:, 1] - a[1999, 1] >= 0.10),
        step_overshoot_m=max(0.0, float(step[:, 1].max() - 1)),
        step_settle_s=settling(step, [1.0, 0.0, -1.9]),
        recovery_settle_s=settling(a[4500:], [0.0, 0.0, -1.5]),
        peak_alt_m=-a[:, 3].min(),
        peak_vz_mps=abs(a[:, 6]).max(),
    )


def report(name):
    runs = {
        key: np.loadtxt(OUT / f"{name}_{key}.csv.gz", delimiter=",")
        for key in ("before", "after", "sitl0", "sitl1")
    }
    ref = runs["sitl0"]
    result = {"response": {k: dynamics(a) for k, a in runs.items()}}
    f, axes = plt.subplots(4, 1, figsize=(10, 7.3), sharex=True, layout="constrained")
    t = ref[:, 0]
    for key, color in zip(
        ["before", "after", "sitl1", "sitl0"], ["#be521f", "#006994", "#819678", "#1e293b"]
    ):
        a = runs[key]
        axes[0].plot(t, -a[:, 3], color=color, label=key, lw=1.4, ls="--" if key == "sitl0" else "-")
        if key == "sitl0":
            continue
        result[key], errors = compare(a, ref)
        if key != "sitl1":
            result[key + "_vs_sitl1"] = compare(a, runs["sitl1"])[0]
        for ax, series in zip(axes[1:], errors):
            ax.plot(t, series, color=color, lw=1.2)
    for ax, label in zip(
        axes, ["Altitude (m)", "Position error (m)", "Velocity error (m/s)", "Attitude error (deg)"]
    ):
        ax.grid(alpha=0.17)
        ax.set_ylabel(label)
        ax.set_xlim(0, 24)
        ax.set_ylim(bottom=0)
        for x in [6, 8, 12, 18]:
            ax.axvline(x, color="#64748b", alpha=0.5, lw=0.8)
    axes[0].legend(ncol=4, loc="lower right")
    axes[-1].set_xlabel("Seconds from arm command")
    axes[-1].set_xticks(range(0, 25, 2))
    f.suptitle(name + "    /    Takeoff, hover, step, trajectory and return    /    reference SITL 0")
    f.savefig(OUT / f"{name}.png", dpi=150)
    plt.close(f)
    return result


if __name__ == "__main__":
    names = json.loads((OUT.parents[1] / "assets/airframes.json").read_text("utf8"))
    results = {name: report(name) for name in names}
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    for name, record in results.items():
        for key in ("before", "after", "sitl1"):
            m = record[key]["full"]
            print(name, key, np.round(m["rms"] + m["peak"], 4))
        print(record["response"])
