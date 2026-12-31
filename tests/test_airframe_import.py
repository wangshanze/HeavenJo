"""No network, device or external PX4 process required."""

import json
import os
from pathlib import Path
import runpy

import numpy as np
import pytest

import heavenjo as hj
from heavenjo.registry import validate

ROOT = Path(__file__).resolve().parents[1]
MODELS = tuple(hj.catalog()["models"])


@pytest.mark.parametrize("name", MODELS)
def test_catalog_and_response(name):
    record = hj.import_airframe(name)
    spec = hj.get_airframe_spec(name)
    validate(record["spec"])
    for field, value in record["metadata"].items():
        if field in ("inertia_frd", "rotor_origin_shift_frd", "com_flu"):
            np.testing.assert_allclose(spec.provenance[field], value, atol=1e-14)
        else:
            assert spec.provenance[field] == value
    assert set(spec.provenance["sources"]) == set(spec.provenance["paths"])
    assert (ROOT / "assets" / record["visual"]).is_file()
    reference = json.loads(spec.to_rust_json())
    for key, value in record["spec"].items():
        if key == "rotors":
            for a, b in zip(value, reference[key]):
                np.testing.assert_allclose(a["pos_frd"], b["pos_frd"])
                assert a["spin_dir"] == b["spin_dir"]
        elif isinstance(value, (list, float)):
            np.testing.assert_allclose(value, reference[key])
        else:
            assert reference[key] == value
    harness = runpy.run_path(str(ROOT / "scripts/compare_px4.py"))
    actual = harness["soft"](name)
    trace = ROOT / "docs/px4-traces"
    np.testing.assert_allclose(
        actual, np.loadtxt(trace / f"{name}_after.csv.gz", delimiter=","), atol=2e-6
    )
    for run in range(2):
        live = np.loadtxt(trace / f"{name}_sitl{run}.csv.gz", delimiter=",")
        before = np.loadtxt(trace / f"{name}_before.csv.gz", delimiter=",")
        np.testing.assert_allclose(actual[:, 0], live[:, 0])
        for j, limit in [(1, 0.06), (4, 0.05), (7, 1.5)]:

            def rms(a):
                return np.mean(np.sum((a[:, j : j + 3] - live[:, j : j + 3]) ** 2, axis=1)) ** 0.5

            assert rms(actual) < min(limit, rms(before))


@pytest.mark.parametrize("name", MODELS)
def test_pinned_reimport(name):
    source = os.environ.get("HEAVENJO_PX4_SOURCE")
    if not source:
        pytest.skip("Set HEAVENJO_PX4_SOURCE to the pinned source checkout")
    record = hj.import_airframe(name, upstream=source, save=False)
    assert record == hj.import_airframe(name)


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HEAVENJO_REGISTRY", str(tmp_path))
    saved = [(table, table.copy()) for table in (hj.BUILTIN_AIRFRAMES, hj.BUILTIN_DRONE_XMLS)]
    yield tmp_path
    for table, contents in saved:
        table.clear()
        table.update(contents)


def test_create_persist_fly(registry):
    demo = runpy.run_path(str(ROOT / "examples/import_multirotor.py"))
    demo["fly"]()
    path = registry / "survey_hex"
    assert (path / "model.xml").is_file()
    raw = json.loads((path / "profile.json").read_text())
    assert raw["provenance"]["template"] == "typhoon_h480"
    assert raw["px4_airframe_id"] == "custom"
    assert "survey_hex" in hj.rust_core.list_builtin_airframes()
    with pytest.raises(ValueError):
        hj.create_airframe("survey_hex", "iris")
    assert hj.get_airframe_spec("survey_hex").mass == 2.98


def test_local_pair(registry):
    spec = hj.import_airframe("x500")["spec"]
    config = registry / "9999_gz_training"
    sdf = registry / "training.sdf"
    params = ["param set-default CA_ROTOR_COUNT 4", "param set-default SIM_GZ_EN 1"]
    parts = []
    for i, r in enumerate(spec["rotors"]):
        x, y, z = r["pos_frd"]
        spin = "ccw" if r["spin_dir"] > 0 else "cw"
        params += [
            f"param set-default CA_ROTOR{i}_PX {x}",
            f"param set-default CA_ROTOR{i}_PY {y}",
            f"param set-default CA_ROTOR{i}_KM {r['ca_km']}",
            f"param set-default SIM_GZ_EC_MIN{i+1} 150",
            f"param set-default SIM_GZ_EC_MAX{i+1} 1000",
        ]
        parts.append(
            f"""<link name="rotor{i}"><pose>{x} {-y} {-z} 0 0 0</pose><inertial>
        <mass>0.48</mass><inertia><ixx>.002</ixx><iyy>.002</iyy><izz>.003</izz></inertia>
        </inertial></link><plugin><linkName>rotor{i}</linkName><motorNumber>{i}</motorNumber>
        <turningDirection>{spin}</turningDirection><motorConstant>8.55e-6</motorConstant>
        <momentConstant>.016</momentConstant><timeConstantUp>.0125</timeConstantUp>
        <timeConstantDown>.025</timeConstantDown><maxRotVelocity>1000</maxRotVelocity>
        <rotorDragCoefficient>.00008</rotorDragCoefficient><rollingMomentCoefficient>.000001</rollingMomentCoefficient>
        </plugin>"""
        )
    config.write_text("\n".join(params))
    sdf.write_text('<sdf><model name="training">' + "".join(parts) + "</model></sdf>")
    with pytest.raises(ValueError, match="Missing parameters.*battery.*collision_radius"):
        hj.import_airframe("training", config=config, sdf=sdf)
    extras = {k: spec[k] for k in ("battery", "collision_radius", "landing_gear_height")}
    hj.import_airframe("training", config=config, sdf=sdf, parameters=extras)
    loaded = hj.get_airframe_spec("training")
    assert loaded.mass == 1.92 and loaded.provider == "gz"
    assert len(loaded.provenance["sources"]) == 2
    hj.load_composed_model("courtyard_pillars", "training")


def test_reject_invalid_profiles(registry):
    with pytest.raises(ValueError):
        hj.create_airframe("../bad", "iris")
    gains = hj.import_airframe("iris")["spec"]["gains"]
    with pytest.raises(ValueError):
        hj.create_airframe("bad", "iris", gains=dict(gains, mc_rr_int_lim=-0.1))
    with pytest.raises(ValueError):
        hj.create_airframe("bad", "iris", mass=150.0)
    assert not (registry / "bad").exists()


def test_h480_embedded_silo_contact_persists():
    env = hj.HeavenJoEnv(
        airframe="typhoon_h480", scene="industrial_park", use_mujoco=True, control_mode="position"
    )
    try:
        _, info = env.reset(options={"start_pos_ned": [6.6, 8.4, -3.0]})
        assert "silo_1" in info["hits"]
        _, reward, terminated, _, info = env.step(np.array([6.6, 8.4, -3.0, 0.0]))
        assert terminated and reward < 0 and "silo_1" in info["hits"]
    finally:
        env.close()
