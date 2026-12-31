"""Offline PX4 catalog, rigid multirotor SDF import and persistent local profiles."""

import hashlib
import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from .sim.scene_composer import ASSETS_ROOT, BUILTIN_DRONE_XMLS
from .core.airframes import AirframeSpec, BUILTIN_AIRFRAMES
from ._rust_core import rust_core


def catalog():
    return json.loads((ASSETS_ROOT / "px4_catalog.json").read_text("utf8"))


def _pose(node):
    p = node.find("pose")
    if p is None:
        return np.zeros(3), np.eye(3)
    if p.attrib:
        raise ValueError("Resolve relative frames and pose units before importing")
    x, y, z, r, pitch, yaw = map(float, p.text.split())
    return np.array([x, y, z]), Rotation.from_euler("xyz", [r, pitch, yaw]).as_matrix()


def _plant(files, params):
    links, motors, channels = {}, {}, {}
    includes = {}
    meshes = set()
    for path in files:
        root = ET.parse(path)
        model = root.find("model")
        if model is None or model.find("model") is not None:
            raise ValueError("Expected a flat SDF model")
        for inc in model.findall("include"):
            key = inc.findtext("uri", "").removeprefix("model://")
            if key in includes:
                raise ValueError(f"Repeated include {key} is unsupported")
            includes[key] = _pose(inc)
        base, axes_model = includes.pop(model.get("name"), (np.zeros(3), np.eye(3)))
        meshes.update(m.text for m in model.findall("./link/visual/geometry/mesh/uri"))
        for link in root.findall("./model/link"):
            name = link.attrib["name"]
            if model.find("plugin/motorNumber") is None and name == "link":
                name = model.get("name") + "::" + name
            if name in links:
                raise ValueError(f"Duplicate link {name}")
            pos, rot = _pose(link)
            pos, rot = base + axes_model @ pos, axes_model @ rot
            inertial = link.find("inertial")
            if inertial is None:
                raise ValueError(f"Missing inertial for {name}")
            offset, orient = _pose(inertial)
            mass = float(inertial.findtext("mass"))
            tensor = np.array(
                [
                    [float(inertial.findtext("inertia/i" + "".join(sorted([a, b])), "0")) for a in "xyz"]
                    for b in "xyz"
                ]
            )
            if mass <= 0 or min(np.linalg.eigvalsh(tensor)) <= 0:
                raise ValueError(f"Invalid mass or inertia for {name}")
            axes = rot @ orient
            links[name] = (mass, pos + rot @ offset, axes @ tensor @ axes.T, pos, rot)
        for m in root.findall("./model/plugin"):
            if m.find("motorNumber") is None:
                continue
            i = int(m.findtext("motorNumber"))
            if i in motors:
                raise ValueError(f"Duplicate motor {i}")
            motors[i] = m
        for c in root.findall(".//control_channels/channel"):
            if (
                c.findtext("joint_control_type") == "velocity"
                and int(c.findtext("input_index")) in motors
            ):
                if float(c.findtext("input_offset", "0")):
                    raise ValueError("Nonzero motor input offset unsupported")
                channels[int(c.findtext("input_index"))] = (
                    float(c.findtext("zero_position_armed")),
                    float(c.findtext("input_scaling")),
                )
    if includes:
        raise ValueError(f"Missing SDF includes, supply parent then dependencies: {sorted(includes)}")
    n = len(motors)
    if n not in (4, 6, 8) or set(motors) != set(range(n)):
        raise ValueError("Expected 4, 6 or 8 contiguous motorNumber entries and all included SDF files")
    mass = sum(m for m, *_ in links.values())
    com = sum(m * p for m, p, *_ in links.values()) / mass
    inertia = np.zeros((3, 3))
    for m, pos, tensor, *_ in links.values():
        d = pos - com
        inertia += tensor + m * ((d @ d) * np.eye(3) - np.outer(d, d))
    frd = np.diag([1.0, -1.0, -1.0])
    inertia = frd @ inertia @ frd
    rotors, calibration = [], []
    for i in range(n):
        motor = motors[i]
        for field in (
            "linkName",
            "turningDirection",
            "motorConstant",
            "momentConstant",
            "timeConstantUp",
            "timeConstantDown",
            "maxRotVelocity",
            "rotorDragCoefficient",
            "rollingMomentCoefficient",
        ):
            if not motor.findtext(field):
                raise ValueError(f"Missing motor {i} field {field}")
        pos, rot = links[motor.findtext("linkName")][3:]
        if not np.allclose(rot[:, 2], [0, 0, 1], atol=1e-5):
            raise ValueError("Only parallel vertical rotors are supported")
        spin = {"cw": -1, "ccw": 1}[motor.findtext("turningDirection")]
        rotors.append(dict(pos_frd=(frd @ (pos - com)).tolist(), spin_dir=spin, ca_km=spin * 0.05))
        if i in channels:
            idle, span = channels[i]
        else:
            idle = params[f"SIM_GZ_EC_MIN{i+1}"]
            span = params[f"SIM_GZ_EC_MAX{i+1}"] - idle
        fields = dict(
            motor_constant="motorConstant",
            moment_constant="momentConstant",
            max_rot_velocity="maxRotVelocity",
            time_constant_up="timeConstantUp",
            time_constant_down="timeConstantDown",
            rotor_drag_coeff="rotorDragCoefficient",
            rolling_moment_coeff="rollingMomentCoefficient",
        )
        calibration.append(
            dict(
                idle_rot_velocity=idle,
                input_scaling=span,
                **{k: float(motor.findtext(v)) for k, v in fields.items()},
            )
        )
    if len(channels) not in (0, n):
        raise ValueError("Incomplete Classic control_channels")
    if any(c != calibration[0] for c in calibration):
        raise ValueError("Mixed propulsion systems unsupported")
    # The scalar hover API assumes balanced equal thrust. Retain the measured offsets in metadata.
    shift = np.mean([r["pos_frd"] for r in rotors], axis=0)
    shift[2] = 0
    for r in rotors:
        r["pos_frd"] = (r["pos_frd"] - shift).tolist()
    return dict(
        mass=mass,
        inertia_diag=inertia.diagonal().tolist(),
        inertia_offdiag=inertia[np.triu_indices(3, 1)].tolist(),
        rotors=rotors,
        linear_drag_coeff=[0.0] * 3,
        quad_drag_coeff=[0.0] * 3,
        classic=bool(channels),
        **calibration[0],
    ), dict(
        com_flu=com.tolist(),
        inertia_frd=inertia.tolist(),
        rotor_origin_shift_frd=shift.tolist(),
        links=len(links),
        mesh_uris=sorted(meshes),
    )


def _params(path):
    # Never run firmware scripts on the host.
    return {
        k: float(v)
        for k, v in re.findall(
            r"(?m)^\s*param set(?:-default)?\s+(\w+)\s+([-+\d.eE]+)\s*(?:#.*)?$", path.read_text("utf8")
        )
    }


def import_airframe(name, *, sdf=(), config=None, upstream=None, parameters=None, save=True):
    """Resolve a catalog key, local SDF/config pair, or complete custom specification."""
    cat = catalog()
    entry = cat["models"].get(name, {}) if config is None and not sdf else {}
    if entry and upstream is None and parameters is not None:
        raise ValueError("Use create_airframe with a new ID to modify a catalog model")
    if entry and upstream is None and parameters is None:
        record = json.loads((ASSETS_ROOT / "airframes.json").read_text("utf8"))[name]
        validate(record["spec"])
        return record
    if upstream is not None and not entry:
        raise ValueError("Unknown catalog ID. Supply explicit sdf and config paths for local models.")
    if entry:
        config, *sdf = [Path(upstream) / path for path in entry["source_files"]]
    if isinstance(sdf, (str, Path)):
        sdf = [sdf]
    files = list(map(Path, sdf))
    params = dict(cat["defaults"])
    if config:
        config = Path(config)
        params.update(_params(config))
    spec = {k: entry[k] for k in ("battery", "collision_radius", "landing_gear_height") if k in entry}
    inputs = ([config] if config else []) + files
    paths = entry.get("source_files", [p.as_posix() for p in inputs])
    metadata = dict(
        sources={key: hashlib.sha256(p.read_bytes()).hexdigest() for key, p in zip(paths, inputs)},
        overrides=sorted(parameters or {}),
        defaults_source=cat["px4"],
        visual_source=entry.get("visual") or "procedural",
    )
    if files:
        try:
            plant, details = _plant(files, params)
        except (KeyError, TypeError, ET.ParseError) as exc:
            raise ValueError(f"Missing or unsupported SDF, ESC or PX4 field: {exc}") from exc
        spec.update(plant)
        metadata.update(details)
    else:
        spec.update(entry.get("estimates", {}))
    spec.update(
        name=name,
        px4_airframe_id=config.name if config else "custom",
        thr_mdl_fac=params["THR_MDL_FAC"],
        gains={k: params[v] for k, v in cat["gain_keys"].items()},
        firmware_hover=params["MPC_THR_HOVER"],
        provider=entry.get("provider", "local"),
    )
    if config and not entry:
        spec["provider"] = (
            "gz" if params.get("SIM_GZ_EN") else "classic" if spec.get("classic") else "local"
        )
    spec.update(parameters or {})
    spec["name"] = name
    if entry:
        known = json.loads((ASSETS_ROOT / "airframes.json").read_text("utf8"))[name]["metadata"][
            "sources"
        ]
        if metadata["sources"] != known:
            raise ValueError(
                "Source digest mismatch. Use a new ID and explicit local files for changes."
            )
    if config:
        if any(
            key in params and params[key] != value
            for i in range(len(spec.get("rotors", [])))
            for key, value in (
                (f"CA_ROTOR{i}_AX", 0),
                (f"CA_ROTOR{i}_AY", 0),
                (f"CA_ROTOR{i}_AZ", -1),
                (f"SIM_GZ_EC_FUNC{i+1}", 101 + i),
            )
        ):
            raise ValueError("Only vertical rotors and sequential actuator channels are supported")
        if params.get("CA_ROTOR_COUNT") != len(spec.get("rotors", [])):
            raise ValueError("Missing or inconsistent CA_ROTOR_COUNT / SDF motors")
        for i, r in enumerate(spec["rotors"]):
            try:
                r["allocation"] = [params[f"CA_ROTOR{i}_P{axis}"] for axis in "XY"]
            except KeyError as exc:
                raise ValueError(f"Missing allocator field {exc}") from exc
            r["ca_km"] = params.get(f"CA_ROTOR{i}_KM", 0.05)
    record = dict(spec=spec, metadata=metadata, visual=entry.get("visual"))
    if entry:
        metadata.update(
            paths=entry["source_files"],
            firmware=cat["px4"],
            simulator=cat.get(entry["provider"]),
            estimated=list(entry.get("estimates", {})),
        )
    validate(spec)
    if save and not entry:
        register(record)
    return record


def validate(spec):
    fields = {
        "mass",
        "inertia_diag",
        "motor_constant",
        "moment_constant",
        "max_rot_velocity",
        "idle_rot_velocity",
        "time_constant_up",
        "time_constant_down",
        "rotor_drag_coeff",
        "rolling_moment_coeff",
        "rotors",
        "collision_radius",
        "landing_gear_height",
        "battery",
        "linear_drag_coeff",
        "quad_drag_coeff",
        "thr_mdl_fac",
        "gains",
        "px4_airframe_id",
    }
    if fields - spec.keys():
        raise ValueError("Missing parameters: " + ", ".join(sorted(fields - spec.keys())))
    json.dumps(spec, allow_nan=False)
    if not re.fullmatch("[a-z][a-z0-9_]{0,47}", spec["name"]):
        raise ValueError("Use a lowercase identifier")
    for group, keys in (
        ("gains", set(catalog()["gain_keys"]) - {"gyro_cutoff_hz"}),
        ("battery", set(next(iter(catalog()["models"].values()))["battery"])),
    ):
        missing = keys - spec[group].keys()
        if missing:
            raise ValueError(f"Missing {group} parameters: {sorted(missing)}")
    r = spec["rotors"]
    for i, motor in enumerate(r):
        missing = {"pos_frd", "spin_dir", "ca_km"} - motor.keys()
        if missing:
            raise ValueError(f"Missing rotor {i} parameters: {sorted(missing)}")
    if len(r) not in (4, 6, 8) or any(
        x["spin_dir"] not in (-1, 1) or x["ca_km"] * x["spin_dir"] <= 0 for x in r
    ):
        raise ValueError("Invalid rotor count, direction or torque signs")
    b = [[*x.get("allocation", x["pos_frd"][:2]), x["ca_km"], 1] for x in r]
    if np.linalg.matrix_rank(b) != 4:
        raise ValueError("Singular allocation")
    if (
        min(
            *spec["inertia_diag"],
            *(
                spec[k]
                for k in (
                    "mass",
                    "motor_constant",
                    "moment_constant",
                    "time_constant_up",
                    "time_constant_down",
                    "collision_radius",
                    "landing_gear_height",
                )
            ),
        )
        <= 0
    ):
        raise ValueError("Nonpositive physical parameter")
    if spec["gains"].get("gyro_cutoff_hz", 40.0) < 0:
        raise ValueError("Negative gyro cutoff")
    x, y, z = spec["inertia_diag"]
    xy, xz, yz = spec.get("inertia_offdiag", (0, 0, 0))
    if np.linalg.eigvalsh([[x, xy, xz], [xy, y, yz], [xz, yz, z]]).min() <= 0:
        raise ValueError("Inertia tensor must be positive definite")
    span = spec.get("input_scaling")
    if span is None:
        span = spec["max_rot_velocity"] - spec["idle_rot_velocity"]
    w = np.sqrt(9.80665 * spec["mass"] / (len(r) * spec["motor_constant"]))
    if not (
        0
        <= spec["idle_rot_velocity"]
        < w
        < min(spec["max_rot_velocity"], spec["idle_rot_velocity"] + span)
        and 0 <= spec["thr_mdl_fac"] <= 1
    ):
        raise ValueError("Hover outside actuator envelope")


def register(record):
    """Validate and atomically install a new user profile. Catalog IDs are reserved."""
    spec = record["spec"]
    validate(spec)
    name = spec["name"]
    if name in catalog()["models"]:
        raise ValueError("Choose a new name for a catalog derivative")
    spec = dict(spec, provenance=record.get("metadata", {}))
    raw = json.dumps(spec, allow_nan=False)
    rust_core.register_airframe(raw)
    BUILTIN_DRONE_XMLS[name] = Path(rust_core.airframe_xml_path(name))
    BUILTIN_AIRFRAMES[name] = lambda: AirframeSpec.from_rust_json(rust_core.get_airframe_spec_json(name))
    return AirframeSpec.from_rust_json(raw)


def create_airframe(name, template, **changes):
    """Derive a new local vehicle and its procedural visual from a catalog template."""
    record = import_airframe(template)
    spec = record["spec"]
    spec.update(changes)
    spec.update(name=name, provider="local", px4_airframe_id="custom", firmware_hover=None)
    record["metadata"] = {
        "template": template,
        "overrides": sorted(changes),
        "base": record["metadata"],
        "visual_source": "procedural",
    }
    return register(record)
