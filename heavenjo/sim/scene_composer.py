"""Scene & Airframe MJCF Composer for HeavenJo.

Supports two seamless workflows:
  1. Decoupled Composition: Combine ANY scene XML (e.g., `courtyard_pillars`, `slalom_tilted_gap`,
     or a user's custom room XML) with ANY airframe XML (`x500`, `iris`, or custom drone MJCF).
  2. Standalone MuJoCo XML Import: Load an existing self-contained MuJoCo scene XML that already
     defines `<body name="drone">` (100% compatible with VLM_DiffMPC benchmark scenes).
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

import mujoco

PACKAGE_ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[2]))
# Wheels bundle the models under heavenjo. Source and frozen apps keep a sibling assets tree.
ASSETS_ROOT = Path(__file__).resolve().parents[1] / "assets"
if not ASSETS_ROOT.is_dir():
    ASSETS_ROOT = PACKAGE_ROOT / "assets"

BUILTIN_SCENES: Dict[str, Path] = {
    "courtyard_pillars": ASSETS_ROOT / "scenes" / "courtyard_pillars.xml",
    "slalom_tilted_gap": ASSETS_ROOT / "scenes" / "slalom_tilted_gap.xml",
    "warehouse_logistics": ASSETS_ROOT / "scenes" / "warehouse_logistics.xml",
    "industrial_park": ASSETS_ROOT / "scenes" / "industrial_park.xml",
}

BUILTIN_DRONE_XMLS: Dict[str, Path] = {
    "x500": ASSETS_ROOT / "drones" / "x500" / "x500.xml",
    "iris": ASSETS_ROOT / "drones" / "iris" / "iris.xml",
    "px4vision": ASSETS_ROOT / "drones" / "px4vision" / "px4vision.xml",
    "typhoon_h480": ASSETS_ROOT / "drones" / "typhoon_h480" / "typhoon_h480.xml",
    "qav250": ASSETS_ROOT / "drones" / "qav250" / "qav250.xml",
}


def resolve_scene_path(scene: Union[str, Path]) -> Path:
    """Resolve a built-in scene name or filesystem path to an existing XML file."""
    if isinstance(scene, str) and scene.lower().strip() in BUILTIN_SCENES:
        return BUILTIN_SCENES[scene.lower().strip()]
    p = Path(scene).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(
            f"Scene XML not found: {scene}. Built-in scenes: {list(BUILTIN_SCENES.keys())}"
        )
    return p


def resolve_airframe_xml_path(airframe: Union[str, Path]) -> Path:
    """Resolve a built-in airframe name or custom MJCF path."""
    if isinstance(airframe, str) and airframe.lower().strip() in BUILTIN_DRONE_XMLS:
        return BUILTIN_DRONE_XMLS[airframe.lower().strip()]
    p = Path(airframe).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(
            f"Airframe XML not found: {airframe}. Built-in airframes: {list(BUILTIN_DRONE_XMLS.keys())}"
        )
    return p


def _resolve_asset_file_paths(root: ET.Element, xml_dir: Path) -> None:
    """Rewrite relative mesh/texture file attributes to absolute paths for safe cross-directory merging."""
    compiler = root.find("compiler")
    meshdir = Path(compiler.attrib["meshdir"]) if (compiler is not None and "meshdir" in compiler.attrib) else Path(".")
    texturedir = (
        Path(compiler.attrib["texturedir"])
        if (compiler is not None and "texturedir" in compiler.attrib)
        else Path(".")
    )
    mesh_base = meshdir if meshdir.is_absolute() else (xml_dir / meshdir).resolve()
    tex_base = texturedir if texturedir.is_absolute() else (xml_dir / texturedir).resolve()

    asset = root.find("asset")
    if asset is None:
        return

    for elem in asset:
        if "file" not in elem.attrib:
            continue
        f_path = Path(elem.attrib["file"])
        if f_path.is_absolute():
            continue
        base = tex_base if elem.tag == "texture" else mesh_base
        abs_path = (base / f_path).resolve()
        elem.attrib["file"] = abs_path.as_posix()

    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)


def _has_drone_body(root: ET.Element) -> bool:
    wb = root.find("worldbody")
    if wb is None:
        return False
    for body in wb.iter("body"):
        if body.attrib.get("name") == "drone":
            return True
    return False


def compose_mjcf_xml(
    scene: Union[str, Path],
    airframe: Union[str, Path] = "x500",
    force_replace_drone: bool = False,
) -> Tuple[str, Dict[str, object]]:
    """Compose scene XML + airframe XML into a single self-contained MJCF XML string.

    Returns `(xml_string, metadata)`.
    """
    scene_path = resolve_scene_path(scene)
    scene_tree = ET.parse(scene_path)
    scene_root = scene_tree.getroot()
    _resolve_asset_file_paths(scene_root, scene_path.parent)

    already_has_drone = _has_drone_body(scene_root)
    if already_has_drone and not force_replace_drone:
        xml_str = ET.tostring(scene_root, encoding="unicode")
        return xml_str, {
            "scene_path": str(scene_path),
            "airframe_xml": None,
            "composed": False,
        }

    # If replacing an existing drone body, remove the old one first
    wb = scene_root.find("worldbody")
    if wb is None:
        wb = ET.SubElement(scene_root, "worldbody")
    if already_has_drone and force_replace_drone:
        for child in list(wb):
            if child.tag == "body" and child.attrib.get("name") == "drone":
                wb.remove(child)

    drone_path = resolve_airframe_xml_path(airframe)
    drone_tree = ET.parse(drone_path)
    drone_root = drone_tree.getroot()
    _resolve_asset_file_paths(drone_root, drone_path.parent)

    # Merge <asset>
    scene_asset = scene_root.find("asset")
    if scene_asset is None:
        scene_asset = ET.SubElement(scene_root, "asset")
    drone_asset = drone_root.find("asset")
    if drone_asset is not None:
        existing_names = {(el.tag, el.attrib.get("name")) for el in scene_asset if "name" in el.attrib}
        for el in list(drone_asset):
            key = (el.tag, el.attrib.get("name"))
            if key[1] is not None and key in existing_names:
                continue
            scene_asset.append(el)

    # Merge <default>
    scene_default = scene_root.find("default")
    if scene_default is None:
        scene_default = ET.SubElement(scene_root, "default")
    drone_default = drone_root.find("default")
    if drone_default is not None:
        for el in list(drone_default):
            scene_default.append(el)

    # Inject <body name="drone"> into <worldbody>
    drone_wb = drone_root.find("worldbody")
    if drone_wb is None:
        raise ValueError(f"Airframe XML {drone_path} has no <worldbody>.")
    drone_body = None
    for child in drone_wb:
        if child.tag == "body" and child.attrib.get("name") == "drone":
            drone_body = child
            break
    if drone_body is None:
        raise ValueError(f"Airframe XML {drone_path} has no <body name='drone'>.")
    wb.append(drone_body)

    xml_str = ET.tostring(scene_root, encoding="unicode")
    return xml_str, {
        "scene_path": str(scene_path),
        "airframe_xml": str(drone_path),
        "composed": True,
    }


def load_composed_model(
    scene: Union[str, Path],
    airframe: Union[str, Path] = "x500",
    force_replace_drone: bool = False,
) -> Tuple[mujoco.MjModel, mujoco.MjData, Dict[str, object]]:
    """Build and compile a MuJoCo `(MjModel, MjData)` from scene + airframe."""
    xml_str, meta = compose_mjcf_xml(scene, airframe=airframe, force_replace_drone=force_replace_drone)
    mj_model = mujoco.MjModel.from_xml_string(xml_str)
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)
    return mj_model, mj_data, meta
