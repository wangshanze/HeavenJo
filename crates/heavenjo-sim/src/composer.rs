//! Pure-Rust MuJoCo MJCF Scene + Airframe XML Composer (roxmltree AST-exact, nested-tag safe!).

use std::fs;
use std::path::{Path, PathBuf};

pub fn find_assets_root() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("assets");
            if p.exists() {
                return p;
            }
        }
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    for cand in [
        cwd.join("assets"),
        cwd.join("..").join("assets"),
        cwd.join("..").join("..").join("assets"),
        PathBuf::from(r"D:\phd\2026\HeavenJo\assets"),
    ] {
        if cand.exists() {
            return cand;
        }
    }
    cwd.join("assets")
}

pub fn resolve_scene_path(scene: &str) -> Result<PathBuf, String> {
    let assets = find_assets_root();
    let p = match scene.trim().to_ascii_lowercase().as_str() {
        "courtyard_pillars" => assets.join("scenes").join("courtyard_pillars.xml"),
        "slalom_tilted_gap" => assets.join("scenes").join("slalom_tilted_gap.xml"),
        "warehouse_logistics" => assets.join("scenes").join("warehouse_logistics.xml"),
        "industrial_park" => assets.join("scenes").join("industrial_park.xml"),
        _ => PathBuf::from(scene),
    };
    if p.exists() {
        Ok(fs::canonicalize(&p).unwrap_or(p))
    } else {
        Err(format!("Scene XML not found: {}", p.display()))
    }
}

pub fn resolve_airframe_xml(airframe: &str) -> Result<PathBuf, String> {
    let assets = find_assets_root();
    let p = match airframe.trim().to_ascii_lowercase().as_str() {
        "x500" => assets.join("drones").join("x500").join("x500.xml"),
        "iris" => assets.join("drones").join("iris").join("iris.xml"),
        "px4vision" => assets.join("drones").join("px4vision").join("px4vision.xml"),
        "typhoon_h480" => assets.join("drones").join("typhoon_h480").join("typhoon_h480.xml"),
        "qav250" => assets.join("drones").join("qav250").join("qav250.xml"),
        _ => PathBuf::from(airframe),
    };
    if p.exists() {
        Ok(fs::canonicalize(&p).unwrap_or(p))
    } else {
        Err(format!("Airframe XML not found: {}", p.display()))
    }
}

/// Rewrite relative `file="..."` attributes inside `<asset>` to clean absolute POSIX paths.
fn absolutize_asset_paths(xml: &str, xml_dir: &Path) -> String {
    let doc = match roxmltree::Document::parse(xml) {
        Ok(d) => d,
        Err(_) => return xml.to_string(),
    };
    let mut meshdir = PathBuf::from(".");
    let mut texdir = PathBuf::from(".");
    if let Some(comp) = doc.root_element().children().find(|n| n.has_tag_name("compiler")) {
        if let Some(m) = comp.attribute("meshdir") {
            meshdir = PathBuf::from(m);
        }
        if let Some(t) = comp.attribute("texturedir") {
            texdir = PathBuf::from(t);
        }
    }
    let mesh_base = if meshdir.is_absolute() { meshdir } else { xml_dir.join(meshdir) };
    let tex_base = if texdir.is_absolute() { texdir } else { xml_dir.join(texdir) };

    let mut replacements: Vec<(std::ops::Range<usize>, String)> = Vec::new();
    if let Some(asset) = doc.root_element().children().find(|n| n.has_tag_name("asset")) {
        for child in asset.children().filter(|n| n.is_element()) {
            if let Some(attr) = child.attribute_node("file") {
                let raw = attr.value();
                let p = PathBuf::from(raw);
                if !p.is_absolute() {
                    let base = if child.has_tag_name("texture") { &tex_base } else { &mesh_base };
                    let abs = base.join(p);
                    let clean = abs.to_string_lossy().replace('\\', "/");
                    let clean = clean.trim_start_matches("//?/").to_string();
                    replacements.push((attr.range_value(), clean));
                }
            }
        }
    }
    if let Some(comp) = doc.root_element().children().find(|n| n.has_tag_name("compiler")) {
        for attr_name in ["meshdir", "texturedir"] {
            if let Some(attr) = comp.attribute_node(attr_name) {
                replacements.push((attr.range(), String::new()));
            }
        }
    }

    replacements.sort_by(|a, b| b.0.start.cmp(&a.0.start));
    let mut out = xml.to_string();
    for (range, rep) in replacements {
        out.replace_range(range, &rep);
    }
    out
}

/// Extract exact inner XML of a TOP-LEVEL child of `<mujoco>` (handles arbitrarily nested tags like `<default>`!).
fn extract_top_level_inner(xml: &str, tag: &str) -> Option<String> {
    let doc = roxmltree::Document::parse(xml).ok()?;
    let node = doc.root_element().children().find(|n| n.has_tag_name(tag))?;
    let outer = &xml[node.range()];
    let open_end = outer.find('>')? + 1;
    let close_tag = format!("</{tag}>");
    let close_start = outer.rfind(&close_tag)?;
    if close_start >= open_end {
        Some(outer[open_end..close_start].to_string())
    } else {
        None
    }
}

/// Auto-detected role of an imported MuJoCo `.xml` file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XmlKind {
    /// Arena/world without a `<body name="drone">` (injects currently selected airframe).
    SceneOnly,
    /// Standalone quadrotor airframe fragment (keeps current scene, swaps drone model).
    AirframeOnly,
    /// Complete scene that already includes both environment/floor and `<body name="drone">`.
    Combined,
}

/// Inspect a MuJoCo MJCF file's `<worldbody>` to automatically decide whether it is a
/// Scene, an Airframe, or a Combined scene+drone file.
pub fn detect_xml_kind(path: &Path) -> Result<XmlKind, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("Failed to read {}: {e}", path.display()))?;
    let doc = roxmltree::Document::parse(&raw).map_err(|e| format!("Invalid XML {}: {e}", path.display()))?;
    let Some(wb) = doc.root_element().children().find(|n| n.has_tag_name("worldbody")) else {
        return Ok(XmlKind::SceneOnly);
    };

    let mut has_drone_body = false;
    let mut top_bodies = 0usize;
    let mut has_env_geom = false;
    let mut has_light = false;

    for child in wb.children().filter(|n| n.is_element()) {
        if child.has_tag_name("body") {
            top_bodies += 1;
            let name = child.attribute("name").unwrap_or("").to_ascii_lowercase();
            if name == "drone"
                || name.contains("quad")
                || name.contains("uav")
                || name == "x500"
                || name == "iris"
                || name == "px4vision"
                || name == "typhoon_h480"
                || name == "qav250"
            {
                has_drone_body = true;
            }
        } else if child.has_tag_name("geom") {
            has_env_geom = true;
        } else if child.has_tag_name("light") {
            has_light = true;
        }
    }

    if has_drone_body {
        if has_env_geom || has_light || top_bodies > 1 {
            Ok(XmlKind::Combined)
        } else {
            Ok(XmlKind::AirframeOnly)
        }
    } else if !has_env_geom && !has_light && top_bodies == 1 {
        // Single isolated body with no floor/lights/obstacles -> treat as custom airframe
        Ok(XmlKind::AirframeOnly)
    } else {
        Ok(XmlKind::SceneOnly)
    }
}

/// Insert `snippet` right before the closing tag of a TOP-LEVEL child of `<mujoco>` (nested-tag safe!).
/// If `<tag>` does not exist yet in the scene XML, creates `<tag>...</tag>` right after `<mujoco ...>`.
fn insert_into_top_level(xml: &mut String, tag: &str, snippet: &str) {
    let insert_pos = {
        let Ok(doc) = roxmltree::Document::parse(xml) else {
            return;
        };
        doc.root_element()
            .children()
            .find(|n| n.has_tag_name(tag))
            .and_then(|node| {
                let range = node.range();
                let close_tag = format!("</{tag}>");
                xml[range.clone()].rfind(&close_tag).map(|rel| range.start + rel)
            })
    };
    if let Some(pos) = insert_pos {
        xml.insert_str(pos, &format!("\n{snippet}\n"));
    } else if let Some(mj_start) = xml.find("<mujoco") {
        if let Some(rel_end) = xml[mj_start..].find('>') {
            let pos = mj_start + rel_end + 1;
            xml.insert_str(pos, &format!("\n<{tag}>\n{snippet}\n</{tag}>\n"));
        }
    }
}

/// Compose Scene XML + Airframe XML into a temporary self-contained MJCF file path.
pub fn compose_to_temp_xml(scene: &str, airframe: &str) -> Result<PathBuf, String> {
    let scene_path = resolve_scene_path(scene)?;
    let scene_raw = fs::read_to_string(&scene_path).map_err(|e| e.to_string())?;
    let mut scene_xml = absolutize_asset_paths(&scene_raw, scene_path.parent().unwrap_or(Path::new(".")));

    let already_has_drone = scene_xml.contains("name=\"drone\"") || scene_xml.contains("name='drone'");
    if !already_has_drone {
        let drone_path = resolve_airframe_xml(airframe)?;
        let drone_raw = fs::read_to_string(&drone_path).map_err(|e| e.to_string())?;
        let drone_xml = absolutize_asset_paths(&drone_raw, drone_path.parent().unwrap_or(Path::new(".")));

        if let Some(d_assets) = extract_top_level_inner(&drone_xml, "asset") {
            insert_into_top_level(&mut scene_xml, "asset", &d_assets);
        }
        if let Some(d_def) = extract_top_level_inner(&drone_xml, "default") {
            insert_into_top_level(&mut scene_xml, "default", &d_def);
        }
        if let Some(d_wb) = extract_top_level_inner(&drone_xml, "worldbody") {
            insert_into_top_level(&mut scene_xml, "worldbody", &d_wb);
        }
    }

    let tmp_path = std::env::temp_dir().join(format!(
        "heavenjo_composed_{}_{}.xml",
        std::process::id(),
        airframe.replace(|c: char| !c.is_alphanumeric(), "_")
    ));
    fs::write(&tmp_path, scene_xml).map_err(|e| e.to_string())?;
    Ok(tmp_path)
}
