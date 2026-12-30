//! Pure-Rust MuJoCo MJCF Scene + Airframe XML Composer.
//! Supports both decoupled (Scene XML + Airframe XML) and standalone full MuJoCo XML files.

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
        _ => PathBuf::from(airframe),
    };
    if p.exists() {
        Ok(fs::canonicalize(&p).unwrap_or(p))
    } else {
        Err(format!("Airframe XML not found: {}", p.display()))
    }
}

/// Rewrite relative `file="..."` attributes inside `<asset>...</asset>` to absolute POSIX paths.
fn absolutize_asset_paths(xml: &str, xml_dir: &Path) -> String {
    let doc = match roxmltree::Document::parse(xml) {
        Ok(d) => d,
        Err(_) => return xml.to_string(),
    };
    let mut meshdir = PathBuf::from(".");
    let mut texdir = PathBuf::from(".");
    if let Some(comp) = doc.descendants().find(|n| n.has_tag_name("compiler")) {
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
    if let Some(asset) = doc.descendants().find(|n| n.has_tag_name("asset")) {
        for child in asset.children().filter(|n| n.is_element()) {
            if let Some(attr) = child.attribute_node("file") {
                let raw = attr.value();
                let p = PathBuf::from(raw);
                if !p.is_absolute() {
                    let base = if child.has_tag_name("texture") { &tex_base } else { &mesh_base };
                    let abs = base.join(p);
                    let clean = abs.to_string_lossy().replace('\\', "/");
                    // Strip Windows verbatim prefix `\\?\` if present
                    let clean = clean.trim_start_matches("//?/").to_string();
                    replacements.push((attr.range_value(), clean));
                }
            }
        }
    }
    // Strip meshdir / texturedir attributes from compiler so MuJoCo uses our absolute paths cleanly
    if let Some(comp) = doc.descendants().find(|n| n.has_tag_name("compiler")) {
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

fn extract_inner(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let s = xml.find(&open)? + open.len();
    let e = xml[s..].find(&close)? + s;
    Some(xml[s..e].to_string())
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

        if let Some(d_assets) = extract_inner(&drone_xml, "asset") {
            if let Some(pos) = scene_xml.find("</asset>") {
                scene_xml.insert_str(pos, &format!("\n{d_assets}\n"));
            }
        }
        if let Some(d_def) = extract_inner(&drone_xml, "default") {
            if let Some(pos) = scene_xml.find("</default>") {
                scene_xml.insert_str(pos, &format!("\n{d_def}\n"));
            }
        }
        if let Some(d_wb) = extract_inner(&drone_xml, "worldbody") {
            if let Some(pos) = scene_xml.find("</worldbody>") {
                scene_xml.insert_str(pos, &format!("\n{d_wb}\n"));
            }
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
