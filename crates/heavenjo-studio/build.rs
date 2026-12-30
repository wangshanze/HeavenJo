//! Build script for `heavenjo-studio`: embeds `assets/icons/heavenjo.ico` and
//! Windows `VERSIONINFO` metadata into `HeavenJo.exe` without extra crates.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let ico_path = manifest_dir
        .join("..")
        .join("..")
        .join("assets")
        .join("icons")
        .join("heavenjo.ico");

    println!("cargo:rerun-if-changed={}", ico_path.display());
    println!("cargo:rerun-if-changed=build.rs");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    if !ico_path.exists() {
        println!(
            "cargo:warning=HeavenJo icon not found at {}; skipping Windows resource embedding.",
            ico_path.display()
        );
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let rc_path = out_dir.join("heavenjo.rc");
    let res_path = out_dir.join("heavenjo.res");

    let ico_escaped = ico_path
        .canonicalize()
        .unwrap_or(ico_path)
        .to_string_lossy()
        // Strip extended-length verbatim prefix `\\?\` because rc.exe rejects it.
        .trim_start_matches(r"\\?\")
        .replace('\\', "/");

    let version = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.2.0".into());
    let mut parts = version.split('.').map(|s| s.parse::<u16>().unwrap_or(0));
    let major = parts.next().unwrap_or(0);
    let minor = parts.next().unwrap_or(2);
    let patch = parts.next().unwrap_or(0);

    let rc_content = format!(
        r#"1 ICON "{ico}"

1 VERSIONINFO
FILEVERSION {major},{minor},{patch},0
PRODUCTVERSION {major},{minor},{patch},0
FILEOS 0x40004
FILETYPE 0x1
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "HeavenJo"
            VALUE "FileDescription", "HeavenJo - Native Rust MuJoCo Quadrotor Studio"
            VALUE "FileVersion", "{version}.0"
            VALUE "InternalName", "HeavenJo"
            VALUE "OriginalFilename", "HeavenJo.exe"
            VALUE "ProductName", "HeavenJo Studio"
            VALUE "ProductVersion", "{version}"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#,
        ico = ico_escaped,
        major = major,
        minor = minor,
        patch = patch,
        version = version,
    );

    fs::write(&rc_path, rc_content).expect("failed to write heavenjo.rc");

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    if target_env == "msvc" {
        if let Some(rc_exe) = find_rc_exe() {
            let status = Command::new(&rc_exe)
                .args(["/nologo", "/fo"])
                .arg(&res_path)
                .arg(&rc_path)
                .status()
                .expect("failed to invoke Windows rc.exe");
            if !status.success() {
                panic!("rc.exe failed with status {status}");
            }
            println!("cargo:rustc-link-arg-bin=HeavenJo={}", res_path.display());
        } else {
            println!("cargo:warning=Windows SDK rc.exe not found; HeavenJo.exe will use default icon.");
        }
    } else if target_env == "gnu" {
        let status = Command::new("windres")
            .arg(&rc_path)
            .arg("-O")
            .arg("coff")
            .arg(&res_path)
            .status();
        if let Ok(s) = status {
            if s.success() {
                println!("cargo:rustc-link-arg-bin=HeavenJo={}", res_path.display());
            }
        }
    }
}

fn find_rc_exe() -> Option<PathBuf> {
    // 1. Direct PATH lookup
    if Command::new("rc.exe").arg("/?").output().is_ok() {
        return Some(PathBuf::from("rc.exe"));
    }

    // 2. Standard Windows 10/11 SDK locations (pick highest installed SDK version)
    let arch = match env::var("CARGO_CFG_TARGET_ARCH").as_deref() {
        Ok("x86_64") => "x64",
        Ok("aarch64") => "arm64",
        Ok("x86") => "x86",
        _ => "x64",
    };

    for root in [
        r"C:\Program Files (x86)\Windows Kits\10\bin",
        r"C:\Program Files\Windows Kits\10\bin",
    ] {
        let bin_root = Path::new(root);
        if let Ok(entries) = fs::read_dir(bin_root) {
            let mut candidates: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path().join(arch).join("rc.exe"))
                .filter(|p| p.is_file())
                .collect();
            candidates.sort();
            if let Some(best) = candidates.pop() {
                return Some(best);
            }
        }
    }
    None
}
