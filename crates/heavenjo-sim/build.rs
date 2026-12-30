use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=csrc/mujoco_shim.c");
    println!("cargo:rerun-if-env-changed=MUJOCO_INCLUDE_DIR");

    let inc_dir = std::env::var("MUJOCO_INCLUDE_DIR")
        .map(PathBuf::from)
        .ok()
        .filter(|p| p.exists())
        .or_else(|| {
            let candidates = [
                r"D:\ProgramData\anaconda3\envs_dir\drones\Lib\site-packages\mujoco\include",
                r"C:\ProgramData\anaconda3\Lib\site-packages\mujoco\include",
            ];
            candidates.iter().map(PathBuf::from).find(|p| p.exists())
        })
        .expect("Could not locate MuJoCo C include directory. Set MUJOCO_INCLUDE_DIR.");

    cc::Build::new()
        .file("csrc/mujoco_shim.c")
        .include(&inc_dir)
        .opt_level(3)
        .compile("heavenjo_mujoco_shim");

    #[cfg(target_os = "windows")]
    {
        println!("cargo:rustc-link-lib=opengl32");
        println!("cargo:rustc-link-lib=gdi32");
        println!("cargo:rustc-link-lib=user32");
    }
}
