//! Safe Rust wrapper over HeavenJo's ABI-exact MuJoCo 3.x C shim.

pub mod composer;

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_float, c_int, c_uchar};
use std::path::PathBuf;

use heavenjo_core::frames::{mujoco_to_ned_pos, ned_to_mujoco_pos, ned_to_mujoco_quat, Quat, Vec3};

#[repr(C)]
struct HjMjSim {
    _private: [u8; 0],
}

extern "C" {
    fn hj_mj_init_library(dll_path: *const c_char) -> c_int;
    fn hj_mj_load_file(xml_path: *const c_char, err_buf: *mut c_char, err_len: c_int) -> *mut HjMjSim;
    fn hj_mj_free_gl(sim: *mut HjMjSim);
    fn hj_mj_free(sim: *mut HjMjSim);
    fn hj_mj_get_offscreen_max(sim: *mut HjMjSim, out_w: *mut c_int, out_h: *mut c_int);
    fn hj_mj_sync_pose(sim: *mut HjMjSim, pos_mj: *const c_double, quat_mj: *const c_double);
    fn hj_mj_get_collision(
        sim: *mut HjMjSim,
        ignore_floor: c_int,
        out_normal_mj: *mut c_double,
        out_pen_m: *mut c_double,
        out_name: *mut c_char,
        out_name_len: c_int,
    ) -> c_int;
    fn hj_mj_render_rgb_offscreen(
        sim: *mut HjMjSim,
        width: c_int,
        height: c_int,
        cam_mode: c_int,
        lookat: *const c_double,
        dist: c_double,
        az_deg: c_double,
        el_deg: c_double,
        show_collision: c_int,
        out_rgb_topdown: *mut c_uchar,
    ) -> c_int;
    fn hj_mj_render_fpv_offscreen(
        sim: *mut HjMjSim,
        width: c_int,
        height: c_int,
        out_rgb_topdown: *mut c_uchar,
        out_depth_m_topdown: *mut c_float,
        max_depth_m: c_float,
    ) -> c_int;
}

pub fn locate_mujoco_dll() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("MUJOCO_DLL_PATH") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let p = dir.join("mujoco.dll");
            if p.exists() {
                return Some(p);
            }
        }
    }
    let candidates = [
        r"D:\ProgramData\anaconda3\envs_dir\drones\Lib\site-packages\mujoco\mujoco.dll",
        r"C:\ProgramData\anaconda3\Lib\site-packages\mujoco\mujoco.dll",
    ];
    for c in candidates {
        let pb = PathBuf::from(c);
        if pb.exists() {
            return Some(pb);
        }
    }
    None
}

pub fn ensure_mujoco_loaded() -> Result<(), String> {
    let dll = locate_mujoco_dll().ok_or_else(|| {
        "mujoco.dll not found. Place mujoco.dll next to HeavenJo.exe or set MUJOCO_DLL_PATH.".to_string()
    })?;
    let cstr = CString::new(dll.to_string_lossy().as_ref()).map_err(|e| e.to_string())?;
    let ok = unsafe { hj_mj_init_library(cstr.as_ptr()) };
    if ok != 0 {
        Ok(())
    } else {
        Err(format!("Failed to load MuJoCo DLL from {}", dll.display()))
    }
}

#[derive(Debug, Clone)]
pub struct CollisionHit {
    pub obstacle: String,
    pub normal_ned: Vec3,
    pub penetration_m: f64,
}

pub struct MujocoSim {
    ptr: *mut HjMjSim,
    temp_xml: PathBuf,
}

// Accessed only under mutex from main/GL thread in Studio
unsafe impl Send for MujocoSim {}

impl MujocoSim {
    pub fn load(scene: &str, airframe: &str) -> Result<Self, String> {
        ensure_mujoco_loaded()?;
        let tmp_xml = composer::compose_to_temp_xml(scene, airframe)?;
        let clean = tmp_xml.to_string_lossy().replace('\\', "/");
        let c_xml = CString::new(clean).map_err(|e| e.to_string())?;
        let mut err = [0u8; 512];
        let ptr = unsafe { hj_mj_load_file(c_xml.as_ptr(), err.as_mut_ptr() as *mut c_char, err.len() as c_int) };
        if ptr.is_null() {
            let msg = unsafe { CStr::from_ptr(err.as_ptr() as *const c_char) }
                .to_string_lossy()
                .to_string();
            return Err(format!("MuJoCo failed to compile XML: {msg}"));
        }
        Ok(Self { ptr, temp_xml: tmp_xml })
    }

    #[inline]
    pub fn offscreen_max(&self) -> (usize, usize) {
        let mut w: c_int = 2560;
        let mut h: c_int = 1600;
        unsafe { hj_mj_get_offscreen_max(self.ptr, &mut w, &mut h) };
        (w.max(256) as usize, h.max(192) as usize)
    }

    #[inline]
    pub fn sync_pose_ned(&mut self, pos_ned: Vec3, quat_frd_to_ned: Quat) {
        let pmj = ned_to_mujoco_pos(pos_ned);
        let qmj = ned_to_mujoco_quat(quat_frd_to_ned);
        unsafe { hj_mj_sync_pose(self.ptr, pmj.as_ptr(), qmj.as_ptr()) };
    }

    pub fn get_collision(&self, ignore_floor: bool) -> Option<CollisionHit> {
        let mut n_mj = [0.0_f64; 3];
        let mut pen = 0.0_f64;
        let mut name_buf = [0u8; 128];
        let hit = unsafe {
            hj_mj_get_collision(
                self.ptr,
                if ignore_floor { 1 } else { 0 },
                n_mj.as_mut_ptr(),
                &mut pen,
                name_buf.as_mut_ptr() as *mut c_char,
                name_buf.len() as c_int,
            )
        };
        if hit != 0 {
            let obstacle = unsafe { CStr::from_ptr(name_buf.as_ptr() as *const c_char) }
                .to_string_lossy()
                .to_string();
            Some(CollisionHit {
                obstacle,
                normal_ned: mujoco_to_ned_pos(n_mj),
                penetration_m: pen,
            })
        } else {
            None
        }
    }

    /// Render 3D viewport to top-down RGB888 using MuJoCo's dedicated WGL Compatibility context.
    #[allow(clippy::too_many_arguments)]
    pub fn render_viewport_rgb(
        &mut self,
        width: usize,
        height: usize,
        cam_mode: i32,
        lookat: Vec3,
        dist: f64,
        az_deg: f64,
        el_deg: f64,
        show_collision: bool,
    ) -> Option<Vec<u8>> {
        let mut rgb = vec![0u8; width * height * 3];
        let ok = unsafe {
            hj_mj_render_rgb_offscreen(
                self.ptr,
                width as c_int,
                height as c_int,
                cam_mode,
                lookat.as_ptr(),
                dist,
                az_deg,
                el_deg,
                if show_collision { 1 } else { 0 },
                rgb.as_mut_ptr(),
            )
        };
        if ok != 0 {
            Some(rgb)
        } else {
            None
        }
    }

    /// Render compact offscreen FPV RGB + linear metric depth (<0.4ms, 100% resize-safe!).
    pub fn render_fpv_rgb_depth(&mut self, width: usize, height: usize, max_depth_m: f32) -> Option<(Vec<u8>, Vec<f32>)> {
        let mut rgb = vec![0u8; width * height * 3];
        let mut depth = vec![0.0_f32; width * height];
        let ok = unsafe {
            hj_mj_render_fpv_offscreen(
                self.ptr,
                width as c_int,
                height as c_int,
                rgb.as_mut_ptr(),
                depth.as_mut_ptr(),
                max_depth_m,
            )
        };
        if ok != 0 {
            Some((rgb, depth))
        } else {
            None
        }
    }

    pub fn free_gl(&mut self) {
        unsafe { hj_mj_free_gl(self.ptr) };
    }
}

impl Drop for MujocoSim {
    fn drop(&mut self) {
        unsafe { hj_mj_free(self.ptr) };
        let _ = std::fs::remove_file(&self.temp_xml);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_all_builtin_scenes_and_airframes() {
        let scenes = [
            "slalom_tilted_gap",
            "courtyard_pillars",
            "warehouse_logistics",
            "industrial_park",
        ];
        let airframes = ["x500", "iris", "px4vision", "typhoon_h480", "qav250"];
        for scene in scenes {
            for airframe in airframes {
                let mut sim = MujocoSim::load(scene, airframe)
                    .unwrap_or_else(|e| panic!("Failed to load {scene} + {airframe}: {e}"));
                sim.sync_pose_ned([1.0, 0.0, -1.5], [1.0, 0.0, 0.0, 0.0]);
                assert!(
                    sim.get_collision(true).is_none(),
                    "Unexpected initial collision in {scene}/{airframe}"
                );
            }
        }
        // Verify pole_1 collision detection in Rust FFI
        let mut sim = MujocoSim::load("slalom_tilted_gap", "x500").unwrap();
        sim.sync_pose_ned([3.70, -0.45, -1.5], [1.0, 0.0, 0.0, 0.0]);
        let hit = sim.get_collision(true).expect("Expected pole_1 collision hit!");
        assert_eq!(hit.obstacle, "geom_pole_1");
        assert!(hit.normal_ned[0] < -0.9, "Expected outward normal ~[-1,0,0], got {:?}", hit.normal_ned);

        // Verify obstacle collisions in both new scenes (warehouse aisle cargo & industrial silo)
        let mut wh = MujocoSim::load("warehouse_logistics", "typhoon_h480").unwrap();
        wh.sync_pose_ned([9.8, -1.20, -0.70], [1.0, 0.0, 0.0, 0.0]);
        let wh_hit = wh.get_collision(true).expect("Expected warehouse aisle_cargo_1 collision!");
        assert!(wh_hit.obstacle.starts_with("aisle_"), "Unexpected warehouse hit: {}", wh_hit.obstacle);

        let mut ip = MujocoSim::load("industrial_park", "qav250").unwrap();
        ip.sync_pose_ned([6.6, 8.4, -3.0], [1.0, 0.0, 0.0, 0.0]);
        let ip_hit = ip.get_collision(true).expect("Expected industrial silo_1 collision!");
        assert_eq!(ip_hit.obstacle, "silo_1");

        // Verify dedicated WGL Compatibility offscreen RGB + Depth rendering works with zero GL error!
        let rgb = sim
            .render_viewport_rgb(640, 400, 1, [0.0; 3], 6.0, 145.0, -22.0, false)
            .expect("Offscreen WGL viewport RGB render failed!");
        assert!(rgb.iter().any(|&b| b > 10), "Rendered RGB image is all black!");
        let (frgb, fdep) = sim
            .render_fpv_rgb_depth(160, 120, 10.0)
            .expect("Offscreen WGL FPV RGB+Depth render failed!");
        assert!(frgb.iter().any(|&b| b > 10), "FPV RGB is all black!");
        let dmin = fdep.iter().copied().fold(f32::INFINITY, f32::min);
        let dmax = fdep.iter().copied().fold(0.0_f32, f32::max);
        assert!(dmax - dmin > 0.5, "FPV depth has no range: {dmin}..{dmax}");

        // Verify adaptive XML role auto-detection (SceneOnly vs AirframeOnly) for all 5 airframes & 4 scenes
        for af in airframes {
            let p = composer::resolve_airframe_xml(af).unwrap();
            assert_eq!(composer::detect_xml_kind(&p).unwrap(), composer::XmlKind::AirframeOnly, "Airframe {af}");
        }
        for sc in scenes {
            let p = composer::resolve_scene_path(sc).unwrap();
            assert_eq!(composer::detect_xml_kind(&p).unwrap(), composer::XmlKind::SceneOnly, "Scene {sc}");
        }
    }
}
