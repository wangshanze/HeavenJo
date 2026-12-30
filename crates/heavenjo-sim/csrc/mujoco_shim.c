/*
 * HeavenJo ABI-exact MuJoCo 3.x C Shim (runtime dynamic loader for mujoco.dll).
 * Creates a dedicated native Win32 WGL Compatibility OpenGL context for MuJoCo's renderer
 * so it NEVER clashes with eframe/egui's OpenGL Core Profile context and works reliably on
 * every Windows GPU (NVIDIA, AMD, Intel) with zero resize corruption!
 */

#define _CRT_SECURE_NO_WARNINGS
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <GL/gl.h>
typedef HMODULE hj_lib_t;
#define HJ_SYM(lib, name) GetProcAddress((lib), (name))
#else
#include <dlfcn.h>
typedef void* hj_lib_t;
#define HJ_SYM(lib, name) dlsym((lib), (name))
#endif

#include <mujoco/mujoco.h>

/* Dynamically loaded MuJoCo C API function pointers */
typedef struct {
    hj_lib_t lib;
    mjModel* (*mj_loadXML)(const char*, const mjVFS*, char*, int);
    mjData*  (*mj_makeData)(const mjModel*);
    void     (*mj_deleteModel)(mjModel*);
    void     (*mj_deleteData)(mjData*);
    void     (*mj_forward)(const mjModel*, mjData*);
    int      (*mj_name2id)(const mjModel*, int, const char*);
    const char* (*mj_id2name)(const mjModel*, int, int);
    mjtNum   (*mj_geomDistance)(const mjModel*, const mjData*, int, int, mjtNum, mjtNum[6]);

    void (*mjv_defaultCamera)(mjvCamera*);
    void (*mjv_defaultOption)(mjvOption*);
    void (*mjv_defaultScene)(mjvScene*);
    void (*mjv_makeScene)(const mjModel*, mjvScene*, int);
    void (*mjv_freeScene)(mjvScene*);
    void (*mjv_updateScene)(const mjModel*, mjData*, const mjvOption*, const mjvPerturb*, mjvCamera*, int, mjvScene*);

    void (*mjr_defaultContext)(mjrContext*);
    void (*mjr_makeContext)(const mjModel*, mjrContext*, int);
    void (*mjr_freeContext)(mjrContext*);
    void (*mjr_setBuffer)(int, mjrContext*);
    void (*mjr_render)(mjrRect, mjvScene*, const mjrContext*);
    void (*mjr_readPixels)(unsigned char*, float*, mjrRect, const mjrContext*);
} MjApi;

static MjApi g_api = {0};

int hj_mj_init_library(const char* dll_path) {
    if (g_api.lib != NULL) return 1;
#ifdef _WIN32
    g_api.lib = LoadLibraryA(dll_path);
#else
    g_api.lib = dlopen(dll_path, RTLD_NOW);
#endif
    if (!g_api.lib) return 0;

#define LOAD(fn) do { *(void**)(&g_api.fn) = (void*)HJ_SYM(g_api.lib, #fn); if (!g_api.fn) return 0; } while (0)
    LOAD(mj_loadXML);
    LOAD(mj_makeData);
    LOAD(mj_deleteModel);
    LOAD(mj_deleteData);
    LOAD(mj_forward);
    LOAD(mj_name2id);
    LOAD(mj_id2name);
    LOAD(mj_geomDistance);
    LOAD(mjv_defaultCamera);
    LOAD(mjv_defaultOption);
    LOAD(mjv_defaultScene);
    LOAD(mjv_makeScene);
    LOAD(mjv_freeScene);
    LOAD(mjv_updateScene);
    LOAD(mjr_defaultContext);
    LOAD(mjr_makeContext);
    LOAD(mjr_freeContext);
    LOAD(mjr_setBuffer);
    LOAD(mjr_render);
    LOAD(mjr_readPixels);
#undef LOAD
    return 1;
}

typedef struct {
    mjModel* m;
    mjData*  d;
    mjvScene scn;
    mjvOption opt;
    mjvOption fpv_opt;
    mjvCamera cam;
    mjrContext con;
    int gl_ready;

#ifdef _WIN32
    HWND  hwnd;
    HDC   hdc;
    HGLRC hglrc;
#endif

    int drone_body_id;
    int drone_mocap_id;
    int drone_col_geom_id;
    int fpv_cam_id;
    int overview_cam_id;
    int* obs_geom_ids;
    int n_obs_geoms;

    /* Reusable scratch buffers to avoid per-frame malloc/free */
    unsigned char* scratch_rgb;
    float* scratch_depth;
    size_t scratch_cap;
} HjMjSim;

#ifdef _WIN32
static int init_hidden_wgl(HjMjSim* sim) {
    if (sim->hglrc) return 1;
    static int class_reg = 0;
    const char* cls_name = "HeavenJoHiddenGL";
    if (!class_reg) {
        WNDCLASSA wc;
        memset(&wc, 0, sizeof(wc));
        wc.style = CS_OWNDC;
        wc.lpfnWndProc = DefWindowProcA;
        wc.hInstance = GetModuleHandleA(NULL);
        wc.lpszClassName = cls_name;
        RegisterClassA(&wc);
        class_reg = 1;
    }
    sim->hwnd = CreateWindowExA(
        0, cls_name, "", WS_OVERLAPPEDWINDOW,
        0, 0, 16, 16, NULL, NULL, GetModuleHandleA(NULL), NULL
    );
    if (!sim->hwnd) return 0;
    sim->hdc = GetDC(sim->hwnd);
    if (!sim->hdc) return 0;

    PIXELFORMATDESCRIPTOR pfd;
    memset(&pfd, 0, sizeof(pfd));
    pfd.nSize = sizeof(pfd);
    pfd.nVersion = 1;
    pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
    pfd.iPixelType = PFD_TYPE_RGBA;
    pfd.cColorBits = 24;
    pfd.cAlphaBits = 8;
    pfd.cDepthBits = 24;
    pfd.cStencilBits = 8;

    int pf = ChoosePixelFormat(sim->hdc, &pfd);
    if (!pf || !SetPixelFormat(sim->hdc, pf, &pfd)) return 0;

    /* Legacy wglCreateContext ALWAYS gives a full OpenGL Compatibility Profile for MuJoCo! */
    sim->hglrc = wglCreateContext(sim->hdc);
    return sim->hglrc != NULL;
}

static void destroy_hidden_wgl(HjMjSim* sim) {
    if (sim->hglrc) {
        wglDeleteContext(sim->hglrc);
        sim->hglrc = NULL;
    }
    if (sim->hwnd && sim->hdc) {
        ReleaseDC(sim->hwnd, sim->hdc);
        sim->hdc = NULL;
    }
    if (sim->hwnd) {
        DestroyWindow(sim->hwnd);
        sim->hwnd = NULL;
    }
}
#endif

static int ensure_gl(HjMjSim* sim) {
#ifdef _WIN32
    if (!sim->hglrc) {
        if (!init_hidden_wgl(sim)) return 0;
    }
    if (!wglMakeCurrent(sim->hdc, sim->hglrc)) return 0;
#endif
    if (!sim->gl_ready) {
        g_api.mjr_makeContext(sim->m, &sim->con, mjFONTSCALE_100);
        sim->gl_ready = 1;
    }
    return 1;
}

static void ensure_scratch(HjMjSim* sim, size_t npix) {
    if (npix > sim->scratch_cap) {
        free(sim->scratch_rgb);
        free(sim->scratch_depth);
        sim->scratch_rgb = (unsigned char*)malloc(npix * 3);
        sim->scratch_depth = (float*)malloc(npix * sizeof(float));
        sim->scratch_cap = npix;
    }
}

HjMjSim* hj_mj_load_file(const char* xml_path, char* err_buf, int err_len) {
    if (!g_api.lib) {
        if (err_buf && err_len > 0) snprintf(err_buf, err_len, "MuJoCo library not initialized");
        return NULL;
    }
    mjModel* m = g_api.mj_loadXML(xml_path, NULL, err_buf, err_len);
    if (!m) return NULL;
    /* Guarantee crisp native HiDPI offscreen rendering + 4x MSAA + high-res shadows */
    if (m->vis.global.offwidth < 2560) m->vis.global.offwidth = 2560;
    if (m->vis.global.offheight < 1600) m->vis.global.offheight = 1600;
    if (m->vis.quality.offsamples < 4) m->vis.quality.offsamples = 4;
    if (m->vis.quality.shadowsize < 2048) m->vis.quality.shadowsize = 2048;

    mjData* d = g_api.mj_makeData(m);
    if (!d) {
        g_api.mj_deleteModel(m);
        return NULL;
    }
    g_api.mj_forward(m, d);

    HjMjSim* sim = (HjMjSim*)calloc(1, sizeof(HjMjSim));
    sim->m = m;
    sim->d = d;
    g_api.mjv_defaultScene(&sim->scn);
    g_api.mjv_defaultOption(&sim->opt);
    g_api.mjv_defaultOption(&sim->fpv_opt);
    g_api.mjv_defaultCamera(&sim->cam);
    g_api.mjr_defaultContext(&sim->con);
    g_api.mjv_makeScene(m, &sim->scn, 2000);

    sim->opt.geomgroup[1] = 0;
    sim->opt.geomgroup[3] = 0;
    sim->fpv_opt.geomgroup[1] = 1;
    sim->fpv_opt.geomgroup[3] = 0;

    sim->drone_body_id = g_api.mj_name2id(m, mjOBJ_BODY, "drone");
    sim->drone_mocap_id = (sim->drone_body_id >= 0) ? m->body_mocapid[sim->drone_body_id] : -1;
    sim->drone_col_geom_id = g_api.mj_name2id(m, mjOBJ_GEOM, "drone_col_sphere");
    if (sim->drone_col_geom_id < 0 && sim->drone_body_id >= 0) {
        for (int g = 0; g < m->ngeom; g++) {
            if (m->geom_bodyid[g] == sim->drone_body_id && m->geom_contype[g] != 0) {
                sim->drone_col_geom_id = g;
                break;
            }
        }
    }
    sim->fpv_cam_id = g_api.mj_name2id(m, mjOBJ_CAMERA, "fpv_cam");
    sim->overview_cam_id = g_api.mj_name2id(m, mjOBJ_CAMERA, "overview_cam");

    sim->obs_geom_ids = (int*)malloc((size_t)(m->ngeom + 1) * sizeof(int));
    sim->n_obs_geoms = 0;
    for (int g = 0; g < m->ngeom; g++) {
        if (m->geom_bodyid[g] == sim->drone_body_id) continue;
        if (m->geom_contype[g] == 0 && m->geom_conaffinity[g] == 0) continue;
        sim->obs_geom_ids[sim->n_obs_geoms++] = g;
    }
    return sim;
}

void hj_mj_free_gl(HjMjSim* sim) {
    if (!sim) return;
#ifdef _WIN32
    HDC prev_dc = wglGetCurrentDC();
    HGLRC prev_rc = wglGetCurrentContext();
    if (sim->gl_ready && sim->hdc && sim->hglrc) {
        wglMakeCurrent(sim->hdc, sim->hglrc);
        g_api.mjr_freeContext(&sim->con);
        g_api.mjr_defaultContext(&sim->con);
        sim->gl_ready = 0;
    }
    wglMakeCurrent(prev_dc, prev_rc);
    destroy_hidden_wgl(sim);
#else
    if (sim->gl_ready) {
        g_api.mjr_freeContext(&sim->con);
        g_api.mjr_defaultContext(&sim->con);
        sim->gl_ready = 0;
    }
#endif
}

void hj_mj_free(HjMjSim* sim) {
    if (!sim) return;
    hj_mj_free_gl(sim);
    g_api.mjv_freeScene(&sim->scn);
    if (sim->obs_geom_ids) free(sim->obs_geom_ids);
    if (sim->scratch_rgb) free(sim->scratch_rgb);
    if (sim->scratch_depth) free(sim->scratch_depth);
    if (sim->d) g_api.mj_deleteData(sim->d);
    if (sim->m) g_api.mj_deleteModel(sim->m);
    free(sim);
}

void hj_mj_sync_pose(HjMjSim* sim, const double pos_mj[3], const double quat_mj[4]) {
    if (!sim || sim->drone_mocap_id < 0) return;
    int mid = sim->drone_mocap_id;
    sim->d->mocap_pos[3 * mid + 0] = pos_mj[0];
    sim->d->mocap_pos[3 * mid + 1] = pos_mj[1];
    sim->d->mocap_pos[3 * mid + 2] = pos_mj[2];
    sim->d->mocap_quat[4 * mid + 0] = quat_mj[0];
    sim->d->mocap_quat[4 * mid + 1] = quat_mj[1];
    sim->d->mocap_quat[4 * mid + 2] = quat_mj[2];
    sim->d->mocap_quat[4 * mid + 3] = quat_mj[3];
    g_api.mj_forward(sim->m, sim->d);
}

int hj_mj_get_collision(
    HjMjSim* sim,
    int ignore_floor,
    double out_normal_mj[3],
    double* out_pen_m,
    char* out_name,
    int out_name_len
) {
    if (!sim || sim->drone_col_geom_id < 0) return 0;
    double deepest = 0.0;
    int hit = 0;
    mjtNum best_n[3] = {-1.0, 0.0, 0.0};
    const char* best_name = "";

    for (int i = 0; i < sim->n_obs_geoms; i++) {
        int gid = sim->obs_geom_ids[i];
        const char* nm = g_api.mj_id2name(sim->m, mjOBJ_GEOM, gid);
        if (ignore_floor && nm && strcmp(nm, "floor") == 0) continue;
        mjtNum fromto[6] = {0};
        mjtNum dist = g_api.mj_geomDistance(sim->m, sim->d, sim->drone_col_geom_id, gid, 0.05, fromto);
        if (dist < 0.0) {
            double pen = -dist;
            if (!hit || pen > deepest) {
                hit = 1;
                deepest = pen;
                double nx = fromto[3] - fromto[0];
                double ny = fromto[4] - fromto[1];
                double nz = fromto[5] - fromto[2];
                double len = sqrt(nx * nx + ny * ny + nz * nz);
                if (len > 1e-9) {
                    best_n[0] = nx / len;
                    best_n[1] = ny / len;
                    best_n[2] = nz / len;
                }
                best_name = nm ? nm : "obstacle";
            }
        }
    }
    if (hit) {
        out_normal_mj[0] = best_n[0];
        out_normal_mj[1] = best_n[1];
        out_normal_mj[2] = best_n[2];
        *out_pen_m = deepest;
        if (out_name && out_name_len > 0) snprintf(out_name, out_name_len, "%s", best_name);
    }
    return hit;
}

void hj_mj_get_offscreen_max(HjMjSim* sim, int* out_w, int* out_h) {
    if (!sim) {
        if (out_w) *out_w = 1280;
        if (out_h) *out_h = 960;
        return;
    }
    int w = sim->gl_ready ? sim->con.offWidth : sim->m->vis.global.offwidth;
    int h = sim->gl_ready ? sim->con.offHeight : sim->m->vis.global.offheight;
    if (out_w) *out_w = w > 0 ? w : 1280;
    if (out_h) *out_h = h > 0 ? h : 960;
}

/*
 * Renders 3D viewport to top-down RGB888 buffer using dedicated WGL Compatibility GL context.
 * Completely preserves caller's active OpenGL context (safe with eframe/egui Core Profile!).
 */
int hj_mj_render_rgb_offscreen(
    HjMjSim* sim,
    int width,
    int height,
    int cam_mode,
    const double lookat[3],
    double dist,
    double az_deg,
    double el_deg,
    int show_collision,
    unsigned char* out_rgb_topdown
) {
    if (!sim || width <= 0 || height <= 0 || !out_rgb_topdown) return 0;

#ifdef _WIN32
    HDC prev_dc = wglGetCurrentDC();
    HGLRC prev_rc = wglGetCurrentContext();
#endif
    if (!ensure_gl(sim)) {
#ifdef _WIN32
        wglMakeCurrent(prev_dc, prev_rc);
#endif
        return 0;
    }

    if (width > sim->con.offWidth) width = sim->con.offWidth;
    if (height > sim->con.offHeight) height = sim->con.offHeight;

    g_api.mjv_defaultCamera(&sim->cam);
    const mjvOption* opt = &sim->opt;
    sim->opt.geomgroup[3] = show_collision ? 1 : 0;

    if (cam_mode == 1 && sim->overview_cam_id >= 0) {
        sim->cam.type = mjCAMERA_FIXED;
        sim->cam.fixedcamid = sim->overview_cam_id;
        sim->opt.geomgroup[1] = 0;
    } else if (cam_mode == 2 && sim->fpv_cam_id >= 0) {
        sim->cam.type = mjCAMERA_FIXED;
        sim->cam.fixedcamid = sim->fpv_cam_id;
        opt = &sim->fpv_opt;
    } else {
        sim->cam.type = mjCAMERA_FREE;
        sim->cam.lookat[0] = lookat[0];
        sim->cam.lookat[1] = lookat[1];
        sim->cam.lookat[2] = lookat[2];
        sim->cam.distance = dist;
        sim->cam.azimuth = az_deg;
        sim->cam.elevation = el_deg;
        sim->opt.geomgroup[1] = 0;
    }

    g_api.mjv_updateScene(sim->m, sim->d, opt, NULL, &sim->cam, mjCAT_ALL, &sim->scn);
    mjrRect rect = {0, 0, width, height};
    g_api.mjr_setBuffer(mjFB_OFFSCREEN, &sim->con);
    g_api.mjr_render(rect, &sim->scn, &sim->con);

    ensure_scratch(sim, (size_t)width * (size_t)height);
    g_api.mjr_readPixels(sim->scratch_rgb, NULL, rect, &sim->con);

    /* Flip rows bottom-up -> top-down */
    size_t row_bytes = (size_t)width * 3;
    for (int y = 0; y < height; y++) {
        memcpy(out_rgb_topdown + (size_t)y * row_bytes, sim->scratch_rgb + (size_t)(height - 1 - y) * row_bytes, row_bytes);
    }

#ifdef _WIN32
    wglMakeCurrent(prev_dc, prev_rc);
#endif
    return 1;
}

int hj_mj_render_fpv_offscreen(
    HjMjSim* sim,
    int width,
    int height,
    unsigned char* out_rgb_topdown,
    float* out_depth_m_topdown,
    float max_depth_m
) {
    if (!sim || sim->fpv_cam_id < 0 || width <= 0 || height <= 0) return 0;

#ifdef _WIN32
    HDC prev_dc = wglGetCurrentDC();
    HGLRC prev_rc = wglGetCurrentContext();
#endif
    if (!ensure_gl(sim)) {
#ifdef _WIN32
        wglMakeCurrent(prev_dc, prev_rc);
#endif
        return 0;
    }

    if (width > sim->con.offWidth) width = sim->con.offWidth;
    if (height > sim->con.offHeight) height = sim->con.offHeight;

    mjvCamera fcam;
    g_api.mjv_defaultCamera(&fcam);
    fcam.type = mjCAMERA_FIXED;
    fcam.fixedcamid = sim->fpv_cam_id;

    g_api.mjv_updateScene(sim->m, sim->d, &sim->fpv_opt, NULL, &fcam, mjCAT_ALL, &sim->scn);
    mjrRect rect = {0, 0, width, height};
    g_api.mjr_setBuffer(mjFB_OFFSCREEN, &sim->con);
    g_api.mjr_render(rect, &sim->scn, &sim->con);

    ensure_scratch(sim, (size_t)width * (size_t)height);
    g_api.mjr_readPixels(sim->scratch_rgb, sim->scratch_depth, rect, &sim->con);

    float extent = (float)sim->m->stat.extent;
    float znear = sim->m->vis.map.znear * extent;
    float zfar  = sim->m->vis.map.zfar  * extent;
    float k = 1.0f - znear / zfar;

    size_t row_bytes = (size_t)width * 3;
    for (int y = 0; y < height; y++) {
        int src_y = height - 1 - y;
        memcpy(out_rgb_topdown + (size_t)y * row_bytes, sim->scratch_rgb + (size_t)src_y * row_bytes, row_bytes);
        for (int x = 0; x < width; x++) {
            float z = sim->scratch_depth[(size_t)src_y * width + x];
            float denom = 1.0f - z * k;
            float dm = (denom > 1e-6f) ? (znear / denom) : max_depth_m;
            if (dm < 0.0f) dm = 0.0f;
            if (dm > max_depth_m) dm = max_depth_m;
            out_depth_m_topdown[(size_t)y * width + x] = dm;
        }
    }

#ifdef _WIN32
    wglMakeCurrent(prev_dc, prev_rc);
#endif
    return 1;
}
