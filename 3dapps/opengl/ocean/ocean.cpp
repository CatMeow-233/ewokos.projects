/*
 * ocean.cpp -- GPU-accelerated procedural ocean demo (EGL + GLES2).
 *
 * A faithful port of the reference web effect "Very fast procedural ocean"
 * (shadertoy.com/view/MdXyzX by Justin Hawkins / scrawk): an infinite animated
 * sea traced through a low, slowly orbiting pinhole camera, shaded with a
 * fresnel sky reflection, a depth-tinted water body, a sun glint and a ^0.75
 * tonemap.  The algorithm and every tuning constant live in ocean_glsl.h.
 *
 * Structure mirrors apps/waterdrop: a single 6-vertex NDC quad drawn per frame
 * with a procedural fragment shader.  On raspi5 / raspix (PGL_G3D) the engine
 * transparently compiles that shader to a VideoCore VII compute kernel and
 * dispatches it on the GPU through the fullscreen-quad route (a passthrough VS
 * with no uMVP + an FS reading gl_FragCoord is recognised as a fullscreen
 * effect).  glGpuActiveEWOK() reports which path is live for the on-screen HUD.
 * This app deliberately does NOT call glForceCpuEWOK() -- it wants the GPU
 * target adopted and the ocean scene kept on the GPU.
 *
 * The HUD is a Dear ImGui window (same 16px TTF font, titled auto-resize panel,
 * FPS + colour-coded Renderer as waterdrop / glmatrix).  ImGui rasterizes
 * through a GPU-eligible texcol program whose kernel implements imgui's
 * SRC_ALPHA-over blend and LOADs the fb the fullscreen-compute scene already
 * wrote, so scene and HUD composite in one frame entirely on the GPU.  An
 * earlier revision forced the HUD onto the CPU interpreter via
 * glForceCpuRasterEWOK() on the (now obsolete) belief that the two dispatches
 * could not share a frame; that fallback cost ~33% fps and has been removed.
 */
#include <EGL/egl.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>       /* glGpuActiveEWOK, glForceCpuRasterEWOK */

#include "imgui/imgui.h"                      /* Dear ImGui HUD */
#include "imgui/backends/imgui_impl_gles2.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

#include <unistd.h>
#include <ewoksys/proc.h>
#include <ewoksys/keydef.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/timer.h>
#include <x/x.h>
#include <x/xwin.h>
#include <graph/graph.h>

#include "ocean_glsl.h"

#ifdef PGL_G3D
/* pglcompiler knob: compute workgroup shape for the GPU path (A/B tuning).
 * Must be set before the first glLinkProgram, which triggers the on-device
 * compile.  Belongs to the mesa compiler merged into libGLESv2. */
extern "C" void pglc_compile_set_cs_local_size(unsigned x, unsigned y);
/* Engine knob: render the fullscreen faithful compute at 1/N resolution and
 * upscale to the window (same lever wave ships).  The ocean trace is ALU-bound
 * on V3D CSD (~4 FPS at native fullscreen), and the kernel cost scales with
 * the pixel count, so N=2 cuts the shaded pixels 4x for a matching FPS gain
 * at slightly softer sharpness.  The shader math is unchanged (the engine
 * patches iResolution and pglc_cs_stride to the reduced geometry).  No effect
 * on the CPU interpreter path (virt / GPU-decline), which is not a compute
 * draw. */
extern "C" void pgl_g3d_set_render_scale(int scale);
#endif

/* Window dimensions (can be resized). */
static int win_width  = 800;
static int win_height = 600;
#ifdef PGL_G3D
static int g_scale = 1;   /* faithful-compute render-scale denominator; argv "scaleN"
                             (N=1..9) overrides, 1 = native full-res */
#endif

static EGLDisplay egl_dpy = EGL_NO_DISPLAY;
static EGLSurface egl_surf = EGL_NO_SURFACE;
static EGLContext egl_ctx = EGL_NO_CONTEXT;

static GLuint quad_vbo = 0;
static GLuint prog = 0;
static GLint  loc_time = -1;
static GLint  loc_res = -1;

static uint32_t start_time = 0;
static float    iGlobalTime = 0.0f;

/* FPS counter. */
static int fps = 0;
static int frame_count = 0;
static uint32_t last_tic = 0;
/* Diagnostic: argv "nohud" skips the ImGui overlay entirely (no init, no
 * per-frame build/render), so the fullscreen scene can be A/B-measured with
 * and without the CPU-interpreter HUD on the same NOCACHE fb. */
static int g_nohud = 0;
static int g_fpslog = 0;   /* argv "fpslog": also print the 1s FPS roll to stdout
                              (for headless A/B tuning over ssh; silent by default) */
static int g_check = 0;    /* argv "check": freeze iGlobalTime and print a hash of
                              the scene (before the HUD) every CHECK_EVERY frames */
#define CHECK_TIME  10.0f
#define CHECK_EVERY 30
#define CHECK_COLS  16
#define CHECK_ROWS  9

/* Whole-frame FNV-1a over RGB, plus one row of a CHECK_COLS x CHECK_ROWS sample
 * grid per report (GL coordinates, sample (i,j) at ((2i+1)w/2C, (2j+1)h/2R)):
 * the hash compares two builds on the same board, the samples compare the
 * board against the host reference renderer. */
static void check_frame(void)
{
    static int frames = 0, reports = 0;
    static unsigned char* row = NULL;
    static unsigned char samples[CHECK_ROWS][CHECK_COLS][3];
    if (frames++ % CHECK_EVERY != 0)
        return;
    if (row == NULL)
        row = (unsigned char*)malloc((size_t)win_width * 4);
    if (row == NULL)
        return;
    uint32_t hash = 2166136261u;
    for (int y = 0; y < win_height; y++) {
        glReadPixels(0, y, win_width, 1, GL_RGBA, GL_UNSIGNED_BYTE, row);
        for (int x = 0; x < win_width; x++) {
            hash = (hash ^ row[x * 4 + 0]) * 16777619u;
            hash = (hash ^ row[x * 4 + 1]) * 16777619u;
            hash = (hash ^ row[x * 4 + 2]) * 16777619u;
        }
        for (int j = 0; j < CHECK_ROWS; j++) {
            if (y != (2 * j + 1) * win_height / (2 * CHECK_ROWS))
                continue;
            for (int i = 0; i < CHECK_COLS; i++)
                memcpy(samples[j][i],
                       row + (size_t)((2 * i + 1) * win_width / (2 * CHECK_COLS)) * 4, 3);
        }
    }
    int j = reports++ % CHECK_ROWS;
    char line[CHECK_COLS * 7 + 1];
    for (int i = 0; i < CHECK_COLS; i++)
        snprintf(line + i * 7, 8, " %02x%02x%02x", samples[j][i][0],
                 samples[j][i][1], samples[j][i][2]);
    printf("ocean: check %dx%d hash=%08x row%d:%s\n", win_width, win_height,
           (unsigned)hash, j, line);
}
/* argv "fpsfile:<path>": write the 1s FPS roll to a file.  The ssh exec channel
 * does not forward stdout, so on-device A/B reads the roll back from the file
 * (same convention as apps/teapot's argv[1]). */
static const char* g_fpsfile = NULL;

static void update_fps(void)
{
    uint32_t low;
    kernel_tic32(NULL, NULL, &low);
    if (last_tic == 0 || (low - last_tic) >= 1000000) {
        last_tic = low;
        fps = frame_count;
        frame_count = 0;
        if (g_fpslog && fps > 0)
            printf("ocean: fps=%d\n", fps);
        if (g_fpsfile) {
            FILE* fp = fopen(g_fpsfile, "w");
            if (fp) { fprintf(fp, "%d\n", fps); fclose(fp); }
        }
    }
    frame_count++;
}

static GLuint compile_shader(GLenum type, const char* src)
{
    GLuint sh = glCreateShader(type);
    GLint ok = 0;
    if (sh == 0) return 0;
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetShaderInfoLog(sh, sizeof(log), NULL, log);
        printf("ocean: shader compile failed: %s\n", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static GLuint link_prog(const char* vs_src, const char* fs_src)
{
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    GLuint p = glCreateProgram();
    GLint ok = 0;
    glAttachShader(p, vs);
    glAttachShader(p, fs);
    glBindAttribLocation(p, 0, "aPosition");
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        printf("ocean: program link failed: %s\n", log);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return p;
}

static void init_quad(void)
{
    /* Fullscreen NDC quad as two triangles (GL_TRIANGLES, 6 verts), matching
     * the fixed corners the engine's fullscreen GPU route dispatches. */
    static const float quad[] = {
        -1.0f, -1.0f, 0.0f,
         1.0f, -1.0f, 0.0f,
         1.0f,  1.0f, 0.0f,
        -1.0f, -1.0f, 0.0f,
         1.0f,  1.0f, 0.0f,
        -1.0f,  1.0f, 0.0f
    };
    glGenBuffers(1, &quad_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
}

static void init_shaders(void)
{
    prog = link_prog(ocean_vs_glsl, ocean_fs.c_str());
    loc_time = glGetUniformLocation(prog, "iGlobalTime");
    loc_res  = glGetUniformLocation(prog, "iResolution");
}

/* ------------------------------------------------------------------
 * Dear ImGui HUD: a stats window drawn on top of the ocean scene.
 * ImGui is C++ and renders through the GLES2 backend; its texcol
 * program blends on the GPU over the fb the fullscreen scene wrote.
 * Interaction mirrors vkmatrix: a clean tap outside the HUD toggles it,
 * the Exit button quits (deferred to loop()), ESC quits immediately.
 * ------------------------------------------------------------------ */
/* Dear ImGui input state, latched by on_event */
static int  mouse_x = 0, mouse_y = 0;
static bool mouse_buttons[3] = { false, false, false };
/* overlay visibility: a clean tap outside the HUD window toggles it */
static bool g_show_ui = true;
/* deferred quit: the Exit button runs inside the repaint callback (which holds
 * the server painting lock), so it must NOT call xwin_close there or it
 * deadlocks.  It sets this flag; loop() performs the close in main-loop context. */
static bool g_quit = false;

static void init_imgui(void)
{
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = NULL;                                 /* no imgui.ini    */
    io.DisplaySize = ImVec2((float)win_width, (float)win_height);
    ImGui::StyleColorsDark();
    ImGui_ImplGLES2_Init();
    io.Fonts->AddFontFromFileTTF("/usr/system/fonts/system.ttf", 16.0f);
}

/* Build one ImGui frame: lay out the stats window.  `gpu` is the
 * route the ocean program used this frame, queried while it was bound. */
static void process_imgui_frame(int gpu)
{
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2((float)win_width, (float)win_height);
    /* ImGui >= 1.87 ignores the legacy io.MousePos / io.MouseDown[] fields;
     * the backend must queue events, otherwise no widget is ever clickable
     * and io.WantCaptureMouse stays false. */
    io.AddMousePosEvent((float)mouse_x, (float)mouse_y);
    io.AddMouseButtonEvent(0, mouse_buttons[0]);
    io.AddMouseButtonEvent(1, mouse_buttons[1]);
    io.AddMouseButtonEvent(2, mouse_buttons[2]);

    ImGui_ImplGLES2_NewFrame();
    ImGui::NewFrame();

    if (g_show_ui) {
        ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(0.55f);
        ImGui::Begin("Ocean", NULL,
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Text("FPS: %d", fps);
#ifdef PGL_G3D
        if (gpu && g_scale > 1)
            ImGui::Text("Scale: 1/%d res", g_scale);
#endif
        ImGui::TextColored(gpu ? ImVec4(0.40f, 1.00f, 0.55f, 1.0f)
                               : ImVec4(1.00f, 0.70f, 0.30f, 1.0f),
                           "Renderer: %s", gpu ? "GPU" : "CPU");
        if (ImGui::Button("Exit"))
            g_quit = true;   /* closed by loop(), not here (repaint holds lock) */
        ImGui::SameLine();
        ImGui::TextUnformatted("(click outside to hide)");
        ImGui::End();
    }
}

static int init_egl(xwin_t* xwin)
{
    EGLint major, minor, ncfg = 0;
    EGLint cfg_attr[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_SURFACE_TYPE, EGL_WINDOW_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_DEPTH_SIZE, 16,
        EGL_NONE
    };
    EGLint ctx_attr[] = { EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE };
    EGLConfig cfg = NULL;

    egl_dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if (egl_dpy == EGL_NO_DISPLAY) return 0;
    if (!eglInitialize(egl_dpy, &major, &minor)) return 0;
    if (!eglChooseConfig(egl_dpy, cfg_attr, &cfg, 1, &ncfg) || ncfg < 1) return 0;
    egl_ctx = eglCreateContext(egl_dpy, cfg, EGL_NO_CONTEXT, ctx_attr);
    if (egl_ctx == EGL_NO_CONTEXT) return 0;
    egl_surf = eglCreateWindowSurface(egl_dpy, cfg, (EGLNativeWindowType)xwin, NULL);
    if (egl_surf == EGL_NO_SURFACE) return 0;
    if (!eglMakeCurrent(egl_dpy, egl_surf, egl_surf, egl_ctx)) return 0;
    return 1;
}

static void render_frame(void)
{
    EGLint w = 0, h = 0;
    /* Query the render size (stride-aligned on qcom8gen3, == window elsewhere) so
     * glViewport / iResolution / DisplaySize match the engine back buffer. */
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_WIDTH_EWOK, &w);
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_HEIGHT_EWOK, &h);
    if (w > 0 && h > 0 && (w != win_width || h != win_height)) {
        win_width = w; win_height = h;
    }
    if (win_width <= 0) win_width = 1;
    if (win_height <= 0) win_height = 1;

    uint32_t now = kernel_tic_ms(0);
    iGlobalTime = g_check ? CHECK_TIME : (now - start_time) / 1000.0f;

    /* No glClear: the quad below writes every pixel, and clearing a GPU render
     * target is a full-frame CPU fill of uncached memory. */
    glViewport(0, 0, win_width, win_height);

    /* Re-bind the scene program every frame: the engine's GPU bridge and the
     * HUD overlay each touch GL_CURRENT_PROGRAM, so an explicit bind keeps the
     * quad on the ocean shader. */
    glUseProgram(prog);
    if (loc_time >= 0) glUniform1f(loc_time, iGlobalTime);
    if (loc_res >= 0)
        glUniform3f(loc_res, (float)win_width, (float)win_height, 1.0f);

    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisableVertexAttribArray(0);
    if (g_check)
        check_frame();

    /* Overlay the FPS / Renderer readout as a Dear ImGui window.  Query the
     * route while the ocean program is still bound (the engine reports the
     * currently-bound program and ImGui binds its own next).  ImGui's texcol
     * draw blends on the GPU over the fb the fullscreen scene wrote, so the
     * overlay composites in the same frame on every PGL_G3D target. */
    if (!g_nohud) {
        int gpu = glGpuActiveEWOK();
        process_imgui_frame(gpu);
        ImGui::Render();
        ImGui_ImplGLES2_RenderDrawData(ImGui::GetDrawData());
    }

    eglSwapBuffers(egl_dpy, egl_surf);
    update_fps();
}

static void on_event(xwin_t* xwin, xevent_t* ev)
{
    /* vkmatrix-style interaction: ESC quits; a clean tap (CLICK, not a drag)
     * outside the HUD toggles the overlay; mouse state is forwarded to ImGui
     * so the Exit button is clickable.  When hidden, WantCaptureMouse is
     * false everywhere so the next tap brings the HUD back. */
    if (ev->type == XEVT_IM) {
        if (ev->value.im.value == 27 && ev->state == XIM_STATE_PRESS)
            xwin_close(xwin);
    }
    else if (ev->type == XEVT_MOUSE) {
        gpos_t pos = xwin_get_inside_pos(xwin, ev->value.mouse.x, ev->value.mouse.y);
        int32_t state  = ev->state;
        int32_t button = ev->value.mouse.button;
        bool down = (state == MOUSE_STATE_DOWN || state == MOUSE_STATE_DRAG);

        mouse_x = pos.x;
        mouse_y = pos.y;
        if (button == MOUSE_BUTTON_LEFT) {
            mouse_buttons[0] = down;
            if (state == MOUSE_STATE_CLICK && !ImGui::GetIO().WantCaptureMouse)
                g_show_ui = !g_show_ui;
        }
        else if (button == MOUSE_BUTTON_RIGHT)
            mouse_buttons[1] = down;
        else if (button == MOUSE_BUTTON_MID)
            mouse_buttons[2] = down;
    }
}

static void loop(void* p)
{
    /* deferred Exit-button close: safe here (main-loop context, no paint lock) */
    if (g_quit) {
        xwin_close((xwin_t*)p);
        return;
    }
    render_frame();
    usleep(1000);
}

int main(int argc, char** argv)
{
    /* argv: optional "WxH" sets the compute workgroup shape (GPU build, A/B
     * tuning), optional "scaleN" sets the faithful-compute render-scale
     * denominator, optional "fpslog" echoes the 1s FPS roll to stdout,
     * optional "check" freezes time and prints frame hashes.  The
     * ocean ships a single effect (the 2/3/5 tuning); there is no tier
     * selection. */
    for (int ai = 1; ai < argc && argv[ai]; ai++) {
        unsigned lx = 0, ly = 0;
        if (strcmp(argv[ai], "fpslog") == 0) {
            g_fpslog = 1;
            continue;
        }
        if (strcmp(argv[ai], "check") == 0) {
            g_check = 1;
            continue;
        }
        if (strcmp(argv[ai], "nohud") == 0) {
            g_nohud = 1;
            continue;
        }
        if (strncmp(argv[ai], "fpsfile:", 8) == 0 && argv[ai][8]) {
            g_fpsfile = argv[ai] + 8;
            continue;
        }
#ifdef PGL_G3D
        if (strncmp(argv[ai], "scale", 5) == 0 &&
            argv[ai][5] >= '1' && argv[ai][5] <= '9' && argv[ai][6] == '\0') {
            g_scale = argv[ai][5] - '0';
        } else
#endif
        if (sscanf(argv[ai], "%ux%u", &lx, &ly) == 2 && lx > 0 && ly > 0) {
#ifdef PGL_G3D
            pglc_compile_set_cs_local_size(lx, ly);
#endif
        }
    }
#ifdef PGL_G3D
    /* Apply the (possibly argv-overridden) scale unconditionally so the
     * default takes effect on a bare launch, not only when "scaleN" is
     * passed.  Set before the first frame; inert on the CPU interpreter
     * path. */
    pgl_g3d_set_render_scale(g_scale);
#endif

    x_t x;
    x_init(&x, NULL);
    x.on_loop = loop;

    xwin_t* xwin = xwin_open(&x, -1, 32, 32, win_width, win_height,
                             "Ocean", XWIN_STYLE_NORMAL);
    if (!xwin) {
        printf("Failed to open window\n");
        return 1;
    }
    xwin_set_alpha(xwin, false);
    xwin->on_event = on_event;

    /* Fullscreen BEFORE the EGL surface is created (same ordering constraint as
     * waterdrop / glmatrix): xwin_fullscreen() is synchronous, so on return the
     * window graph already carries the full display size and
     * eglCreateWindowSurface hands gles_engine_init those dimensions, letting
     * pgl_g3d_init allocate the fb/z shm pair once at full size.
     * Fullscreening AFTER EGL would instead route through egl_on_resize ->
     * pglResizeFramebuffer -> pgl_g3d_resize's grow branch, which frees the
     * small runs then asks the shm pool for a large pair in one shot; on
     * fragmentation that fails, the GPU latches off (_pgl_gpu_off=1) and the
     * session falls back to the CPU interpreter with no recovery.
     * win_width/win_height stay as the fallback should a WM reject MAX. */
    xwin_fullscreen(xwin);

    if (!init_egl(xwin)) {
        printf("Failed to initialize EGL\n");
        return 1;
    }

    init_quad();
    init_shaders();

    /* The ImGui HUD composites on the GPU: its texcol program implements
     * imgui's SRC_ALPHA-over equation and LOADs (does not clear) the fb the
     * fullscreen-compute scene already wrote, so scene + HUD share one frame
     * on the GPU.  The old glForceCpuRasterEWOK() CPU-interpreter fallback is
     * gone -- it cost ~33% fps at 2560x1600 for no compositing benefit. */
    if (!g_nohud)
        init_imgui();

    start_time = kernel_tic_ms(0);

    xwin_set_visible(xwin, true);
    x_run(&x, xwin);

    if (!g_nohud) {
        ImGui_ImplGLES2_Shutdown();
        ImGui::DestroyContext();
    }

    xwin_destroy(xwin);
    eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (egl_surf != EGL_NO_SURFACE) eglDestroySurface(egl_dpy, egl_surf);
    if (egl_ctx != EGL_NO_CONTEXT) eglDestroyContext(egl_dpy, egl_ctx);
    eglTerminate(egl_dpy);
    return 0;
}
