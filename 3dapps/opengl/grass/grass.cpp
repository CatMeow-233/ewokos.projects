/*
 * grass.cpp -- GPU-accelerated wind-blown grass field demo (EGL + GLES2).
 *
 * A faithful re-implementation of the ShaderToy effect "Windyplains" by kuvkar
 * (https://www.shadertoy.com/view/ltXXRM): a first-person walk along a worn
 * dirt path through a swaying grass field rendered from a height map, under
 * scrolling fbm clouds that cast moving shadows, with distance fog, a bright
 * horizon and a sun halo.  Mouse movement looks around; ESC quits.
 *
 * The reference is a single-pass effect, so it maps directly onto the engine's
 * fullscreen fragment-shader route: a single 6-vertex NDC quad drawn per frame
 * with the procedural fragment shader in grass_glsl.h.  It samples the
 * reference's own two noise images (bundled under res/): "Gray Noise Small"
 * (64x64) drives the grass height field and the fbm clouds, "RGBA Noise Medium"
 * (256x256) drives the straw tint and large colour patches.  iChannelN follows
 * the shadertoy convention -- iChannel0 samples texture unit 0, iChannel2
 * samples texture unit 2 -- which is also the unit the engine maps to the V3D
 * TMU slot on the GPU route.
 *
 * On raspi5 (PGL_G3D) the engine transparently compiles the shader to a
 * VideoCore VII compute kernel and dispatches it through the fullscreen-quad
 * route (a passthrough VS with no uMVP + an FS reading gl_FragCoord is
 * recognised as a fullscreen effect).  glGpuActiveEWOK() reports which path is
 * live for the on-screen HUD.  This app deliberately does NOT call
 * glForceCpuEWOK() -- it wants the scene kept on the GPU.
 *
 * The HUD is a Dear ImGui window (same 16px TTF font, titled auto-resize panel,
 * FPS + colour-coded Renderer as waterdrop).  ImGui rasterizes through a
 * GPU-eligible texcol program whose kernel implements imgui's SRC_ALPHA-over
 * blend and LOADs the fb the fullscreen-compute scene already wrote, so scene
 * and HUD composite in one frame entirely on the GPU.  An earlier revision
 * forced the HUD onto the CPU interpreter via glForceCpuRasterEWOK() on the
 * (now obsolete) belief that the two dispatches could not share a frame.
 */
#include <EGL/egl.h>
#include "glcommon/gltools.h"   /* GLES2/gl2.h + gl2ext.h + load_texture2D */

#include "imgui/imgui.h"                      /* Dear ImGui HUD (as waterdrop) */
#include "imgui/backends/imgui_impl_gles2.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <string>

#include <unistd.h>
#include <ewoksys/proc.h>
#include <ewoksys/keydef.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/timer.h>
#include <x/x.h>
#include <x/xwin.h>
#include <graph/graph.h>

#include "grass_glsl.h"

#ifdef PGL_G3D
/* pglcompiler knob: compute workgroup shape for the GPU path (A/B tuning).
 * Must be set before the first glLinkProgram, which triggers the on-device
 * compile.  Belongs to the mesa compiler merged into libGLESv2. */
extern "C" void pglc_compile_set_cs_local_size(unsigned x, unsigned y);
#endif
#ifdef PGL_G3D_V3D
/* mesa v3d compiler debug mask (v3d_debug.h; 1<<4 = dump the QPU assembly
 * of every compiled shader to stderr): argv "qpudump", for tuning only. */
extern "C" uint32_t v3d_mesa_debug;
#endif
#ifdef PGL_G3D
/* Engine knob: render the fullscreen faithful compute at 1/N resolution and
 * upscale to the window (the lever wave/ocean/waterdrop ship).  The grass
 * raymarcher is ALU-bound on V3D CSD and its cost scales with the shaded pixel
 * count, so N=2 cuts that 4x.  The shader needs no change to stay correct:
 * every size it uses is expressed relative to iResolution, and the engine
 * patches both iResolution and pglc_cs_stride to the reduced geometry.  No
 * effect on the CPU interpreter path (virt / GPU-decline). */
extern "C" void pgl_g3d_set_render_scale(int scale);
#endif

/* Window dimensions (can be resized). */
static int win_width  = 800;
static int win_height = 600;
/* Actual window (screen) size.  win_width/win_height track the render size,
 * which on stride-aligning backends (qcom8gen3) is the window rounded up; the mouse
 * arrives in window pixels and is mapped into render space for iMouse. */
static int scr_width  = 800;
static int scr_height = 600;

/* Raymarch step budget.  The reference uses 450; with the hit polish
 * (bisect back onto the surface, near-surface exhaustion/cutoff shaded as
 * hits) 96 steps is pixel-similar to 256/450 on the host probe and halves
 * the march cost toward the 20+ fps envelope at scale2.  argv "stepsN"
 * overrides up to the faithful 450. */
static int g_steps = 96;

#ifdef PGL_G3D
#if defined(__x86_64__)
static int g_scale = 3; /* Strix Halo 4K target 60 FPS */
#else
static int g_scale = 1; /* faithful-compute render-scale denominator; argv "scaleN" overrides */
#endif
#endif

static EGLDisplay egl_dpy = EGL_NO_DISPLAY;
static EGLSurface egl_surf = EGL_NO_SURFACE;
static EGLContext egl_ctx = EGL_NO_CONTEXT;

static GLuint quad_vbo = 0;
static GLuint prog = 0;
static GLint  loc_time = -1;
static GLint  loc_res = -1;
static GLint  loc_mouse = -1;

/* The reference's two noise images (iChannel0 = unit 0, iChannel2 = unit 2). */
static GLuint tex_noise_small = 0;   /* Gray Noise Small  64x64  */
static GLuint tex_noise_med   = 0;   /* RGBA Noise Medium 256x256 */

/* Look-around pointer in ShaderToy iMouse semantics: bottom-left origin,
 * updated only while the button is held (hover must not steer).  Until the
 * first drag it sits at (0.5w, 0.7h) so m = (0, 0.2*res.y), the reference's
 * untouched default that pitches down onto the grass. */
static float g_mx = -1.0f;
static float g_my = -1.0f;

/* Dear ImGui input state, latched by on_event */
static int  mouse_x = 0, mouse_y = 0;
static bool mouse_buttons[3] = { false, false, false };
/* overlay visibility: a clean tap outside the HUD window toggles it */
static bool g_show_ui = true;
/* deferred quit: the Exit button runs inside the repaint callback (which holds
 * the server painting lock), so it must NOT call xwin_close there or it
 * deadlocks.  It sets this flag; loop() performs the close in main-loop context. */
static bool g_quit = false;

/* A real button press inside our own session gates the look-around: the
 * window manager's synthetic focus click-drag when the window maps must not
 * yank the camera off the reference's untouched default view. */
static int g_mdown = 0;

/* Relative drag: the press point and the look position it started from, so
 * a drag steers by its travel from wherever the view currently is instead
 * of snapping the camera to the absolute pointer position. */
static float g_down_x = 0.0f, g_down_y = 0.0f;
static float g_base_mx = 0.0f, g_base_my = 0.0f;

static uint32_t start_time = 0;
static float    iGlobalTime = 0.0f;

/* FPS counter. */
static int fps = 0;
static int frame_count = 0;
static uint32_t last_tic = 0;
static int g_fpslog = 0;   /* argv "fpslog": also print the 1s FPS roll to stdout */
static float g_freeze = -1.0f; /* argv "freezeN": pin iGlobalTime at N seconds so
                                  A/B timing runs render the identical frame */
static int g_dump = 0;     /* argv "dumpN": glReadPixels frame N to /tmp/grass.ppm
                              and quit (headless picture check over ssh) */
static int g_frames = 0;

/* Write the just-rendered frame (scene + HUD, before the swap) as a binary
 * PPM so it can be scp'd off the device and inspected. */
static void dump_frame(const char* path)
{
    size_t n = (size_t)win_width * (size_t)win_height;
    unsigned char* rgba = (unsigned char*)malloc(n * 4);
    if (!rgba) return;
    glReadPixels(0, 0, win_width, win_height, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    FILE* f = fopen(path, "wb");
    if (f) {
        fprintf(f, "P6\n%d %d\n255\n", win_width, win_height);
        /* glReadPixels rows are bottom-up; PPM is top-down. */
        for (int y = win_height - 1; y >= 0; y--) {
            const unsigned char* row = rgba + (size_t)y * win_width * 4;
            for (int x = 0; x < win_width; x++)
                fwrite(row + (size_t)x * 4, 1, 3, f);
        }
        fclose(f);
        printf("grass: dumped %dx%d to %s\n", win_width, win_height, path);
    }
    free(rgba);
}
/* fpslog phase accumulators (us over the current second): clear, scene
 * draw, HUD overlay, swap/present. */
static uint32_t g_ph_us[4] = { 0, 0, 0, 0 };

static uint32_t tic_us(void)
{
    uint32_t low;
    kernel_tic32(NULL, NULL, &low);
    return low;
}

static void update_fps(void)
{
    uint32_t low;
    kernel_tic32(NULL, NULL, &low);
    if (last_tic == 0 || (low - last_tic) >= 1000000) {
        last_tic = low;
        fps = frame_count;
        frame_count = 0;
        if (g_fpslog && fps > 0) {
            /* per-frame phase breakdown (us), averaged over the last second,
             * plus the surface size the compute grid was sized from (a
             * window resize changes the draw cost, so a run is only
             * comparable at the same size) */
            printf("grass: fps=%d clear=%u draw=%u hud=%u swap=%u win=%dx%d\n", fps,
                   g_ph_us[0] / fps, g_ph_us[1] / fps,
                   g_ph_us[2] / fps, g_ph_us[3] / fps, win_width, win_height);
        }
        g_ph_us[0] = g_ph_us[1] = g_ph_us[2] = g_ph_us[3] = 0;
    }
    frame_count++;
}

/* Replace every occurrence of the @@STEPS@@ token in the shader template with
 * the literal march-step budget, so the loop bound is a compile-time constant
 * in the GLSL (ES 1.00 requires literal loop bounds). */
static std::string build_grass_fs(int steps)
{
    std::string s(grass_fs_glsl_tmpl);
    const std::string token = "@@STEPS@@";
    char num[16];
    snprintf(num, sizeof(num), "%d", steps);
    size_t pos = 0;
    while ((pos = s.find(token, pos)) != std::string::npos) {
        s.replace(pos, token.length(), num);
        pos += strlen(num);
    }
    return s;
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
        printf("grass: shader compile failed: %s\n", log);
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
        printf("grass: program link failed: %s\n", log);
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

/* Load the two bundled noise images.  GL_REPEAT wrap is required for the
 * engine's GPU tiled-texture slot; LINEAR filtering is carried through to the
 * on-device compiled sampler (TMU bilinear), so texB needs a single tap. */
static void init_textures(void)
{
    /* Resolve against the executable's own dir (<app-dir>/res/) so the load
     * survives install-layout moves (x_get_res_name, as X::getResFullName). */
    char path[256];

    glGenTextures(1, &tex_noise_small);
    glBindTexture(GL_TEXTURE_2D, tex_noise_small);
    if (!load_texture2D(x_get_res_name("gray_noise_small.png", path, sizeof(path)),
                        GL_LINEAR, GL_LINEAR, GL_REPEAT,
                        GL_FALSE, GL_FALSE, NULL, NULL))
        printf("grass: failed to load gray_noise_small.png\n");

    glGenTextures(1, &tex_noise_med);
    glBindTexture(GL_TEXTURE_2D, tex_noise_med);
    if (!load_texture2D(x_get_res_name("rgba_noise_medium.png", path, sizeof(path)),
                        GL_LINEAR, GL_LINEAR, GL_REPEAT,
                        GL_FALSE, GL_FALSE, NULL, NULL))
        printf("grass: failed to load rgba_noise_medium.png\n");
}

static void init_shaders(void)
{
    std::string fs = build_grass_fs(g_steps);
    prog = link_prog(grass_vs_glsl, fs.c_str());
    loc_time  = glGetUniformLocation(prog, "iGlobalTime");
    loc_res   = glGetUniformLocation(prog, "iResolution");
    loc_mouse = glGetUniformLocation(prog, "iMouse");

    /* iChannelN samples texture unit N (shadertoy convention); the engine maps
     * unit N to the compiled FS's TMU slot on the GPU route. */
    glUseProgram(prog);
    GLint c0 = glGetUniformLocation(prog, "iChannel0");
    GLint c2 = glGetUniformLocation(prog, "iChannel2");
    if (c0 >= 0) glUniform1i(c0, 0);
    if (c2 >= 0) glUniform1i(c2, 2);
}

/* ------------------------------------------------------------------
 * Dear ImGui HUD (mirrors waterdrop): a stats window drawn on top of the
 * grass scene.  ImGui's texcol program blends on the GPU over the fb the
 * fullscreen scene wrote.  Interaction mirrors vkmatrix: a clean tap
 * outside the HUD toggles it, the Exit button quits (deferred to loop()),
 * ESC quits; drags outside the HUD still steer the look-around.
 * ------------------------------------------------------------------ */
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

static void process_imgui_frame(int gpu)
{
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2((float)win_width, (float)win_height);
    /* Mouse arrives in window coordinates; map it into the (possibly larger,
     * stride-aligned) render coordinate space ImGui draws in.  ImGui >= 1.87
     * ignores the legacy io.MousePos / io.MouseDown[] fields; the backend must
     * queue events, otherwise no widget is ever clickable and
     * io.WantCaptureMouse stays false. */
    io.AddMousePosEvent((float)mouse_x * (float)win_width / (float)scr_width,
                        (float)mouse_y * (float)win_height / (float)scr_height);
    io.AddMouseButtonEvent(0, mouse_buttons[0]);
    io.AddMouseButtonEvent(1, mouse_buttons[1]);
    io.AddMouseButtonEvent(2, mouse_buttons[2]);

    ImGui_ImplGLES2_NewFrame();
    ImGui::NewFrame();

    if (g_show_ui) {
        ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(0.55f);
        ImGui::Begin("Grass", NULL,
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
    EGLint rw = 0, rh = 0;
    eglQuerySurface(egl_dpy, egl_surf, EGL_WIDTH, &w);
    eglQuerySurface(egl_dpy, egl_surf, EGL_HEIGHT, &h);
    if (w > 0 && h > 0) { scr_width = w; scr_height = h; }
    /* Drive glViewport / iResolution / DisplaySize from the render size so they
     * match the surface the engine renders into (== window size off qcom8gen3). */
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_WIDTH_EWOK, &rw);
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_HEIGHT_EWOK, &rh);
    if (rw > 0 && rh > 0 && (rw != win_width || rh != win_height)) {
        win_width = rw; win_height = rh;
    }
    if (win_width <= 0) win_width = 1;
    if (win_height <= 0) win_height = 1;

    uint32_t now = kernel_tic_ms(0);
    iGlobalTime = (now - start_time) / 1000.0f;
    if (g_freeze >= 0.0f) iGlobalTime = g_freeze;

    /* Default look pointer (slightly below centre -> pitch down onto grass)
     * until a real drag happens.  The GPU route feeds the shader the SCALED
     * compute size as iResolution, while pointer events arrive in window
     * pixels, so everything sent as iMouse lives in iResolution space or the
     * default m = (0, 0.2*res.y) turns into a near-vertical top-down view. */
    float sc = 1.0f;
#ifdef PGL_G3D
    sc = (float)g_scale;
#endif
    float mw = win_width / sc;
    float mh = win_height / sc;
    /* g_mx/g_my arrive in window pixels; map into render space (iResolution
     * before the internal compute downscale) then divide by the compute scale. */
    float rx = (scr_width  > 0) ? (float)win_width  / (float)scr_width  : 1.0f;
    float ry = (scr_height > 0) ? (float)win_height / (float)scr_height : 1.0f;
    float mx = (g_mx < 0.0f) ? mw * 0.5f : (g_mx * rx) / sc;
    float my = (g_my < 0.0f) ? mh * 0.7f : (g_my * ry) / sc;

    uint32_t t0 = tic_us();
    glViewport(0, 0, win_width, win_height);
    glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    uint32_t t1 = tic_us();

    /* Re-bind the scene program every frame: the engine's GPU bridge and the
     * HUD overlay each touch the current program, so an explicit bind keeps the
     * quad on the grass shader. */
    glUseProgram(prog);
    if (loc_time >= 0)  glUniform1f(loc_time, iGlobalTime);
    if (loc_res >= 0)   glUniform3f(loc_res, (float)win_width, (float)win_height, 1.0f);
    if (loc_mouse >= 0) glUniform4f(loc_mouse, mx, my, 0.0f, 0.0f);

    /* Bind the noise images to units 0 and 2 (iChannel0 / iChannel2). */
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex_noise_small);
    glActiveTexture(GL_TEXTURE2);
    glBindTexture(GL_TEXTURE_2D, tex_noise_med);

    glBindBuffer(GL_ARRAY_BUFFER, quad_vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, 0);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisableVertexAttribArray(0);
    uint32_t t2 = tic_us();

    /* Overlay the FPS / Renderer readout.  Query the route while the scene
     * program is still bound.  ImGui's texcol draw blends on the GPU over the
     * fb the fullscreen scene wrote, compositing in the same frame. */
    int gpu = glGpuActiveEWOK();
    process_imgui_frame(gpu);
    ImGui::Render();
    ImGui_ImplGLES2_RenderDrawData(ImGui::GetDrawData());
    uint32_t t3 = tic_us();

    g_frames++;
    if (g_dump > 0 && g_frames == g_dump) {
        dump_frame("/tmp/grass.ppm");
        exit(0);
    }

    eglSwapBuffers(egl_dpy, egl_surf);
    uint32_t t4 = tic_us();
    g_ph_us[0] += t1 - t0;
    g_ph_us[1] += t2 - t1;
    g_ph_us[2] += t3 - t2;
    g_ph_us[3] += t4 - t3;
    update_fps();
}

static void on_event(xwin_t* xwin, xevent_t* ev)
{
    /* vkmatrix-style interaction: ESC quits; a clean tap (CLICK, not a drag)
     * outside the HUD toggles the overlay; the Exit button quits via g_quit.
     * The look-around still follows ShaderToy iMouse: only drags steer,
     * bottom-left origin -- gated on !WantCaptureMouse so HUD presses never
     * yank the camera. */
    ImGuiIO& io = ImGui::GetIO();

    if (ev->type == XEVT_IM) {
        if (ev->state == XIM_STATE_PRESS && ev->value.im.value == KEY_ESC)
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
            if (state == MOUSE_STATE_CLICK && !io.WantCaptureMouse)
                g_show_ui = !g_show_ui;
        }
        else if (button == MOUSE_BUTTON_RIGHT)
            mouse_buttons[1] = down;
        else if (button == MOUSE_BUTTON_MID)
            mouse_buttons[2] = down;

        if (io.WantCaptureMouse)
            return;
        if (state == MOUSE_STATE_DOWN) {
            float px = (float)ev->value.mouse.x;
            g_mdown = 1;
            /* anchor the drag at the current view: an untouched look starts
             * from the reference default, later drags continue from where
             * the last one left the camera */
            g_down_x = px;
            g_down_y = (float)ev->value.mouse.y;
            float rx = (scr_width  > 0) ? (float)win_width  / (float)scr_width  : 1.0f;
            float ry = (scr_height > 0) ? (float)win_height / (float)scr_height : 1.0f;
            g_base_mx = (g_mx < 0.0f) ? (win_width  * 0.5f) / rx : g_mx;
            g_base_my = (g_my < 0.0f) ? (win_height * 0.7f) / ry : g_my;
        }
        else if (state == MOUSE_STATE_UP) {
            g_mdown = 0;
        }
        else if (state == MOUSE_STATE_DRAG) {
            /* iMouse space: the GPU route feeds the shader the scaled compute
             * size as iResolution, so window-pixel events are divided back
             * into that space in render_frame.  Steer by the travel from the
             * press point on top of the anchored view, not by the absolute
             * pointer position (that snapped the camera on every new drag).
             * The device reports pointer y bottom-up, hence the flip: drag
             * down pitches down, drag right yaws left, same as the reference
             * page. */
            if (!g_mdown)
                return;
            g_mx = g_base_mx + ((float)ev->value.mouse.x - g_down_x);
            g_my = g_base_my + (g_down_y - (float)ev->value.mouse.y);
            /* the accumulated look stays inside the frame like the absolute
             * pointer used to: repeated drags must not run the camera past
             * the reference's steering range */
            if (g_mx < 0.0f) g_mx = 0.0f;
            if (g_mx > (float)win_width)  g_mx = (float)win_width;
            if (g_my < 0.0f) g_my = 0.0f;
            if (g_my > (float)win_height) g_my = (float)win_height;
        }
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
     * denominator, optional "stepsN" sets the raymarch step budget, optional
     * "fpslog" echoes the 1s FPS roll to stdout. */
    for (int ai = 1; ai < argc && argv[ai]; ai++) {
        unsigned lx = 0, ly = 0;
        int n = 0;
        if (strcmp(argv[ai], "fpslog") == 0) {
            g_fpslog = 1;
            continue;
        }
        if (sscanf(argv[ai], "steps%d", &n) == 1 && n >= 8 && n <= 1024) {
            g_steps = n;
            continue;
        }
        if (sscanf(argv[ai], "freeze%d", &n) == 1 && n >= 0) {
            g_freeze = (float)n;   /* benchmark: identical frame every run */
            continue;
        }
        if (sscanf(argv[ai], "dump%d", &n) == 1 && n > 0) {
            g_dump = n;
            continue;
        }
#ifdef PGL_G3D_V3D
        if (strcmp(argv[ai], "qpudump") == 0) {
            v3d_mesa_debug |= (1u << 4);   /* V3D_DEBUG_QPU */
            continue;
        }
#endif
#ifdef PGL_G3D
        if (strncmp(argv[ai], "scale", 5) == 0 &&
            argv[ai][5] >= '1' && argv[ai][5] <= '9' && argv[ai][6] == '\0') {
            g_scale = argv[ai][5] - '0';
            continue;
        }
#endif
        if (sscanf(argv[ai], "%ux%u", &lx, &ly) == 2 && lx > 0 && ly > 0) {
#ifdef PGL_G3D
            pglc_compile_set_cs_local_size(lx, ly);
#endif
        }
    }
#ifdef PGL_G3D
    /* Apply the (possibly argv-overridden) scale unconditionally so the
     * default takes effect on a bare launch.  Inert on the CPU interpreter. */
    pgl_g3d_set_render_scale(g_scale);
#endif

    x_t x;
    x_init(&x, NULL);
    x.on_loop = loop;

    xwin_t* xwin = xwin_open(&x, -1, 32, 32, win_width, win_height,
                             "Grass", XWIN_STYLE_NORMAL);
    if (!xwin) {
        printf("Failed to open window\n");
        return 1;
    }
    xwin_set_alpha(xwin, false);
    xwin->on_event = on_event;

    /* Fullscreen BEFORE the EGL surface is created (same ordering constraint as
     * waterdrop): xwin_fullscreen() is synchronous, so on return the window
     * graph already carries the full display size and eglCreateWindowSurface
     * hands gles_engine_init those dimensions, letting pgl_g3d_init allocate the
     * fb/z shm pair once at full size.  Fullscreening AFTER EGL would route
     * through the grow branch, which on fragmentation can fail and latch the GPU
     * off with no recovery. */
    xwin_fullscreen(xwin);

    if (!init_egl(xwin)) {
        printf("Failed to initialize EGL\n");
        return 1;
    }

    init_quad();
    init_textures();
    init_shaders();

    /* The ImGui HUD composites on the GPU: its texcol kernel implements
     * imgui's SRC_ALPHA-over blend and LOADs the fb the fullscreen scene
     * already wrote, so scene + HUD share one frame on the GPU.  The old
     * glForceCpuRasterEWOK() CPU-interpreter fallback is removed. */
    init_imgui();

    start_time = kernel_tic_ms(0);

    xwin_set_visible(xwin, true);
    x_run(&x, xwin);

    ImGui_ImplGLES2_Shutdown();
    ImGui::DestroyContext();

    xwin_destroy(xwin);
    eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    if (egl_surf != EGL_NO_SURFACE) eglDestroySurface(egl_dpy, egl_surf);
    if (egl_ctx != EGL_NO_CONTEXT) eglDestroyContext(egl_dpy, egl_ctx);
    eglTerminate(egl_dpy);
    return 0;
}
