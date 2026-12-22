/*
 * Rotating-color cube demo for EwokOS (projects/3dapps/opengl/cube)
 *
 * A self-contained GLES2/EGL sample: a cube whose six faces carry different
 * colours spins about two axes, shaded by a fixed directional light.  The
 * lighting is computed per vertex on the CPU (36 vertices) and uploaded as a
 * colour attribute, so the GLES2 program is the trivial passthrough that
 * libGLESv2 runs on its native gouraud fast-path.  This mirrors the teapot
 * app exactly, including its draw pattern: a SINGLE glDrawArrays of a
 * non-indexed 36-vertex list.  The engine's fast paths (native C gouraud,
 * V3D/Adreno kernels) are vertex-RANGE based -- glDrawElements (indexed)
 * falls through to the slow CPU GLSL interpreter, which is what capped the
 * earlier indexed build at ~33 FPS while teapot's arrays pattern ran 100+.
 *
 * The window surface, present blit and resize are owned by libEGL; the app
 * only drives frames from its run loop.  A real-time FPS meter is drawn at the
 * top of the window (top-left, 8x8) with the same Dear ImGui GLES2 overlay the
 * teapot/matrix demos use (plus a Renderer: GPU/CPU readout), and ESC quits
 * like the other opengl demos.
 *
 * Frame-rate knobs (see main): back-face culling keeps ~half the triangles
 * off the rasteriser, the constant projection*view product is computed once,
 * and the render buffer defaults to the full window size so EGL's present is
 * a zero-copy direct publish (teapot's path; measured faster than a scaled
 * down-render).  On software targets CUBE_RENDER_SCALE=2..4 trades sharpness
 * for a ~4x fill cut by rendering into a reduced buffer that the present
 * scales back up to the window.
 *
 * Build:
 *     make ARCH=aarch64 HW=ego            # or any machine with a GLES SDK
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include <unistd.h>
#include <sched.h>
#include <ewoksys/proc.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/timer.h>
#include <ewoksys/klog.h>
#include <x/x.h>
#include <x/xwin.h>
#include <graph/graph.h>

#include <EGL/egl.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>

#include "imgui/imgui.h"
#include "imgui/backends/imgui_impl_gles2.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

#define WIN_W     640
#define WIN_H     480
#define CUBE_HALF 0.75f          /* half edge length of the cube */

static int win_width  = WIN_W;   /* render size (stride-aligned on some winsys) */
static int win_height = WIN_H;
static int scr_width  = WIN_W;   /* actual window size (mouse etc. not used)    */
static int scr_height = WIN_H;

static EGLDisplay egl_dpy = EGL_NO_DISPLAY;
static EGLSurface egl_surf = EGL_NO_SURFACE;
static EGLContext egl_ctx  = EGL_NO_CONTEXT;

/* ------------------------------------------------------------------ *
 * Cube geometry: 24 vertices (4 per face, each face has its own colour
 * and normal), 36 indices -> 12 triangles.  For every face the four
 * corners are listed in counter-clockwise order viewed from OUTSIDE the
 * face AND in cyclic order (corner 0..3 walk the quad's perimeter), so
 * the two fan triangles (0,1,2)+(0,2,3) tile the face exactly -- a
 * zigzag corner order would leave a triangular notch in the quad.
 * Back-face culling is enabled below with the convention verified
 * against this engine (default CCW front): exactly the three faces
 * facing the camera are drawn, and the hidden half is never rasterized.
 * ------------------------------------------------------------------ */
struct cube_vert {
    GLfloat x, y, z;            /* position   */
    GLfloat nx, ny, nz;         /* face normal */
    GLfloat r, g, b, a;         /* face colour */
};

static const struct cube_vert cube_verts[24] = {
    /* +X (red) */
    { CUBE_HALF,-CUBE_HALF,-CUBE_HALF,  1,0,0,  0.9f,0.10f,0.10f,1 },
    { CUBE_HALF, CUBE_HALF,-CUBE_HALF,  1,0,0,  0.9f,0.10f,0.10f,1 },
    { CUBE_HALF, CUBE_HALF, CUBE_HALF,  1,0,0,  0.9f,0.10f,0.10f,1 },
    { CUBE_HALF,-CUBE_HALF, CUBE_HALF,  1,0,0,  0.9f,0.10f,0.10f,1 },
    /* -X (orange): cyclic CCW outward as seen from outside the face */
    {-CUBE_HALF,-CUBE_HALF,-CUBE_HALF, -1,0,0,  0.95f,0.50f,0.10f,1 },
    {-CUBE_HALF,-CUBE_HALF, CUBE_HALF, -1,0,0,  0.95f,0.50f,0.10f,1 },
    {-CUBE_HALF, CUBE_HALF, CUBE_HALF, -1,0,0,  0.95f,0.50f,0.10f,1 },
    {-CUBE_HALF, CUBE_HALF,-CUBE_HALF, -1,0,0,  0.95f,0.50f,0.10f,1 },
    /* +Y (green) */
    {-CUBE_HALF, CUBE_HALF, CUBE_HALF,  0,1,0,  0.15f,0.85f,0.20f,1 },
    { CUBE_HALF, CUBE_HALF, CUBE_HALF,  0,1,0,  0.15f,0.85f,0.20f,1 },
    { CUBE_HALF, CUBE_HALF,-CUBE_HALF,  0,1,0,  0.15f,0.85f,0.20f,1 },
    {-CUBE_HALF, CUBE_HALF,-CUBE_HALF,  0,1,0,  0.15f,0.85f,0.20f,1 },
    /* -Y (yellow) */
    {-CUBE_HALF,-CUBE_HALF,-CUBE_HALF,  0,-1,0, 0.95f,0.90f,0.15f,1 },
    { CUBE_HALF,-CUBE_HALF,-CUBE_HALF,  0,-1,0, 0.95f,0.90f,0.15f,1 },
    { CUBE_HALF,-CUBE_HALF, CUBE_HALF,  0,-1,0, 0.95f,0.90f,0.15f,1 },
    {-CUBE_HALF,-CUBE_HALF, CUBE_HALF,  0,-1,0, 0.95f,0.90f,0.15f,1 },
    /* +Z (blue) */
    {-CUBE_HALF,-CUBE_HALF, CUBE_HALF,  0,0,1,  0.15f,0.40f,0.95f,1 },
    { CUBE_HALF,-CUBE_HALF, CUBE_HALF,  0,0,1,  0.15f,0.40f,0.95f,1 },
    { CUBE_HALF, CUBE_HALF, CUBE_HALF,  0,0,1,  0.15f,0.40f,0.95f,1 },
    {-CUBE_HALF, CUBE_HALF, CUBE_HALF,  0,0,1,  0.15f,0.40f,0.95f,1 },
    /* -Z (violet): cyclic CCW outward as seen from outside the face */
    {-CUBE_HALF,-CUBE_HALF,-CUBE_HALF,  0,0,-1, 0.60f,0.20f,0.90f,1 },
    {-CUBE_HALF, CUBE_HALF,-CUBE_HALF,  0,0,-1, 0.60f,0.20f,0.90f,1 },
    { CUBE_HALF, CUBE_HALF,-CUBE_HALF,  0,0,-1, 0.60f,0.20f,0.90f,1 },
    { CUBE_HALF,-CUBE_HALF,-CUBE_HALF,  0,0,-1, 0.60f,0.20f,0.90f,1 },
};

static const GLushort cube_indices[36] = {
     0,  1,  2,   0,  2,  3,     /* +X */
     4,  5,  6,   4,  6,  7,     /* -X */
     8,  9, 10,   8, 10, 11,     /* +Y */
    12, 13, 14,  12, 14, 15,     /* -Y */
    16, 17, 18,  16, 18, 19,     /* +Z */
    20, 21, 22,  20, 22, 23,     /* -Z */
};

enum { CUBE_NVERTS = 24, CUBE_NIDX = 36, CUBE_DRAW_VERTS = 36 };

static GLuint pos_vbo = 0, color_vbo = 0;
static GLfloat cube_colors[CUBE_DRAW_VERTS * 4];    /* CPU-lit each frame */

static GLuint program = 0;
static GLint loc_mvp = -1;
static GLint attr_pos = 0, attr_color = 0;

static GLfloat projection_matrix[16];
static GLfloat view_matrix[16], proj_view_matrix[16];   /* constant P*V   */
static GLfloat spin_y = 0.0f;    /* rotation about the world Y axis  */
static GLfloat spin_x = 0.0f;    /* rotation about the world X axis  */

static void setup_camera(void);

/* GLSL ES 1.00 shaders: per-vertex colours are computed on the CPU
 * (light_cube) and uploaded as the aColor attribute, so the shaders are the
 * same trivial passthrough teapot uses:
 *      vColor = aColor;  gl_Position = uMVP * aPosition;
 * This is deliberate: the engine's native/GPU fast paths are vertex-RANGE
 * based (they key off glDrawArrays) -- teapot/gears/3ddemo all draw arrays
 * and reach 100+ FPS -- while glDrawElements (indexed) falls through to the
 * slow CPU GLSL interpreter.  Drawing a non-indexed 36-vertex list with a
 * single glDrawArrays keeps the cube on the exact teapot path.  Both
 * attributes are vec4 and uMVP is uploaded column-major (transpose =
 * GL_FALSE). */
static const char *cube_vs =
    "attribute vec4 aPosition;\n"
    "attribute vec4 aColor;\n"
    "uniform mat4 uMVP;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    vColor = aColor;\n"
    "    gl_Position = uMVP * aPosition;\n"
    "}\n";

static const char *cube_fs =
    "precision mediump float;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    gl_FragColor = vColor;\n"
    "}\n";

/* ------------------------------------------------------------------ *
 * Minimal matrix helpers (row-vector convention, as in gears.c).
 * ------------------------------------------------------------------ */
static void multiply(GLfloat *m, const GLfloat *n)
{
    GLfloat tmp[16];
    const GLfloat *row, *column;
    div_t d;
    int i, j;

    for (i = 0; i < 16; i++) {
        tmp[i] = 0;
        d = div(i, 4);
        row = n + d.quot * 4;
        column = m + d.rem;
        for (j = 0; j < 4; j++)
            tmp[i] += row[j] * column[j * 4];
    }
    memcpy(m, tmp, sizeof(tmp));
}

static void rotate(GLfloat *m, GLfloat angle, GLfloat x, GLfloat y, GLfloat z)
{
    GLfloat c = cosf(angle * M_PI / 180.0f);
    GLfloat s = sinf(angle * M_PI / 180.0f);
    GLfloat r[16] = {
        x * x * (1 - c) + c,     y * x * (1 - c) + z * s, x * z * (1 - c) - y * s, 0,
        x * y * (1 - c) - z * s, y * y * (1 - c) + c,     y * z * (1 - c) + x * s, 0,
        x * z * (1 - c) + y * s, y * z * (1 - c) - x * s, z * z * (1 - c) + c,     0,
        0, 0, 0, 1
    };
    multiply(m, r);
}

static void identity(GLfloat *m)
{
    GLfloat t[16] = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f,
    };
    memcpy(m, t, sizeof(t));
}

static void perspective(GLfloat *m, GLfloat fovy, GLfloat aspect,
                        GLfloat z_near, GLfloat z_far)
{
    GLfloat tmp[16];
    identity(tmp);

    GLfloat radians = fovy / 2.0f * M_PI / 180.0f;
    GLfloat sine = sinf(radians);
    GLfloat cosine = cosf(radians);
    GLfloat delta_z = z_far - z_near;

    if (delta_z == 0 || sine == 0 || aspect == 0)
        return;

    GLfloat cotangent = cosine / sine;

    tmp[0] = cotangent / aspect;
    tmp[5] = cotangent;
    tmp[10] = -(z_far + z_near) / delta_z;
    tmp[11] = -1.0f;
    tmp[14] = -2.0f * z_near * z_far / delta_z;
    tmp[15] = 0.0f;

    memcpy(m, tmp, sizeof(tmp));
}

/* ------------------------------------------------------------------ *
 * CPU per-vertex lighting: fixed directional light, ambient + diffuse,
 * evaluated over the 36 non-indexed draw vertices (12 triangles), so the
 * shaders stay the trivial passthrough that runs on the native gouraud
 * fast-path (teapot's exact pattern).
 * ------------------------------------------------------------------ */
static void light_cube(const GLfloat *model)
{
    const GLfloat lig[3] = { 0.4f, 0.8f, 0.6f };
    GLfloat ln = sqrtf(lig[0]*lig[0] + lig[1]*lig[1] + lig[2]*lig[2]);
    GLfloat L[3] = { lig[0]/ln, lig[1]/ln, lig[2]/ln };
    static const float ambient = 0.30f, diffuse = 0.70f;
    int t, k;

    for (t = 0; t < CUBE_NIDX / 3; ++t) {           /* 12 triangles        */
        for (k = 0; k < 3; ++k) {
            const struct cube_vert *v = &cube_verts[cube_indices[t*3+k]];
            /* normal transformed by the model rotation (upper 3x3). */
            GLfloat nx = model[0]*v->nx + model[4]*v->ny + model[8]*v->nz;
            GLfloat ny = model[1]*v->nx + model[5]*v->ny + model[9]*v->nz;
            GLfloat nz = model[2]*v->nx + model[6]*v->ny + model[10]*v->nz;
            GLfloat nl = sqrtf(nx*nx + ny*ny + nz*nz);
            if (nl > 1e-8f) { nx /= nl; ny /= nl; nz /= nl; }

            GLfloat ndotl = nx*L[0] + ny*L[1] + nz*L[2];
            if (ndotl < 0.0f) ndotl = 0.0f;
            GLfloat kk = ambient + diffuse * ndotl;

            GLfloat *c = &cube_colors[(t*3+k) * 4];
            c[0] = v->r * kk;
            c[1] = v->g * kk;
            c[2] = v->b * kk;
            c[3] = v->a;
        }
    }
}

/* ------------------------------------------------------------------ *
 * GLES2 setup.
 * ------------------------------------------------------------------ */
static GLuint compile_shader(GLenum type, const char *src)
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
        klog("cube: shader compile failed: %s\n", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

static void init_gl(void)
{
    GLuint vs, fs;
    GLint ok = 0;

    glEnable(GL_DEPTH_TEST);
    /* Back-face culling: only the three faces facing the camera are
     * rasterized (~halves the fill cost on the CPU engine).  CCW front +
     * GL_BACK was verified against portablegl's window-space signed-area
     * test across a full rotation of the cube (see the geometry comment). */
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);
    glFrontFace(GL_CCW);

    vs = compile_shader(GL_VERTEX_SHADER, cube_vs);
    fs = compile_shader(GL_FRAGMENT_SHADER, cube_fs);
    program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        klog("cube: program link failed: %s\n", log);
        return;
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    glUseProgram(program);

    loc_mvp = glGetUniformLocation(program, "uMVP");
    /* libGLESv2 ignores glBindAttribLocation, so query the linked locations
     * (they come out in declaration order: aPosition 0, aColor 1). */
    attr_pos   = glGetAttribLocation(program, "aPosition");
    attr_color = glGetAttribLocation(program, "aColor");
    if (loc_mvp < 0 || attr_pos < 0 || attr_color < 0) {
        klog("cube: attribute/uniform location query failed\n");
        return;
    }

    /* Static position VBO: the 36 draw vertices expanded from the indices
     * (vec4 x,y,z,1 per vertex), one glDrawArrays per frame -- no element
     * buffer, which the engine's fast paths do not consume. */
    {
        GLfloat pos4[CUBE_DRAW_VERTS * 4];
        int i;
        for (i = 0; i < CUBE_DRAW_VERTS; ++i) {
            const struct cube_vert *v = &cube_verts[cube_indices[i]];
            pos4[i*4+0] = v->x;
            pos4[i*4+1] = v->y;
            pos4[i*4+2] = v->z;
            pos4[i*4+3] = 1.0f;
        }
        glGenBuffers(1, &pos_vbo);
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbo);
        glBufferData(GL_ARRAY_BUFFER, sizeof(pos4), pos4, GL_STATIC_DRAW);
    }

    /* Dynamic colour VBO, storage allocated here, filled each frame by
     * light_cube (24 kB class upload, same as teapot). */
    glGenBuffers(1, &color_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, color_vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(cube_colors), NULL, GL_STREAM_DRAW);

    perspective(projection_matrix, 45.0f, (GLfloat)win_width / (GLfloat)win_height,
                0.5f, 100.0f);
    setup_camera();
    glViewport(0, 0, win_width, win_height);
}

/* ------------------------------------------------------------------ *
 * Camera: fixed at +4 on the +Z axis looking at the origin.  The view
 * matrix never changes and the projection only changes on reshape, so
 * the P*V product is composed once and each frame multiplies it by the
 * spinning model matrix only (one 4x4 multiply instead of three).
 * ------------------------------------------------------------------ */
static void setup_camera(void)
{
    identity(view_matrix);
    view_matrix[14] = -4.0f;                 /* translate camera back 4 */
    memcpy(proj_view_matrix, projection_matrix, sizeof(proj_view_matrix));
    multiply(proj_view_matrix, view_matrix);
}

static void reshape(int width, int height)
{
    if (width <= 0 || height <= 0)
        return;

    win_width  = width;
    win_height = height;

    glViewport(0, 0, width, height);
    perspective(projection_matrix, 45.0f, (GLfloat)width / (GLfloat)height,
                0.5f, 100.0f);
    setup_camera();
}

/* ------------------------------------------------------------------ *
 * FPS metering (kernel ticks are microseconds).
 * ------------------------------------------------------------------ */
static int fps = 0;
static int fps_count = 0;
static uint32_t fps_last_tic = 0;

static void update_fps(void)
{
    uint32_t low;
    kernel_tic32(NULL, NULL, &low);
    if (fps_last_tic == 0 || (low - fps_last_tic) >= 1000000) {
        fps_last_tic = low;
        fps = fps_count;
        fps_count = 0;
    }
    fps_count++;
}

/* ------------------------------------------------------------------ *
 * Dear ImGui overlay: the real-time FPS readout is drawn at the top of
 * the window (top-left corner, 8x8).  Interaction mirrors vkmatrix: a
 * clean tap outside the HUD toggles it, the Exit button quits (deferred
 * to loop()), ESC quits immediately.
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

/* Build one ImGui frame.  `gpu` is the engine's GPU/CPU route readout for the
 * currently bound program (teapot-style), reported in the stats window. */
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
        /* Top of the window: auto-sized FPS meter. */
        ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(0.55f);
        ImGui::Begin("Cube", NULL,
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Text("FPS: %d", fps);
        ImGui::Text("Render %dx%d", win_width, win_height);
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

/* ------------------------------------------------------------------ *
 * Frame rendering.
 * ------------------------------------------------------------------ */
static void render_frame(void)
{
    EGLint w = 0, h = 0, rw = 0, rh = 0;
    uint32_t current_tic;
    float dt;
    GLfloat model[16], mvp[16];

    eglQuerySurface(egl_dpy, egl_surf, EGL_WIDTH, &w);
    eglQuerySurface(egl_dpy, egl_surf, EGL_HEIGHT, &h);
    if (w > 0 && h > 0) { scr_width = w; scr_height = h; }

#ifdef EGL_RENDER_WIDTH_EWOK
    /* Drive the GL viewport / projection from the render size so it matches
     * the surface the engine actually renders into (== window size off q8b). */
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_WIDTH_EWOK, &rw);
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_HEIGHT_EWOK, &rh);
    if (rw > 0 && rh > 0 && (rw != win_width || rh != win_height))
        reshape(rw, rh);
#else
    if (w > 0 && h > 0 && (w != win_width || h != win_height))
        reshape(w, h);
#endif

    kernel_tic32(NULL, NULL, &current_tic);
    static uint32_t last_frame_tic = 0;
    if (last_frame_tic == 0)
        last_frame_tic = current_tic;
    dt = (current_tic - last_frame_tic) / 1000000.0f;
    last_frame_tic = current_tic;
    if (dt > 0.1f) dt = 0.1f;

    /* Continuous spin about two axes so every face is seen. */
    spin_y += 60.0f * dt;
    if (spin_y >= 360.0f) spin_y -= 360.0f;
    spin_x += 35.0f * dt;
    if (spin_x >= 360.0f) spin_x -= 360.0f;

    /* Camera is the fixed P*V product (see setup_camera); only the model
     * rotates.  Model: rotate about world Y then world X. */
    identity(model);
    rotate(model, spin_y, 0.0f, 1.0f, 0.0f);
    rotate(model, spin_x, 1.0f, 0.0f, 0.0f);

    /* ImGui leaves its own program bound after RenderDrawData, so re-bind. */
    glUseProgram(program);

    /* Re-assert default clear state each frame: ImGui's GLES2 backend can leave
     * scissor/blend state behind, which would pin glClear to the CPU clear
     * path via the engine's scissored-clear guard. */
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glClearColor(0.05f, 0.06f, 0.09f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    memcpy(mvp, proj_view_matrix, sizeof(mvp));
    multiply(mvp, model);
    glUniformMatrix4fv(loc_mvp, 1, GL_FALSE, mvp);

    /* CPU lighting -> colour attribute, then one non-indexed draw. */
    light_cube(model);
    glBindBuffer(GL_ARRAY_BUFFER, color_vbo);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(cube_colors), cube_colors);

    glBindBuffer(GL_ARRAY_BUFFER, pos_vbo);
    glVertexAttribPointer(attr_pos, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), 0);
    glEnableVertexAttribArray(attr_pos);
    glBindBuffer(GL_ARRAY_BUFFER, color_vbo);
    glVertexAttribPointer(attr_color, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), 0);
    glEnableVertexAttribArray(attr_color);

    glDrawArrays(GL_TRIANGLES, 0, CUBE_DRAW_VERTS);

    glDisableVertexAttribArray(attr_color);
    glDisableVertexAttribArray(attr_pos);

    /* Query the GPU/CPU route while the cube program is still bound (ImGui
     * binds its own next), and hand it to the overlay for the readout. */
    process_imgui_frame(glGpuActiveEWOK());
    ImGui::Render();
    /* Keep the HUD pinned on top of the cube: disable the depth test (and
     * depth writes) for the overlay pass, then restore the state for the
     * next frame's scene.  ImGui_ImplGLES2 saves/restores the cull state. */
    glDisable(GL_DEPTH_TEST);
    glDepthMask(GL_FALSE);
    ImGui_ImplGLES2_RenderDrawData(ImGui::GetDrawData());
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);

    eglSwapBuffers(egl_dpy, egl_surf);
    update_fps();
}

static void on_event(xwin_t* xwin, xevent_t* ev)
{
    /* vkmatrix-style interaction: ESC quits; a clean tap (CLICK, not a drag)
     * outside the HUD toggles the overlay; mouse state is forwarded to ImGui
     * so the Exit button is clickable. */
    if (ev->type == XEVT_IM) {
        int key = ev->value.im.value;
        int32_t state = ev->state;                 /* XIM_STATE_PRESS/RELEASE */

        /* ESC (27) quits, matching the other opengl demos. */
        if (key == 27 && state == XIM_STATE_PRESS) {
            xwin_close(xwin);
            return;
        }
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
    /* Let whatever shares this core run, without parking: usleep(1000) is
     * tick-quantized to ~2 ms, which was up to half of every frame. */
    sched_yield();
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

int main(int argc, char* argv[])
{
    x_t x;
    xwin_t* xwin;

    (void)argc;
    (void)argv;

    x_init(&x, NULL);
    x.on_loop = loop;

    xwin = xwin_open(&x, -1, 32, 32, win_width, win_height, "Cube", XWIN_STYLE_NORMAL);
    if (!xwin) {
        printf("Failed to open window\n");
        return 1;
    }
    xwin->on_event = on_event;
    xwin_set_alpha(xwin, true);

    /* Render resolution.  DEFAULT: full window size (640x480), because EGL's
     * present path is a zero-copy direct publish exactly when render == window
     * (teapot's path); any downscale falls back to clear + scaled blit + a
     * second full-window copy, which costs MORE than the fill it saves for a
     * small scene like this cube -- measured: teapot (full-res, direct) hits
     * 100+ FPS while the cube at 320x240 (scaled present) stuck at ~90.
     * On software targets where the raster fill dominates, CUBE_RENDER_SCALE=
     * 2..4 opts into a reduced render buffer that the present scales up;
     * an externally-set RE3_NATIVE_RENDER_SIZE always wins.
     */
    if (getenv("RE3_NATIVE_RENDER_SIZE") == NULL) {
        const char *cs = getenv("CUBE_RENDER_SCALE");
        int scale = (cs != NULL && *cs != '\0') ? atoi(cs) : 1;
        if (scale >= 2 && scale <= 4) {
            char rsize[32];
            snprintf(rsize, sizeof(rsize), "%dx%d",
                     win_width / scale, win_height / scale);
            setenv("RE3_NATIVE_RENDER_SIZE", rsize, 1);
        }
    }

    /* libEGL owns on_repaint/on_resize once the window surface is created. */
    if (!init_egl(xwin)) {
        printf("Failed to initialize EGL\n");
        return 1;
    }

    init_gl();
    init_imgui();

    xwin_set_visible(xwin, true);
    x_run(&x, xwin);

    ImGui_ImplGLES2_Shutdown();
    ImGui::DestroyContext();

    xwin_destroy(xwin);
    eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(egl_dpy, egl_surf);
    eglDestroyContext(egl_dpy, egl_ctx);
    eglTerminate(egl_dpy);

    return 0;
}