/*
 * Utah Teapot demo for EwokOS (opengl / EGL + GLES2)
 *
 * The classic Newell Utah teapot, defined as 32 bicubic Bezier patches over
 * 306 control points, tessellated at run time into a smooth triangle mesh with
 * analytic per-vertex normals.  The teapot spins about its own axis while the
 * camera orbits it, so the view angle changes continuously.
 *
 * Lighting is a per-vertex two-sided Blinn-Phong model (ambient + diffuse +
 * specular) evaluated in eye space against a world-fixed light, expressed as a
 * GLSL ES 1.00 vertex shader run by libGLESv2's CPU GLSL interpreter, paired
 * with a passthrough fragment shader.  The window surface, present blit and
 * resize are all owned by libEGL; the app only drives frames from its run loop.
 *
 * Teapot control-point / patch data is the canonical public-domain Utah teapot
 * dataset (the same numbers used by glutSolidTeapot).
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
#define M_PI 3.14159265358979323846
#endif

static int win_width = 640;
static int win_height = 480;
/* Diagnostic: when set (argv[4]=="nohud"), skip the ImGui overlay entirely
 * (init + per-frame render) to A/B-measure its cost.  Default 0 = HUD on. */
static int g_nohud = 0;
/* Actual window (screen) size.  On backends that need stride alignment (qcom8gen3)
 * win_width/win_height track the aligned *render* size while these track the
 * window; the mouse arrives in window coords and is scaled into render space. */
static int scr_width = 640;
static int scr_height = 480;

static EGLDisplay egl_dpy = EGL_NO_DISPLAY;
static EGLSurface egl_surf = EGL_NO_SURFACE;
static EGLContext egl_ctx = EGL_NO_CONTEXT;

/* ------------------------------------------------------------------ *
 * Utah teapot geometry: 306 control points and 32 bicubic patches.
 * ------------------------------------------------------------------ */
static const GLfloat cpdata[306][3] = {
    {1.4,0,2.4},{1.4,-0.784,2.4},{0.78,-1.4,2.4},{0,-1.4,2.4},
    {1.3375,0,2.53125},{1.3375,-0.749,2.53125},{0.749,-1.3375,2.53125},{0,-1.3375,2.53125},
    {1.4375,0,2.53125},{1.4375,-0.805,2.53125},{0.805,-1.4375,2.53125},{0,-1.4375,2.53125},
    {1.5,0,2.4},{1.5,-0.84,2.4},{0.84,-1.5,2.4},{0,-1.5,2.4},
    {-0.784,-1.4,2.4},{-1.4,-0.784,2.4},{-1.4,0,2.4},{-0.749,-1.3375,2.53125},
    {-1.3375,-0.749,2.53125},{-1.3375,0,2.53125},{-0.805,-1.4375,2.53125},{-1.4375,-0.805,2.53125},
    {-1.4375,0,2.53125},{-0.84,-1.5,2.4},{-1.5,-0.84,2.4},{-1.5,0,2.4},
    {-1.4,0.784,2.4},{-0.784,1.4,2.4},{0,1.4,2.4},{-1.3375,0.749,2.53125},
    {-0.749,1.3375,2.53125},{0,1.3375,2.53125},{-1.4375,0.805,2.53125},{-0.805,1.4375,2.53125},
    {0,1.4375,2.53125},{-1.5,0.84,2.4},{-0.84,1.5,2.4},{0,1.5,2.4},
    {0.784,1.4,2.4},{1.4,0.784,2.4},{0.749,1.3375,2.53125},{1.3375,0.749,2.53125},
    {0.805,1.4375,2.53125},{1.4375,0.805,2.53125},{0.84,1.5,2.4},{1.5,0.84,2.4},
    {1.75,0,1.875},{1.75,-0.98,1.875},{0.98,-1.75,1.875},{0,-1.75,1.875},
    {2,0,1.35},{2,-1.12,1.35},{1.12,-2,1.35},{0,-2,1.35},
    {2,0,0.9},{2,-1.12,0.9},{1.12,-2,0.9},{0,-2,0.9},
    {-0.98,-1.75,1.875},{-1.75,-0.98,1.875},{-1.75,0,1.875},{-1.12,-2,1.35},
    {-2,-1.12,1.35},{-2,0,1.35},{-1.12,-2,0.9},{-2,-1.12,0.9},
    {-2,0,0.9},{-1.75,0.98,1.875},{-0.98,1.75,1.875},{0,1.75,1.875},
    {-2,1.12,1.35},{-1.12,2,1.35},{0,2,1.35},{-2,1.12,0.9},
    {-1.12,2,0.9},{0,2,0.9},{0.98,1.75,1.875},{1.75,0.98,1.875},
    {1.12,2,1.35},{2,1.12,1.35},{1.12,2,0.9},{2,1.12,0.9},
    {2,0,0.45},{2,-1.12,0.45},{1.12,-2,0.45},{0,-2,0.45},
    {1.5,0,0.225},{1.5,-0.84,0.225},{0.84,-1.5,0.225},{0,-1.5,0.225},
    {1.5,0,0.15},{1.5,-0.84,0.15},{0.84,-1.5,0.15},{0,-1.5,0.15},
    {-1.12,-2,0.45},{-2,-1.12,0.45},{-2,0,0.45},{-0.84,-1.5,0.225},
    {-1.5,-0.84,0.225},{-1.5,0,0.225},{-0.84,-1.5,0.15},{-1.5,-0.84,0.15},
    {-1.5,0,0.15},{-2,1.12,0.45},{-1.12,2,0.45},{0,2,0.45},
    {-1.5,0.84,0.225},{-0.84,1.5,0.225},{0,1.5,0.225},{-1.5,0.84,0.15},
    {-0.84,1.5,0.15},{0,1.5,0.15},{1.12,2,0.45},{2,1.12,0.45},
    {0.84,1.5,0.225},{1.5,0.84,0.225},{0.84,1.5,0.15},{1.5,0.84,0.15},
    {-1.6,0,2.025},{-1.6,-0.3,2.025},{-1.5,-0.3,2.25},{-1.5,0,2.25},
    {-2.3,0,2.025},{-2.3,-0.3,2.025},{-2.5,-0.3,2.25},{-2.5,0,2.25},
    {-2.7,0,2.025},{-2.7,-0.3,2.025},{-3,-0.3,2.25},{-3,0,2.25},
    {-2.7,0,1.8},{-2.7,-0.3,1.8},{-3,-0.3,1.8},{-3,0,1.8},
    {-1.5,0.3,2.25},{-1.6,0.3,2.025},{-2.5,0.3,2.25},{-2.3,0.3,2.025},
    {-3,0.3,2.25},{-2.7,0.3,2.025},{-3,0.3,1.8},{-2.7,0.3,1.8},
    {-2.7,0,1.575},{-2.7,-0.3,1.575},{-3,-0.3,1.35},{-3,0,1.35},
    {-2.5,0,1.125},{-2.5,-0.3,1.125},{-2.65,-0.3,0.9375},{-2.65,0,0.9375},
    {-2,-0.3,0.9},{-1.9,-0.3,0.6},{-1.9,0,0.6},{-3,0.3,1.35},
    {-2.7,0.3,1.575},{-2.65,0.3,0.9375},{-2.5,0.3,1.125},{-1.9,0.3,0.6},
    {-2,0.3,0.9},{1.7,0,1.425},{1.7,-0.66,1.425},{1.7,-0.66,0.6},
    {1.7,0,0.6},{2.6,0,1.425},{2.6,-0.66,1.425},{3.1,-0.66,0.825},
    {3.1,0,0.825},{2.3,0,2.1},{2.3,-0.25,2.1},{2.4,-0.25,2.025},
    {2.4,0,2.025},{2.7,0,2.4},{2.7,-0.25,2.4},{3.3,-0.25,2.4},
    {3.3,0,2.4},{1.7,0.66,0.6},{1.7,0.66,1.425},{3.1,0.66,0.825},
    {2.6,0.66,1.425},{2.4,0.25,2.025},{2.3,0.25,2.1},{3.3,0.25,2.4},
    {2.7,0.25,2.4},{2.8,0,2.475},{2.8,-0.25,2.475},{3.525,-0.25,2.49375},
    {3.525,0,2.49375},{2.9,0,2.475},{2.9,-0.15,2.475},{3.45,-0.15,2.5125},
    {3.45,0,2.5125},{2.8,0,2.4},{2.8,-0.15,2.4},{3.2,-0.15,2.4},
    {3.2,0,2.4},{3.525,0.25,2.49375},{2.8,0.25,2.475},{3.45,0.15,2.5125},
    {2.9,0.15,2.475},{3.2,0.15,2.4},{2.8,0.15,2.4},{0,0,3.15},
    {0,-0.002,3.15},{0.002,0,3.15},{0.8,0,3.15},{0.8,-0.45,3.15},
    {0.45,-0.8,3.15},{0,-0.8,3.15},{0,0,2.85},{0.2,0,2.7},
    {0.2,-0.112,2.7},{0.112,-0.2,2.7},{0,-0.2,2.7},{-0.002,0,3.15},
    {-0.45,-0.8,3.15},{-0.8,-0.45,3.15},{-0.8,0,3.15},{-0.112,-0.2,2.7},
    {-0.2,-0.112,2.7},{-0.2,0,2.7},{0,0.002,3.15},{-0.8,0.45,3.15},
    {-0.45,0.8,3.15},{0,0.8,3.15},{-0.2,0.112,2.7},{-0.112,0.2,2.7},
    {0,0.2,2.7},{0.45,0.8,3.15},{0.8,0.45,3.15},{0.112,0.2,2.7},
    {0.2,0.112,2.7},{0.4,0,2.55},{0.4,-0.224,2.55},{0.224,-0.4,2.55},
    {0,-0.4,2.55},{1.3,0,2.55},{1.3,-0.728,2.55},{0.728,-1.3,2.55},
    {0,-1.3,2.55},{1.3,0,2.4},{1.3,-0.728,2.4},{0.728,-1.3,2.4},
    {0,-1.3,2.4},{-0.224,-0.4,2.55},{-0.4,-0.224,2.55},{-0.4,0,2.55},
    {-0.728,-1.3,2.55},{-1.3,-0.728,2.55},{-1.3,0,2.55},{-0.728,-1.3,2.4},
    {-1.3,-0.728,2.4},{-1.3,0,2.4},{-0.4,0.224,2.55},{-0.224,0.4,2.55},
    {0,0.4,2.55},{-1.3,0.728,2.55},{-0.728,1.3,2.55},{0,1.3,2.55},
    {-1.3,0.728,2.4},{-0.728,1.3,2.4},{0,1.3,2.4},{0.224,0.4,2.55},
    {0.4,0.224,2.55},{0.728,1.3,2.55},{1.3,0.728,2.55},{0.728,1.3,2.4},
    {1.3,0.728,2.4},{0,0,0},{1.5,0,0.15},{1.5,0.84,0.15},
    {0.84,1.5,0.15},{0,1.5,0.15},{1.5,0,0.075},{1.5,0.84,0.075},
    {0.84,1.5,0.075},{0,1.5,0.075},{1.425,0,0},{1.425,0.798,0},
    {0.798,1.425,0},{0,1.425,0},{-0.84,1.5,0.15},{-1.5,0.84,0.15},
    {-1.5,0,0.15},{-0.84,1.5,0.075},{-1.5,0.84,0.075},{-1.5,0,0.075},
    {-0.798,1.425,0},{-1.425,0.798,0},{-1.425,0,0},{-1.5,-0.84,0.15},
    {-0.84,-1.5,0.15},{0,-1.5,0.15},{-1.5,-0.84,0.075},{-0.84,-1.5,0.075},
    {0,-1.5,0.075},{-1.425,-0.798,0},{-0.798,-1.425,0},{0,-1.425,0},
    {0.84,-1.5,0.15},{1.5,-0.84,0.15},{0.84,-1.5,0.075},{1.5,-0.84,0.075},
    {0.798,-1.425,0},{1.425,-0.798,0}
};

/* Each patch lists 16 control-point indices (1-based) in row-major 4x4 order. */
static const int patches[32][16] = {
    {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16},
    {4,17,18,19,8,20,21,22,12,23,24,25,16,26,27,28},
    {19,29,30,31,22,32,33,34,25,35,36,37,28,38,39,40},
    {31,41,42,1,34,43,44,5,37,45,46,9,40,47,48,13},
    {13,14,15,16,49,50,51,52,53,54,55,56,57,58,59,60},
    {16,26,27,28,52,61,62,63,56,64,65,66,60,67,68,69},
    {28,38,39,40,63,70,71,72,66,73,74,75,69,76,77,78},
    {40,47,48,13,72,79,80,49,75,81,82,53,78,83,84,57},
    {57,58,59,60,85,86,87,88,89,90,91,92,93,94,95,96},
    {60,67,68,69,88,97,98,99,92,100,101,102,96,103,104,105},
    {69,76,77,78,99,106,107,108,102,109,110,111,105,112,113,114},
    {78,83,84,57,108,115,116,85,111,117,118,89,114,119,120,93},
    {121,122,123,124,125,126,127,128,129,130,131,132,133,134,135,136},
    {124,137,138,121,128,139,140,125,132,141,142,129,136,143,144,133},
    {133,134,135,136,145,146,147,148,149,150,151,152,69,153,154,155},
    {136,143,144,133,148,156,157,145,152,158,159,149,155,160,161,69},
    {162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177},
    {165,178,179,162,169,180,181,166,173,182,183,170,177,184,185,174},
    {174,175,176,177,186,187,188,189,190,191,192,193,194,195,196,197},
    {177,184,185,174,189,198,199,186,193,200,201,190,197,202,203,194},
    {204,204,204,204,207,208,209,210,211,211,211,211,212,213,214,215},
    {204,204,204,204,210,217,218,219,211,211,211,211,215,220,221,222},
    {204,204,204,204,219,224,225,226,211,211,211,211,222,227,228,229},
    {204,204,204,204,226,230,231,207,211,211,211,211,229,232,233,212},
    {212,213,214,215,234,235,236,237,238,239,240,241,242,243,244,245},
    {215,220,221,222,237,246,247,248,241,249,250,251,245,252,253,254},
    {222,227,228,229,248,255,256,257,251,258,259,260,254,261,262,263},
    {229,232,233,212,257,264,265,234,260,266,267,238,263,268,269,242},
    {270,270,270,270,279,280,281,282,275,276,277,278,93,120,119,114},
    {270,270,270,270,282,289,290,291,278,286,287,288,114,113,112,105},
    {270,270,270,270,291,298,299,300,288,295,296,297,105,104,103,96},
    {270,270,270,270,300,305,306,279,297,303,304,275,96,95,94,93}
};

#define NPATCH      32
#define TEAPOT_GRID 10          /* tessellation per patch; 10x10 quads each */

struct teapot_mesh {
    GLfloat* vertices;          /* CPU: 6 floats/vertex x,y,z, nx,ny,nz (lit per frame) */
    GLfloat* colors;            /* CPU: 4 floats/vertex rgba, recomputed each frame     */
    int nvertices;
    int patch_first[NPATCH];    /* start vertex of each patch (GL_TRIANGLES) */
    int patch_count[NPATCH];    /* vertex count of each patch */
    GLuint pos_vbo;             /* GPU: vec4 position (x,y,z,1), static            */
    GLuint color_vbo;           /* GPU: vec4 colour, re-uploaded each frame         */
};
static struct teapot_mesh teapot;

static GLfloat spin_angle = 0.0f;   /* teapot rotation about its own axis */
static GLfloat camera_angle = 0.0f; /* camera orbit about the teapot */
static GLfloat camera_elev = 15.0f; /* camera elevation (degrees) */
static GLfloat projection_matrix[16];

static GLuint program = 0;
static GLint loc_mvp = -1;
static GLint attr_pos = 0, attr_color = 1;

/* GLSL ES 1.00 shaders.  The per-vertex two-sided Blinn-Phong lighting is
 * computed on the CPU (compute_colors) and uploaded as a vec4 colour attribute,
 * so the vertex shader is a pure passthrough:
 *      vColor = aColor;  gl_Position = uMVP * aPosition;
 * libGLESv2 recognises this exact shape and runs it on a native gouraud
 * fast-path (compiled C) instead of the tree-walking GLSL interpreter, which is
 * what makes the 19200-vertex teapot fast again.  Both attributes are vec4 and
 * uMVP is uploaded column-major (transpose = GL_FALSE). */
static const char *teapot_vs =
    "attribute vec4 aPosition;\n"
    "attribute vec4 aColor;\n"
    "uniform mat4 uMVP;\n"
    "varying vec4 vColor;\n"
    "void main() {\n"
    "    vColor = aColor;\n"
    "    gl_Position = uMVP * aPosition;\n"
    "}\n";

static const char *teapot_fs =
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

static void translate(GLfloat *m, GLfloat x, GLfloat y, GLfloat z)
{
    GLfloat t[16] = { 1, 0, 0, 0,  0, 1, 0, 0,  0, 0, 1, 0,  x, y, z, 1 };
    multiply(m, t);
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

static void transpose(GLfloat *m)
{
    GLfloat t[16] = {
        m[0], m[4], m[8],  m[12],
        m[1], m[5], m[9],  m[13],
        m[2], m[6], m[10], m[14],
        m[3], m[7], m[11], m[15]
    };
    memcpy(m, t, sizeof(t));
}

static void invert(GLfloat *m)
{
    GLfloat t[16];
    identity(t);
    t[12] = -m[12]; t[13] = -m[13]; t[14] = -m[14];
    m[12] = m[13] = m[14] = 0;
    transpose(m);
    multiply(m, t);
}

static void perspective(GLfloat *m, GLfloat fovy, GLfloat aspect, GLfloat z_near, GLfloat z_far)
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

static void look_at(GLfloat *m, GLfloat eye_x, GLfloat eye_y, GLfloat eye_z,
                    GLfloat center_x, GLfloat center_y, GLfloat center_z,
                    GLfloat up_x, GLfloat up_y, GLfloat up_z)
{
    GLfloat f[3], s[3], u[3];
    GLfloat f_len, s_len;

    f[0] = center_x - eye_x;
    f[1] = center_y - eye_y;
    f[2] = center_z - eye_z;
    f_len = sqrtf(f[0]*f[0] + f[1]*f[1] + f[2]*f[2]);
    if (f_len == 0.0f) f_len = 1.0f;
    f[0] /= f_len; f[1] /= f_len; f[2] /= f_len;

    s[0] = f[1]*up_z - f[2]*up_y;
    s[1] = f[2]*up_x - f[0]*up_z;
    s[2] = f[0]*up_y - f[1]*up_x;
    s_len = sqrtf(s[0]*s[0] + s[1]*s[1] + s[2]*s[2]);
    if (s_len == 0.0f) s_len = 1.0f;
    s[0] /= s_len; s[1] /= s_len; s[2] /= s_len;

    u[0] = s[1]*f[2] - s[2]*f[1];
    u[1] = s[2]*f[0] - s[0]*f[2];
    u[2] = s[0]*f[1] - s[1]*f[0];

    GLfloat look_at_mat[16] = {
        s[0], u[0], -f[0], 0,
        s[1], u[1], -f[1], 0,
        s[2], u[2], -f[2], 0,
        -(s[0]*eye_x + s[1]*eye_y + s[2]*eye_z),
        -(u[0]*eye_x + u[1]*eye_y + u[2]*eye_z),
        f[0]*eye_x + f[1]*eye_y + f[2]*eye_z,
        1
    };

    memcpy(m, look_at_mat, sizeof(look_at_mat));
}

/* ------------------------------------------------------------------ *
 * Bezier patch tessellation.
 * ------------------------------------------------------------------ */
static void bernstein(float t, float b[4])
{
    float mt = 1.0f - t;
    b[0] = mt * mt * mt;
    b[1] = 3.0f * t * mt * mt;
    b[2] = 3.0f * t * t * mt;
    b[3] = t * t * t;
}

static void bernstein_d(float t, float d[4])
{
    float mt = 1.0f - t;
    d[0] = -3.0f * mt * mt;
    d[1] = 3.0f * mt * mt - 6.0f * t * mt;
    d[2] = 6.0f * t * mt - 3.0f * t * t;
    d[3] = 3.0f * t * t;
}

/* Evaluate one bicubic Bezier patch at (u,v); write position and the unit
 * surface normal (cross product of the u and v tangents). */
static void eval_patch(const int* pidx, float u, float v, float pos[3], float nrm[3])
{
    float bu[4], bv[4], du[4], dv[4];
    bernstein(u, bu);
    bernstein(v, bv);
    bernstein_d(u, du);
    bernstein_d(v, dv);

    float px = 0, py = 0, pz = 0;
    float tu_x = 0, tu_y = 0, tu_z = 0;   /* dS/du */
    float tv_x = 0, tv_y = 0, tv_z = 0;   /* dS/dv */

    int i, j;
    for (i = 0; i < 4; i++) {
        for (j = 0; j < 4; j++) {
            const GLfloat* cp = cpdata[pidx[i * 4 + j] - 1];
            float w  = bu[i] * bv[j];
            float wu = du[i] * bv[j];
            float wv = bu[i] * dv[j];
            px += w * cp[0];  py += w * cp[1];  pz += w * cp[2];
            tu_x += wu * cp[0]; tu_y += wu * cp[1]; tu_z += wu * cp[2];
            tv_x += wv * cp[0]; tv_y += wv * cp[1]; tv_z += wv * cp[2];
        }
    }

    pos[0] = px; pos[1] = py; pos[2] = pz;

    float nx = tu_y * tv_z - tu_z * tv_y;
    float ny = tu_z * tv_x - tu_x * tv_z;
    float nz = tu_x * tv_y - tu_y * tv_x;
    float len = sqrtf(nx*nx + ny*ny + nz*nz);
    if (len > 1e-8f) {
        nx /= len; ny /= len; nz /= len;
    } else {
        nx = 0; ny = 0; nz = 1.0f;
    }
    nrm[0] = nx; nrm[1] = ny; nrm[2] = nz;
}

static GLfloat* emit_vert(GLfloat* v, const float* pos, const float* nrm)
{
    v[0] = pos[0]; v[1] = pos[1]; v[2] = pos[2];
    v[3] = nrm[0]; v[4] = nrm[1]; v[5] = nrm[2];
    return v + 6;
}

static void build_teapot(void)
{
    const int G = TEAPOT_GRID;
    const int per_patch = G * G * 2 * 3;      /* triangles * 3 verts */
    const int total = NPATCH * per_patch;

    teapot.vertices = (GLfloat*)malloc(total * 6 * sizeof(GLfloat));
    if (teapot.vertices == NULL) {
        slog("build_teapot: out of memory\n");
        return;
    }

    /* Per-patch lattice of positions/normals (reused for every patch). */
    static float lat_pos[(TEAPOT_GRID + 1) * (TEAPOT_GRID + 1)][3];
    static float lat_nrm[(TEAPOT_GRID + 1) * (TEAPOT_GRID + 1)][3];

    GLfloat* v = teapot.vertices;
    int p, a, b;
    for (p = 0; p < NPATCH; p++) {
        const int* pidx = patches[p];
        teapot.patch_first[p] = (int)(v - teapot.vertices) / 6;

        for (a = 0; a <= G; a++) {
            float u = (float)a / (float)G;
            for (b = 0; b <= G; b++) {
                float w = (float)b / (float)G;
                int idx = a * (G + 1) + b;
                eval_patch(pidx, u, w, lat_pos[idx], lat_nrm[idx]);
            }
        }

        for (a = 0; a < G; a++) {
            for (b = 0; b < G; b++) {
                int i00 = a * (G + 1) + b;
                int i10 = (a + 1) * (G + 1) + b;
                int i01 = a * (G + 1) + b + 1;
                int i11 = (a + 1) * (G + 1) + b + 1;

                v = emit_vert(v, lat_pos[i00], lat_nrm[i00]);
                v = emit_vert(v, lat_pos[i10], lat_nrm[i10]);
                v = emit_vert(v, lat_pos[i11], lat_nrm[i11]);

                v = emit_vert(v, lat_pos[i00], lat_nrm[i00]);
                v = emit_vert(v, lat_pos[i11], lat_nrm[i11]);
                v = emit_vert(v, lat_pos[i01], lat_nrm[i01]);
            }
        }

        teapot.patch_count[p] = (int)(v - teapot.vertices) / 6 - teapot.patch_first[p];
    }

    teapot.nvertices = (int)(v - teapot.vertices) / 6;

    /* CPU colour buffer, recomputed every frame by compute_colors(). */
    teapot.colors = (GLfloat*)malloc((size_t)teapot.nvertices * 4 * sizeof(GLfloat));
    if (teapot.colors == NULL) {
        slog("build_teapot: out of memory (colours)\n");
        return;
    }

    /* Static vec4 position VBO (x,y,z,1) built from the interleaved pos+normal. */
    {
        GLfloat *pos4 = (GLfloat*)malloc((size_t)teapot.nvertices * 4 * sizeof(GLfloat));
        int i;
        if (pos4 == NULL) {
            slog("build_teapot: out of memory (positions)\n");
            return;
        }
        for (i = 0; i < teapot.nvertices; ++i) {
            pos4[i*4+0] = teapot.vertices[i*6+0];
            pos4[i*4+1] = teapot.vertices[i*6+1];
            pos4[i*4+2] = teapot.vertices[i*6+2];
            pos4[i*4+3] = 1.0f;
        }
        glGenBuffers(1, &teapot.pos_vbo);
        glBindBuffer(GL_ARRAY_BUFFER, teapot.pos_vbo);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)teapot.nvertices * 4 * sizeof(GLfloat),
                     pos4, GL_STATIC_DRAW);
        free(pos4);
    }

    /* Dynamic vec4 colour VBO; storage allocated here, filled each frame. */
    glGenBuffers(1, &teapot.color_vbo);
    glBindBuffer(GL_ARRAY_BUFFER, teapot.color_vbo);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)teapot.nvertices * 4 * sizeof(GLfloat),
                 NULL, GL_STREAM_DRAW);

    if (teapot.pos_vbo == 0 || teapot.color_vbo == 0)
        slog("build_teapot: glGenBuffers failed\n");
}

/* Transform a point (w=1) by a column-major mat4, mirroring mult_m4_v4. */
static void xform_point(const GLfloat *m, GLfloat x, GLfloat y, GLfloat z, GLfloat out[3])
{
    out[0] = m[0]*x + m[4]*y + m[8]*z  + m[12];
    out[1] = m[1]*x + m[5]*y + m[9]*z  + m[13];
    out[2] = m[2]*x + m[6]*y + m[10]*z + m[14];
}

/* Exponent-48 power by repeated squaring (48 == 32 + 16), matching the former
 * vertex shader's fpow and avoiding libm powf on the embedded target. */
static float fpow48(float x)
{
    float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4, x16 = x8 * x8, x32 = x16 * x16;
    return x32 * x16;
}

static void norm3(const float *v, float *o)
{
    float len = sqrtf(v[0]*v[0] + v[1]*v[1] + v[2]*v[2]);
    if (len < 1e-8f) { o[0] = 0.0f; o[1] = 0.0f; o[2] = 0.0f; return; }
    o[0] = v[0]/len; o[1] = v[1]/len; o[2] = v[2]/len;
}

/* Per-vertex two-sided Blinn-Phong in eye space against a positional light,
 * reproducing the former GLSL vertex shader exactly (uShade = ambient 0.22,
 * diffuse 0.78, specular 1.0; material 0.85/0.32/0.20).  The result is written
 * to teapot.colors as vec4 RGBA and uploaded as a colour attribute, so the
 * vertex shader becomes a trivial passthrough that libGLESv2 runs natively. */
static void compute_colors(const GLfloat *model_view, const GLfloat *normal_matrix,
                           const GLfloat *light_eye)
{
    const float mat[3] = { 0.85f, 0.32f, 0.20f };
    const float amb = 0.22f, dif = 0.78f, spc = 1.0f;
    int i;
    if (teapot.vertices == NULL || teapot.colors == NULL) return;
    for (i = 0; i < teapot.nvertices; ++i) {
        const GLfloat *v = teapot.vertices + (size_t)i * 6;
        GLfloat ep[3], ne[3], V[3], Ld[3], L[3], H[3], neg[3];
        float diff, ndoth, ndotv, spec;
        int c;

        xform_point(model_view, v[0], v[1], v[2], ep);          /* eye position */
        ne[0] = normal_matrix[0]*v[3] + normal_matrix[4]*v[4] + normal_matrix[8]*v[5];
        ne[1] = normal_matrix[1]*v[3] + normal_matrix[5]*v[4] + normal_matrix[9]*v[5];
        ne[2] = normal_matrix[2]*v[3] + normal_matrix[6]*v[4] + normal_matrix[10]*v[5];
        norm3(ne, ne);                                          /* eye normal */

        neg[0] = -ep[0]; neg[1] = -ep[1]; neg[2] = -ep[2];      /* eye at origin */
        norm3(neg, V);

        ndotv = ne[0]*V[0] + ne[1]*V[1] + ne[2]*V[2];           /* two-sided flip */
        if (ndotv < 0.0f) { ne[0] = -ne[0]; ne[1] = -ne[1]; ne[2] = -ne[2]; }

        Ld[0] = light_eye[0] - ep[0];                           /* positional light */
        Ld[1] = light_eye[1] - ep[1];
        Ld[2] = light_eye[2] - ep[2];
        norm3(Ld, L);

        diff = ne[0]*L[0] + ne[1]*L[1] + ne[2]*L[2];
        if (diff < 0.0f) diff = 0.0f;

        H[0] = L[0] + V[0]; H[1] = L[1] + V[1]; H[2] = L[2] + V[2];
        norm3(H, H);
        ndoth = ne[0]*H[0] + ne[1]*H[1] + ne[2]*H[2];
        if (ndoth < 0.0f) ndoth = 0.0f;
        spec = fpow48(ndoth);

        for (c = 0; c < 3; ++c) {
            float col = mat[c] * (amb + dif * diff) + spc * spec;
            if (col < 0.0f) col = 0.0f;
            if (col > 1.0f) col = 1.0f;
            teapot.colors[(size_t)i * 4 + c] = col;
        }
        teapot.colors[(size_t)i * 4 + 3] = 1.0f;
    }
}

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
        slog("teapot: shader compile failed: %s\n", log);
        glDeleteShader(sh);
        return 0;
    }
    return sh;
}

#ifdef PGL_G3D
/* The teapot's passthrough vertex shader carries no lighting uniforms, so the
 * engine's V3D geometry kernel declines it (see gles_engine_gpu_link) and it
 * renders on the native CPU gouraud fast-path - correct and fast on every
 * target, with no GPU dependency. */
#endif /* PGL_G3D */

/* TEMP timing diagnostic: accumulate per-stage microsecond sums over 1s and
 * write the per-frame averages to a device file (stdout is lost on exec). */
static uint64_t g_sum_draw = 0, g_sum_swap = 0, g_sum_compute = 0, g_sum_frame = 0;
static uint32_t g_tic_draw = 0, g_tic_swap = 0, g_tic_compute = 0, g_tic_frame = 0;
static inline uint32_t tic_now(void) { uint32_t lo; kernel_tic32(NULL, NULL, &lo); return lo; }

static void draw_teapot(void)
{
    GLfloat view[16];
    GLfloat model_view[16];
    GLfloat normal_matrix[16];
    GLfloat mvp[16];

    /* ImGui leaves its own shader program bound after RenderDrawData (the GLES2
     * backend restores only the viewport/scissor/buffer/enable-cap state), so the
     * scene program is re-bound here every frame before drawing the teapot. */
    glUseProgram(program);

    glClearColor(0.05f, 0.06f, 0.09f, 0x88 / 255.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    /* Camera orbits the teapot at a fixed radius, looking at the origin. */
    float dist = 9.0f;
    float elev = camera_elev * M_PI / 180.0f;
    float azim = camera_angle * M_PI / 180.0f;
    float cam_y = dist * sinf(elev);
    float r = dist * cosf(elev);
    float cam_x = r * sinf(azim);
    float cam_z = r * cosf(azim);
    look_at(view, cam_x, cam_y, cam_z, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f);

    /* Model transform: spin the teapot about its own up axis, reorient the
     * data's +Z (lid direction) to world +Y, then drop it to be centred. */
    memcpy(model_view, view, sizeof(model_view));
    translate(model_view, 0.0f, -1.3f, 0.0f);
    rotate(model_view, -90.0f, 1.0f, 0.0f, 0.0f);
    rotate(model_view, spin_angle, 0.0f, 0.0f, 1.0f);

    memcpy(mvp, projection_matrix, sizeof(mvp));
    multiply(mvp, model_view);

    memcpy(normal_matrix, model_view, sizeof(normal_matrix));
    invert(normal_matrix);
    transpose(normal_matrix);

    /* World-fixed light transformed into eye space so highlights sweep across
     * the surface as the teapot spins and the camera orbits. */
    GLfloat le[3];
    xform_point(view, 6.0f, 8.0f, 10.0f, le);

    if (teapot.pos_vbo == 0 || teapot.color_vbo == 0 ||
        teapot.vertices == NULL || teapot.colors == NULL)
        return;

    /* Light every vertex on the CPU (Blinn-Phong, formerly the vertex shader)
     * and refresh the dynamic colour VBO; the trivial passthrough VS then runs
     * on libGLESv2's native gouraud fast-path instead of the GLSL interpreter. */
    g_tic_compute = tic_now();
    compute_colors(model_view, normal_matrix, le);
    g_sum_compute += (uint32_t)(tic_now() - g_tic_compute);

    glUniformMatrix4fv(loc_mvp, 1, GL_FALSE, mvp);

    glBindBuffer(GL_ARRAY_BUFFER, teapot.color_vbo);
    glBufferSubData(GL_ARRAY_BUFFER, 0,
                    (GLsizeiptr)teapot.nvertices * 4 * sizeof(GLfloat),
                    teapot.colors);

    glBindBuffer(GL_ARRAY_BUFFER, teapot.pos_vbo);
    glVertexAttribPointer(attr_pos, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), 0);
    glEnableVertexAttribArray(attr_pos);
    glBindBuffer(GL_ARRAY_BUFFER, teapot.color_vbo);
    glVertexAttribPointer(attr_color, 4, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat), 0);
    glEnableVertexAttribArray(attr_color);

    /* The patches are laid out back-to-back in the shared VBOs, so the whole
     * mesh goes out in ONE glDrawArrays - one GPU dispatch per frame, matching
     * vkteapot's single vkCmdDraw. Per-patch draws cost 32 staging+dispatch
     * round trips for the same triangles (PGL_G3D_MAX_VERTS=32768 covers the
     * 19200-vertex mesh). */
    glDrawArrays(GL_TRIANGLES, 0, teapot.nvertices);

    glDisableVertexAttribArray(attr_color);
    glDisableVertexAttribArray(attr_pos);
}

static void init_imgui(void);

static void init_teapot(void)
{
    GLuint vs, fs;
    GLint ok = 0;

    glEnable(GL_DEPTH_TEST);
    /* Culling left disabled: the tessellated patches are lit two-sided. */

    vs = compile_shader(GL_VERTEX_SHADER, teapot_vs);
    fs = compile_shader(GL_FRAGMENT_SHADER, teapot_fs);
    program = glCreateProgram();
    glAttachShader(program, vs);
    glAttachShader(program, fs);
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[512];
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        slog("teapot: program link failed: %s\n", log);
        return;
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    glUseProgram(program);

    loc_mvp = glGetUniformLocation(program, "uMVP");
    /* libGLESv2 ignores glBindAttribLocation, so query the linked locations
     * rather than assuming 0/1 (they come out in declaration order here). */
    attr_pos   = glGetAttribLocation(program, "aPosition");
    attr_color = glGetAttribLocation(program, "aColor");
    if (attr_pos < 0 || attr_color < 0) {
        slog("teapot: attribute location query failed\n");
        return;
    }

    perspective(projection_matrix, 45.0f, (GLfloat)win_width / (GLfloat)win_height, 0.5f, 100.0f);
    glViewport(0, 0, win_width, win_height);

    build_teapot();

    if (!g_nohud)
        init_imgui();
}

static void reshape(int width, int height)
{
    if (width <= 0 || height <= 0)
        return;

    win_width = width;
    win_height = height;

    glViewport(0, 0, width, height);
    perspective(projection_matrix, 45.0f, (GLfloat)width / (GLfloat)height, 0.5f, 100.0f);
}

static int fps = 0;
static int count = 0;
static uint32_t last_tic = 0;
static uint32_t last_frame_tic = 0;
/* Optional FPS log path from argv[1]: the EwokOS ssh exec channel does not
 * forward stdout, so on-device FPS is measured by having the app write it to a
 * file itself (fetched back separately).  NULL on a normal desktop launch. */
static const char* g_fpslog = NULL;

static void update_fps(void)
{
    uint32_t low;
    kernel_tic32(NULL, NULL, &low);
    if (last_tic == 0 || (low - last_tic) >= 1000000) {
        last_tic = low;
        fps = count;
        /* TEMP timing diagnostic: per-frame stage averages over the last 1s. */
        if (count > 0) {
            FILE* tf = fopen("/home/root/tpot_timing.txt", "w");
            if (tf) {
                fprintf(tf, "draw=%.2fms swap=%.2fms compute=%.2fms frame=%.2fms n=%d\n",
                        (double)g_sum_draw / count / 1000.0,
                        (double)g_sum_swap / count / 1000.0,
                        (double)g_sum_compute / count / 1000.0,
                        (double)g_sum_frame / count / 1000.0, count);
                fclose(tf);
            }
        }
        g_sum_draw = g_sum_swap = g_sum_compute = g_sum_frame = 0;
        count = 0;
        if (g_fpslog) {
            FILE* fp = fopen(g_fpslog, "w");
            if (fp) { fprintf(fp, "%d\n", fps); fclose(fp); }
        }
    }
    count++;
}

/* ------------------------------------------------------------------ *
 * Dear ImGui overlay: the FPS / GPU-vs-CPU readout is presented as a
 * small draggable ImGui window drawn on top of the teapot (replacing the
 * old glcommon bitmap HUD).  ImGui is C++ and renders through the GLES2
 * backend; xwin mouse/keyboard events are forwarded to it so the window
 * stays interactive, and ESC still quits like the other opengl demos.
 * ------------------------------------------------------------------ */
static int  mouse_x = 0, mouse_y = 0;
static bool mouse_buttons[3] = { false, false, false };    /* left, right, mid */
static bool key_ctrl = false, key_shift = false, key_alt = false, key_super = false;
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

/* Map an EwokOS key code to the matching ImGuiKey (same table as imgui_demo). */
static ImGuiKey KeyCodeToImGuiKey(int keycode)
{
    switch (keycode) {
        case 9:   return ImGuiKey_Tab;
        case 27:  return ImGuiKey_Escape;
        case 13:  return ImGuiKey_Enter;
        case 8:   return ImGuiKey_Backspace;
        case 127: return ImGuiKey_Delete;
        case 32:  return ImGuiKey_Space;
        case 276: return ImGuiKey_LeftArrow;
        case 275: return ImGuiKey_RightArrow;
        case 273: return ImGuiKey_UpArrow;
        case 274: return ImGuiKey_DownArrow;
        case 278: return ImGuiKey_Home;
        case 279: return ImGuiKey_End;
        case 280: return ImGuiKey_PageUp;
        case 281: return ImGuiKey_PageDown;
        case 277: return ImGuiKey_Insert;
        case '0': return ImGuiKey_0;
        case '1': return ImGuiKey_1;
        case '2': return ImGuiKey_2;
        case '3': return ImGuiKey_3;
        case '4': return ImGuiKey_4;
        case '5': return ImGuiKey_5;
        case '6': return ImGuiKey_6;
        case '7': return ImGuiKey_7;
        case '8': return ImGuiKey_8;
        case '9': return ImGuiKey_9;
        case 'a': case 'A': return ImGuiKey_A;
        case 'b': case 'B': return ImGuiKey_B;
        case 'c': case 'C': return ImGuiKey_C;
        case 'd': case 'D': return ImGuiKey_D;
        case 'e': case 'E': return ImGuiKey_E;
        case 'f': case 'F': return ImGuiKey_F;
        case 'g': case 'G': return ImGuiKey_G;
        case 'h': case 'H': return ImGuiKey_H;
        case 'i': case 'I': return ImGuiKey_I;
        case 'j': case 'J': return ImGuiKey_J;
        case 'k': case 'K': return ImGuiKey_K;
        case 'l': case 'L': return ImGuiKey_L;
        case 'm': case 'M': return ImGuiKey_M;
        case 'n': case 'N': return ImGuiKey_N;
        case 'o': case 'O': return ImGuiKey_O;
        case 'p': case 'P': return ImGuiKey_P;
        case 'q': case 'Q': return ImGuiKey_Q;
        case 'r': case 'R': return ImGuiKey_R;
        case 's': case 'S': return ImGuiKey_S;
        case 't': case 'T': return ImGuiKey_T;
        case 'u': case 'U': return ImGuiKey_U;
        case 'v': case 'V': return ImGuiKey_V;
        case 'w': case 'W': return ImGuiKey_W;
        case 'x': case 'X': return ImGuiKey_X;
        case 'y': case 'Y': return ImGuiKey_Y;
        case 'z': case 'Z': return ImGuiKey_Z;
        case 282: return ImGuiKey_F1;
        case 283: return ImGuiKey_F2;
        case 284: return ImGuiKey_F3;
        case 285: return ImGuiKey_F4;
        case 286: return ImGuiKey_F5;
        case 287: return ImGuiKey_F6;
        case 288: return ImGuiKey_F7;
        case 289: return ImGuiKey_F8;
        case 290: return ImGuiKey_F9;
        case 291: return ImGuiKey_F10;
        case 292: return ImGuiKey_F11;
        case 293: return ImGuiKey_F12;
        case ',': return ImGuiKey_Comma;
        case '.': return ImGuiKey_Period;
        case '/': return ImGuiKey_Slash;
        case ';': return ImGuiKey_Semicolon;
        case '\'': return ImGuiKey_Apostrophe;
        case '[': return ImGuiKey_LeftBracket;
        case ']': return ImGuiKey_RightBracket;
        case '-': return ImGuiKey_Minus;
        case '=': return ImGuiKey_Equal;
        case '`': return ImGuiKey_GraveAccent;
        default:  return ImGuiKey_None;
    }
}

/* Build one ImGui frame: forward input, then lay out the stats window.  `gpu`
 * is the route the teapot program used this frame, queried while it was bound. */
static void process_imgui_frame(int gpu)
{
    ImGuiIO& io = ImGui::GetIO();

    io.DisplaySize  = ImVec2((float)win_width, (float)win_height);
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
    io.KeyCtrl      = key_ctrl;
    io.KeyShift     = key_shift;
    io.KeyAlt       = key_alt;
    io.KeySuper     = key_super;

    ImGui_ImplGLES2_NewFrame();
    ImGui::NewFrame();

    if (g_show_ui) {
        ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(0.55f);
        ImGui::Begin("Teapot", NULL,
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Text("FPS: %d", fps);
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

static void render_frame(void)
{
    EGLint w = 0, h = 0;
    EGLint rw = 0, rh = 0;
    uint32_t current_tic;
    float dt;
    int gpu;

    eglQuerySurface(egl_dpy, egl_surf, EGL_WIDTH, &w);
    eglQuerySurface(egl_dpy, egl_surf, EGL_HEIGHT, &h);
    if (w > 0 && h > 0) { scr_width = w; scr_height = h; }
    /* Drive the GL viewport / projection from the render size so it matches the
     * surface the engine actually renders into (== window size off qcom8gen3). */
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_WIDTH_EWOK, &rw);
    eglQuerySurface(egl_dpy, egl_surf, EGL_RENDER_HEIGHT_EWOK, &rh);
    if (rw > 0 && rh > 0 && (rw != win_width || rh != win_height))
        reshape(rw, rh);

    kernel_tic32(NULL, NULL, &current_tic);
    if (last_frame_tic == 0)
        last_frame_tic = current_tic;
    dt = (current_tic - last_frame_tic) / 1000000.0f;
    last_frame_tic = current_tic;
    if (dt > 0.1f) dt = 0.1f;

    /* Continuous angle change: teapot spins, camera orbits. */
    spin_angle += 45.0f * dt;
    if (spin_angle >= 360.0f) spin_angle -= 360.0f;
    camera_angle += 20.0f * dt;
    if (camera_angle >= 360.0f) camera_angle -= 360.0f;

    g_tic_frame = tic_now();
    g_tic_draw = tic_now();
    draw_teapot();
    g_sum_draw += (uint32_t)(tic_now() - g_tic_draw);

    /* Query the GPU/CPU route while the teapot program is still bound: the
     * engine reports the currently-bound program and ImGui binds its own next.
     * The readout is then presented as a Dear ImGui window drawn on top. */
    gpu = glGpuActiveEWOK();
    if (!g_nohud) {
        process_imgui_frame(gpu);
        ImGui::Render();
        ImGui_ImplGLES2_RenderDrawData(ImGui::GetDrawData());
    }

    g_tic_swap = tic_now();
    eglSwapBuffers(egl_dpy, egl_surf);
    g_sum_swap += (uint32_t)(tic_now() - g_tic_swap);
    g_sum_frame += (uint32_t)(tic_now() - g_tic_frame);
    update_fps();
}

static void on_event(xwin_t* xwin, xevent_t* ev)
{
    if (g_nohud) {
        if (ev->type == XEVT_IM && ev->value.im.value == 27 &&
            ev->state == XIM_STATE_PRESS)
            xwin_close(xwin);
        return;
    }
    ImGuiIO& io = ImGui::GetIO();

    if (ev->type == XEVT_IM) {
        int key = ev->value.im.value;
        int32_t state = ev->state;                 /* XIM_STATE_PRESS/RELEASE */

        key_shift = (ev->value.im.shift != 0);
        key_ctrl  = (ev->value.im.ctrl  != 0);

        /* ESC (27) quits, matching the other opengl demos. */
        if (key == 27 && state == XIM_STATE_PRESS) {
            xwin_close(xwin);
            return;
        }

        ImGuiKey ik = KeyCodeToImGuiKey(key);
        if (ik != ImGuiKey_None)
            io.AddKeyEvent(ik, state == XIM_STATE_PRESS);
        if (state == XIM_STATE_PRESS && key >= 32 && key < 127)
            io.AddInputCharacter(key);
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
            /* a clean tap (CLICK, not a drag) outside the HUD toggles the
             * overlay; when hidden, WantCaptureMouse is false everywhere so
             * the next tap brings it back */
            if (state == MOUSE_STATE_CLICK && !io.WantCaptureMouse)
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
    if (argc > 1) g_fpslog = argv[1];   /* optional FPS log path (see g_fpslog) */
    if (argc > 3) { win_width = atoi(argv[2]); win_height = atoi(argv[3]);
                    scr_width = win_width; scr_height = win_height; }
    if (argc > 4 && strcmp(argv[4], "nohud") == 0) g_nohud = 1;

    x_init(&x, NULL);
    x.on_loop = loop;

    xwin = xwin_open(&x, -1, 32, 32, win_width, win_height, "Teapot", XWIN_STYLE_NORMAL);
    if (!xwin) {
        printf("Failed to open window\n");
        return 1;
    }
    xwin->on_event = on_event;
    xwin_set_alpha(xwin, true);

    /* libEGL owns on_repaint/on_resize once the window surface is created. */
    if (!init_egl(xwin)) {
        printf("Failed to initialize EGL\n");
        return 1;
    }

    init_teapot();

    xwin_set_visible(xwin, true);
    x_run(&x, xwin);

    if (!g_nohud) {
        ImGui_ImplGLES2_Shutdown();
        ImGui::DestroyContext();
    }

    xwin_destroy(xwin);
    eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(egl_dpy, egl_surf);
    eglDestroyContext(egl_dpy, egl_ctx);
    eglTerminate(egl_dpy);
    if (teapot.vertices != NULL)
        free(teapot.vertices);
    if (teapot.colors != NULL)
        free(teapot.colors);

    return 0;
}
