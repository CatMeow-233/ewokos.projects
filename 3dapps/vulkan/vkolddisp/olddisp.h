/*
 * olddisp.h - native port of the Shadertoy lc3BRn font engine
 * ("Improved 96-bit 8x12 Font", JoostAB, fork of Flyguy's Mt2GWD).
 *
 * Buffer A of the reference evaluates text() per pixel, but every glyph
 * stamps non-overlapping 8x12 sprites into a DOWN_SCALE=2 font grid, so
 * the whole pass reduces to stamping the same character sequence into a
 * coverage grid of (w+1)/2 x (h+1)/2 cells with values in {0,1,2}
 * (2 = GLOW).  The verbatim Buffer B + Image passes then run on the GPU /
 * SPIR-V interpreter reading this coverage as iChannel0 (see
 * shaders/vkolddisp.frag).
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef VKOLDDISP_H
#define VKOLDDISP_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* text modes, res/common.glsl */
#define OLDDISP_NORMAL    0x00
#define OLDDISP_INVERT    0x01
#define OLDDISP_UNDERLINE 0x02
#define OLDDISP_BLINVERT  0x04
#define OLDDISP_BLINK     0x08
#define OLDDISP_GLOW      0x10

typedef struct {
    int   width, height;   /* screen size in pixels                    */
    float itime;           /* iTime: only drives the blink/blinvert phase */
    float date[4];         /* iDate: year, month-1, day, secs since midnight */
} olddisp_frame;

/* One terminal cell: ASCII character plus the text modes to stamp it with. */
typedef struct {
    uint16_t ch;           /* ASCII 32..126 (anything else stamps as space) */
    uint8_t  mode;         /* OLDDISP_* bits                              */
} olddisp_cell;

/* Console frame: a rows x cols cell grid filling the screen. */
typedef struct {
    int   width, height;   /* screen size in pixels                    */
    float itime;           /* iTime: drives the blink/blinvert phase   */
    int   cols, rows;      /* terminal grid                            */
    const olddisp_cell *cells;  /* rows*cols, top-down                  */
    int   cursor_col, cursor_row;  /* grid cell to invert, <0 hides    */
} olddisp_term_frame;

/* font-grid dimensions for a given screen size */
int olddisp_font_w(int width);
int olddisp_font_h(int height);

/*
 * Render the coverage grid: olddisp_font_w(w) * olddisp_font_h(h) bytes,
 * cell values 0..2, Shadertoy orientation (row 0 = bottom of the screen).
 * This is the reference demo layout, kept for the pixel-exactness tests.
 */
void olddisp_render(const olddisp_frame *f, uint8_t *cov);

/*
 * Render the console coverage grid: the terminal cell grid from the top
 * of the screen down, cursor cell inverted.  Same coverage values and
 * orientation as olddisp_render().
 */
void olddisp_render_term(const olddisp_term_frame *f, uint8_t *cov);

/*
 * Expand the coverage grid into a window-sized bottom-up RGBA8 texture
 * (row 0 = bottom, matching the Vulkan upload convention used by the app).
 * Encoding is lossless: R = (col >= 1), G = (col >= 2), so the shader can
 * reconstruct the exact float coverage including GLOW's 2.0.
 */
void olddisp_encode(const olddisp_frame *f, const uint8_t *cov, uint8_t *rgba);

#ifdef __cplusplus
}
#endif

#endif