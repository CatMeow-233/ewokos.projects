#version 450
/* Fullscreen coverage: the app stages a ~64px cell grid of clip-space corners
 * in a vertex buffer (two triangles per cell) so the GPU geom rasterizer gets
 * one workgroup per triangle instead of serialising the whole panel onto 64
 * lanes.  The FS reads only gl_FragCoord, so any tessellation of the viewport
 * is pixel-identical. */
layout(location = 0) in vec2 aPos;

void main()
{
    gl_Position = vec4(aPos, 0.0, 1.0);
}
