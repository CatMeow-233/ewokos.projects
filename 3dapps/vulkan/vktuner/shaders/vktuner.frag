#version 450
#extension GL_GOOGLE_include_directive : require
/*
 * vktuner - the Vulkan twin of projects/3dapps/opengl/tuner (Shadertoy cs2GWD,
 * "20221105_inercia intended one" by 0b5vr).
 *
 * res/image.glsl is the VERBATIM Image tab of the reference shader, byte-for-byte
 * identical to the OpenGL tuner's copy (shaders/gen_spirv.sh verifies its
 * SHA-256 against the OpenGL app's SOURCE_SHA256 before compiling).  Only two
 * host-side adaptations are applied here, each forced by a documented contract
 * of the EwokOS Vulkan device:
 *
 *  1. Fragment origin.  cpu_raster.c feeds gl_FragCoord top-left origin while
 *     Shadertoy's fragCoord is bottom-left (what the GLES interpreter hands the
 *     OpenGL tuner), so main() flips Y before calling the verbatim mainImage().
 *  2. Uniforms.  iResolution / iTime arrive through one std140 UBO (binding 0)
 *     instead of Shadertoy's built-in uniforms; iChannel0 is binding 1.
 *
 * The iChannel0 sampler contract needs NO emulation: the reference input is the
 * unavailable musicstream, approved as the silent 512x2 all-zero texture, so
 * LINEAR/REPEAT/CLAMP and the CPU interpreter's NEAREST+CLAMP texel fetch all
 * return the same 0.0.
 *
 * The raymarch loop bounds are NOT patched here: gen_spirv.sh writes a copy of
 * this file into .gen/ whose include points at the body it generated.  For the
 * default module that is the OpenGL tuner's own optimize() applied to
 * res/image.glsl (what its GPU route compiles) at the apply_march_budget()
 * defaults (primary 100 -> 32, shadow 30 -> 30); for the second embedded module
 * it is res/image.glsl unmodified at the 100/30 reference budget.
 */
layout(set = 0, binding = 0) uniform Params {
    vec3  uResolution;   /* offset 0  */
    float uTime;         /* offset 12 */
} P;
#define iResolution P.uResolution
#define iTime       P.uTime

layout(set = 0, binding = 1) uniform sampler2D iChannel0;

#include "../res/image.glsl"

/* ---- adaptation 1: bottom-left fragCoord for the verbatim mainImage ---- */
layout(location = 0) out vec4 outColor;

void main()
{
    vec2 fragCoord = vec2(gl_FragCoord.x, iResolution.y - gl_FragCoord.y);
    vec4 fragColor;
    mainImage(fragColor, fragCoord);
    /* alpha forced to one, exactly like the OpenGL tuner's wrapper */
    outColor = vec4(fragColor.rgb, 1.0);
}
