/* jitprobe - minimal on-target shader-JIT probe (aarch64 NEON / x86 SSE2).
 *
 * Compiles a trivial fullscreen fragment through the shared mesa frontend +
 * SIMD backend, loads it with sjit_jit_load (sys_mmap_anon RW -> sys_mprotect
 * RX on EwokOS) and executes a 7x3 compute dispatch, checking every pixel and
 * the guard words around the SSBO.  Verifies the kernel W^X path end to end
 * without any GL context or window system.  Prints "JITPROBE PASS/FAIL".
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "shaderjit.h"

int
main(void)
{
   struct pglc_program p;
   memset(&p, 0, sizeof p);
   const char *src =
      "precision highp float;"
      "void main(){gl_FragColor=vec4(gl_FragCoord.xy/8.0,gl_FragCoord.z,gl_FragCoord.w);}";
   if (!sjit_compile_compute(src, &p)) {
      printf("JITPROBE compile FAIL: %s\n", p.log);
      return 1;
   }
   struct pglc_stage *st = &p.stage[PGLC_STAGE_COMPUTE];
   uint32_t *u = calloc(st->uniform_blob_dwords, 4);
   int extent[2] = {7, 3};
   float zw[2] = {.25f, 1.f};
   uint32_t pixels[23];
   for (int i = 0; i < 23; ++i) pixels[i] = 0x12345678;
   for (unsigned i = 0; i < st->num_uniform_bindings; ++i) {
      struct pglc_uniform_binding *b = &st->uniform_bindings[i];
      memcpy(u + b->dword_offset,
             !strcmp(b->name, "sjit_extent") ? (void *)extent : (void *)zw, 8);
   }
   sjit_cs_kernel fn = (sjit_cs_kernel)sjit_jit_load(st->code, st->code_words,
                                                     NULL, 0);
   int bad = !fn;
   if (fn) {
      void *ssbo[1] = {pixels + 1};
      uint32_t ids[7] = {0, 0, 0, 0, 2, 3, 1};
      for (ids[1] = 0; ids[1] < 3; ++ids[1])
         for (ids[0] = 0; ids[0] < 2; ++ids[0])
            fn(u, ssbo, NULL, ids, 15);
      for (int y = 0; y < 3; ++y)
         for (int x = 0; x < 7; ++x) {
            unsigned r = (unsigned)((x + .5f) / 8 * 255 + .5f);
            unsigned g = (unsigned)((2.5f - y) / 8 * 255 + .5f);
            if (pixels[1 + y * 7 + x] != (0xff000040u | r << 16 | g << 8)) {
               bad++;
               printf("JITPROBE px x=%d y=%d got=%08x want=%08x\n",
                      x, y, pixels[1 + y * 7 + x],
                      0xff000040u | r << 16 | g << 8);
            }
         }
      if (pixels[0] != 0x12345678 || pixels[22] != 0x12345678) bad++;
      sjit_jit_free((void *)fn, st->code_words);
   }
   printf("JITPROBE %s (bad=%d, code_words=%u)\n",
          bad ? "FAIL" : "PASS", bad, st->code_words);
   free(u);
   sjit_program_free(&p);
   return bad ? 1 : 0;
}