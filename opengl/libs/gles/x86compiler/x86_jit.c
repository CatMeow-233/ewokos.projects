/*
 * x86_jit.c - executable-memory loader for the x86-64 SSE2 shader JIT.
 *
 * Same loader contract as the aarch64 backend (the ABI is arch-neutral): map RW -> copy
 * code -> patch helper addresses -> switch to RX -> entry.  Differences
 * from aarch64:
 *   - code is a variable-length x86 byte stream packed little-endian into
 *     the uint32_t code[] container (code_words = ceil(bytes/4));
 *   - each reloc's word_offset is the BYTE offset of the 8-byte immediate
 *     of a `movabs r11, imm64` (49 BB) the emitter reserved before a
 *     `call r11` (41 FF D3); the loader writes the helper address there;
 *   - no instruction-cache maintenance: x86 I-fetch is coherent with
 *     stores, so SYS_CACHE_SYNC / __clear_cache are unnecessary.
 *
 * EwokOS: the kernel's all-arch anonymous-mapping window (SYS_MMAP_ANON /
 * SYS_MPROTECT, same mechanism dlopen uses).  Host harness (macOS x86_64
 * under Rosetta / Linux x86_64): POSIX mmap/mprotect; macOS needs MAP_JIT +
 * pthread_jit_write_protect_np around the write window.
 *
 * Platform-level, application-agnostic.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

#include "shaderjit_abi.h"

#define JIT_PAGE 4096u

static uint32_t
jit_map_size(uint32_t code_words)
{
   uint32_t bytes = code_words * 4u;
   return (bytes + JIT_PAGE - 1u) & ~(JIT_PAGE - 1u);
}

/* Write the absolute helper address into the movabs r11 immediate the
 * emitter left as a placeholder (reloc byte offset points at the imm64). */
static void
patch_movabs64(uint8_t *p, uint64_t addr)
{
   memcpy(p, &addr, 8);
}

static int
reloc_valid(const sjit_reloc *r, uint32_t code_words)
{
   /* byte offset + 8 immediate bytes must stay inside the packed stream */
   return r->word_offset + 8u <= code_words * 4u &&
          r->helper < SJIT_HLP_COUNT;
}

#if defined(__ewokos__)

#include <ewoksys/sys.h>
#include <sys/mman.h>

void *
sjit_jit_load(const uint32_t *code, uint32_t code_words,
              const sjit_reloc *relocs, uint32_t num_relocs)
{
   if (!code || code_words == 0)
      return NULL;
   uint32_t size = jit_map_size(code_words);

   void *mem = sys_mmap_anon(size, PROT_READ | PROT_WRITE);
   if (!mem)
      return NULL;

   memcpy(mem, code, (size_t)code_words * 4u);
   for (uint32_t i = 0; i < num_relocs; i++) {
      if (!reloc_valid(&relocs[i], code_words)) {
         sys_munmap(mem, size);
         return NULL;
      }
      void *fn = sjit_helper_addr(relocs[i].helper);
      patch_movabs64((uint8_t *)mem + relocs[i].word_offset,
                     (uint64_t)(uintptr_t)fn);
   }

   if (sys_mprotect(mem, size, PROT_READ | PROT_EXEC) != 0) {
      sys_munmap(mem, size);
      return NULL;
   }
   /* x86: stores are coherent with instruction fetch; no cache sync. */
   return mem;
}

void
sjit_jit_free(void *entry, uint32_t code_words)
{
   if (entry)
      sys_munmap(entry, jit_map_size(code_words));
}

#else /* host harness */

#include <sys/mman.h>
#if defined(__APPLE__)
#include <pthread.h>
#endif

void *
sjit_jit_load(const uint32_t *code, uint32_t code_words,
              const sjit_reloc *relocs, uint32_t num_relocs)
{
   if (!code || code_words == 0)
      return NULL;
   size_t size = jit_map_size(code_words);

   int flags = MAP_PRIVATE | MAP_ANONYMOUS;
#if defined(__APPLE__)
   flags |= MAP_JIT;
#endif
   void *mem = mmap(NULL, size, PROT_READ | PROT_WRITE, flags, -1, 0);
   if (mem == MAP_FAILED)
      return NULL;

#if defined(__APPLE__)
   pthread_jit_write_protect_np(0);
#endif
   memcpy(mem, code, (size_t)code_words * 4u);
   for (uint32_t i = 0; i < num_relocs; i++) {
      if (!reloc_valid(&relocs[i], code_words)) {
#if defined(__APPLE__)
         pthread_jit_write_protect_np(1);
#endif
         munmap(mem, size);
         return NULL;
      }
      void *fn = sjit_helper_addr(relocs[i].helper);
      patch_movabs64((uint8_t *)mem + relocs[i].word_offset,
                     (uint64_t)(uintptr_t)fn);
   }
#if defined(__APPLE__)
   pthread_jit_write_protect_np(1);
#endif

   if (mprotect(mem, size, PROT_READ | PROT_EXEC) != 0) {
      munmap(mem, size);
      return NULL;
   }
   return mem;
}

void
sjit_jit_free(void *entry, uint32_t code_words)
{
   if (entry)
      munmap(entry, jit_map_size(code_words));
}

#endif