/*
 * neon_jit.c - executable-memory loader for the NEON shader JIT.
 *
 * EwokOS: the kernel's W^X user-mapping window (SYS_MMAP_ANON / SYS_MPROTECT,
 * the same mechanism dlopen uses for plugin text) plus SYS_CACHE_SYNC, which
 * cleans the D-cache to PoU and broadcasts an I-cache invalidate - EL0 cannot
 * run DC CIVAC / IC IVAU itself.  Sequence: map RW -> copy+patch code ->
 * mprotect RX -> cache sync -> entry.
 *
 * Host harness (macOS arm64 / Linux aarch64): POSIX mmap/mprotect; macOS needs
 * MAP_JIT + pthread_jit_write_protect_np around the write window.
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

/* movz/movk x16, #imm16, lsl {0,16,32,48} - the 4-word absolute-address
 * sequence the emitter reserves before each helper blr x16. */
static void
patch_movz64(uint32_t *w, uint64_t addr)
{
   w[0] = 0xD2800000u | (((addr >>  0) & 0xFFFFu) << 5) | 16u; /* movz lsl 0  */
   w[1] = 0xF2A00000u | (((addr >> 16) & 0xFFFFu) << 5) | 16u; /* movk lsl 16 */
   w[2] = 0xF2C00000u | (((addr >> 32) & 0xFFFFu) << 5) | 16u; /* movk lsl 32 */
   w[3] = 0xF2E00000u | (((addr >> 48) & 0xFFFFu) << 5) | 16u; /* movk lsl 48 */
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
      if (relocs[i].word_offset + 4u > code_words ||
          relocs[i].helper >= SJIT_HLP_COUNT) {
         sys_munmap(mem, size);
         return NULL;
      }
      void *fn = sjit_helper_addr(relocs[i].helper);
      patch_movz64((uint32_t *)mem + relocs[i].word_offset, (uint64_t)(uintptr_t)fn);
   }

   if (sys_mprotect(mem, size, PROT_READ | PROT_EXEC) != 0) {
      sys_munmap(mem, size);
      return NULL;
   }
   if (sys_cache_sync(mem, size) != 0) {
      sys_munmap(mem, size);
      return NULL;
   }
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
      if (relocs[i].word_offset + 4u > code_words ||
          relocs[i].helper >= SJIT_HLP_COUNT) {
#if defined(__APPLE__)
         pthread_jit_write_protect_np(1);
#endif
         munmap(mem, size);
         return NULL;
      }
      void *fn = sjit_helper_addr(relocs[i].helper);
      patch_movz64((uint32_t *)mem + relocs[i].word_offset, (uint64_t)(uintptr_t)fn);
   }
#if defined(__APPLE__)
   pthread_jit_write_protect_np(1);
#endif

   if (mprotect(mem, size, PROT_READ | PROT_EXEC) != 0) {
      munmap(mem, size);
      return NULL;
   }
   __builtin___clear_cache((char *)mem, (char *)mem + size);
   return mem;
}

void
sjit_jit_free(void *entry, uint32_t code_words)
{
   if (entry)
      munmap(entry, jit_map_size(code_words));
}

#endif