/*
 * kudacc-rv - kudacc backend executable: .rvmeta sidecar -> RV64+RVV .rvk image.
 *
 * Consumes the .rvmeta sidecar emitted by codegen/rv_c.c (which embeds the
 * freestanding RV64/RVV C99 translation unit and per-kernel parameter records),
 * compiles it with a RISC-V cross-compiler (SpacemiT Clang 23 / GCC) and links
 * with ld.lld into a zero-relocation PIC code image (.text + .rodata at VA 0).
 * Then parses the ELF symbol table in-process to fill every kernel record's
 * entry_offset and writes the final .rvk binary image.
 *
 * SPDX-License-Identifier: MIT
 */
#include <errno.h>
#include <limits.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#include "codegen/rv_c.h"
#include "rvmeta_contract.h"
#include "rvk_image.h"

/* Minimal ELF64 definitions (self-contained for Linux & macOS hosts) */
#define EI_NIDENT 16
#define EM_RISCV  243
#define SHT_PROGBITS 1
#define SHT_SYMTAB   2
#define SHT_NOBITS   8
#define SHF_WRITE    0x1
#define SHF_ALLOC    0x2

typedef struct {
    uint8_t  e_ident[EI_NIDENT];
    uint16_t e_type;
    uint16_t e_machine;
    uint32_t e_version;
    uint64_t e_entry;
    uint64_t e_phoff;
    uint64_t e_shoff;
    uint32_t e_flags;
    uint16_t e_ehsize;
    uint16_t e_phentsize;
    uint16_t e_phnum;
    uint16_t e_shentsize;
    uint16_t e_shnum;
    uint16_t e_shstrndx;
} Elf64_Ehdr;

typedef struct {
    uint32_t sh_name;
    uint32_t sh_type;
    uint64_t sh_flags;
    uint64_t sh_addr;
    uint64_t sh_offset;
    uint64_t sh_size;
    uint32_t sh_link;
    uint32_t sh_info;
    uint64_t sh_addralign;
    uint64_t sh_entsize;
} Elf64_Shdr;

typedef struct {
    uint32_t st_name;
    uint8_t  st_info;
    uint8_t  st_other;
    uint16_t st_shndx;
    uint64_t st_value;
    uint64_t st_size;
} Elf64_Sym;

static void die(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "kudacc-rv: error: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    exit(1);
}

static uint8_t *read_file(const char *path, size_t *out_n)
{
    FILE *f = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    if (!f) die("cannot open %s: %s", path, strerror(errno));
    if (fseek(f, 0, SEEK_END) != 0) die("fseek failed: %s", path);
    sz = ftell(f);
    if (sz < 0) die("ftell failed: %s", path);
    rewind(f);
    buf = (uint8_t *)malloc((size_t)sz + 1);
    if (!buf) die("out of memory");
    if (sz > 0 && fread(buf, 1, (size_t)sz, f) != (size_t)sz)
        die("short read: %s", path);
    buf[sz] = 0;
    fclose(f);
    *out_n = (size_t)sz;
    return buf;
}

static void write_file(const char *path, const void *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    if (!f) die("cannot create %s: %s", path, strerror(errno));
    if (n > 0 && fwrite(data, 1, n, f) != n)
        die("short write: %s", path);
    fclose(f);
}

static int run_cmd(char *const argv[], int verbose)
{
    pid_t pid;
    int st, i;
    if (verbose) {
        fprintf(stderr, "#$");
        for (i = 0; argv[i]; i++) fprintf(stderr, " %s", argv[i]);
        fprintf(stderr, "\n");
    }
    pid = fork();
    if (pid < 0) return -1;
    if (pid == 0) {
        execvp(argv[0], argv);
        _exit(127);
    }
    if (waitpid(pid, &st, 0) < 0) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

static int tool_in_path(const char *name)
{
    const char *env = getenv("PATH");
    char cand[PATH_MAX];
    const char *s, *p;
    if (strchr(name, '/'))
        return access(name, X_OK) == 0;
    if (!env) return 0;
    for (s = env; ; s = p + 1) {
        size_t n;
        p = strchr(s, ':');
        n = p ? (size_t)(p - s) : strlen(s);
        if (n == 0) { cand[0] = '.'; cand[1] = 0; }
        else {
            if (n >= sizeof(cand) - 64) n = sizeof(cand) - 64;
            memcpy(cand, s, n);
            cand[n] = 0;
        }
        snprintf(cand + strlen(cand), sizeof(cand) - strlen(cand), "/%s", name);
        if (access(cand, X_OK) == 0) return 1;
        if (!p) break;
    }
    return 0;
}

static void pick_rv_tools(const char **cc_out, int *is_clang_out, const char **ld_out)
{
    const char *env_cc = getenv("KUDACC_RV_CC");
    const char *env_ld = getenv("KUDACC_RV_LD");

    if (env_cc && *env_cc) {
        *cc_out = env_cc;
        *is_clang_out = strstr(env_cc, "clang") != NULL;
    } else if (tool_in_path("riscv64-unknown-linux-gnu-clang")) {
        *cc_out = "riscv64-unknown-linux-gnu-clang";
        *is_clang_out = 1;
    } else if (tool_in_path("clang")) {
        *cc_out = "clang";
        *is_clang_out = 1;
    } else if (tool_in_path("riscv64-unknown-linux-gnu-gcc")) {
        *cc_out = "riscv64-unknown-linux-gnu-gcc";
        *is_clang_out = 0;
    } else if (tool_in_path("riscv64-unknown-elf-gcc")) {
        *cc_out = "riscv64-unknown-elf-gcc";
        *is_clang_out = 0;
    } else {
        die("no RISC-V cross-compiler found (set KUDACC_RV_CC)");
    }

    if (env_ld && *env_ld) {
        *ld_out = env_ld;
    } else if (tool_in_path("ld.lld")) {
        *ld_out = "ld.lld";
    } else if (tool_in_path("riscv64-unknown-linux-gnu-ld")) {
        *ld_out = "riscv64-unknown-linux-gnu-ld";
    } else if (tool_in_path("riscv64-unknown-elf-ld")) {
        *ld_out = "riscv64-unknown-elf-ld";
    } else {
        die("no RISC-V linker found (set KUDACC_RV_LD)");
    }
}

static uint32_t isa_flags_from_march(const char *march)
{
    uint32_t f = RVK_ISA_RV64GC;
    if (strstr(march, "gcv") || strstr(march, "_v") || strstr(march, "rv64imafdcv"))
        f |= RVK_ISA_RVV10;
    if (strstr(march, "zvfh"))
        f |= RVK_ISA_ZVFH;
    return f;
}

static const char *rvk_lds_text =
"OUTPUT_ARCH(riscv)\n"
"SECTIONS\n"
"{\n"
"    . = 0;\n"
"    .text : {\n"
"        *(.text .text.*)\n"
"    }\n"
"    . = ALIGN(16);\n"
"    .rodata : {\n"
"        *(.rodata .rodata.* .srodata .srodata.*)\n"
"    }\n"
"    /DISCARD/ : {\n"
"        *(.comment) *(.riscv.attributes) *(.eh_frame*) *(.note*)\n"
"    }\n"
"}\n";

/* Parse linked ELF64 at VA 0: extract flat PIC blob and entry offsets. */
static uint8_t *extract_elf_pic(const uint8_t *elf, size_t elf_n,
                                struct rvk_kernel_record *recs,
                                uint32_t nrecs, uint32_t *code_size_out)
{
    Elf64_Ehdr eh;
    const Elf64_Shdr *shdrs;
    const char *shstr = NULL;
    const Elf64_Sym *syms = NULL;
    uint32_t nsyms = 0;
    const char *strtab = NULL;
    size_t strtab_sz = 0;
    uint64_t max_end = 0;
    uint8_t *code;
    uint32_t i, ki;

    if (elf_n < sizeof(eh)) die("linked ELF too small");
    memcpy(&eh, elf, sizeof(eh));
    if (eh.e_ident[0] != 0x7f || eh.e_ident[1] != 'E' ||
        eh.e_ident[2] != 'L'  || eh.e_ident[3] != 'F' ||
        eh.e_ident[4] != 2    || eh.e_machine != EM_RISCV)
        die("linked object is not ELF64 RISC-V");
    if (eh.e_shoff == 0 || eh.e_shnum == 0 ||
        eh.e_shoff + (uint64_t)eh.e_shnum * sizeof(Elf64_Shdr) > elf_n)
        die("malformed ELF section table");

    shdrs = (const Elf64_Shdr *)(elf + eh.e_shoff);
    if (eh.e_shstrndx < eh.e_shnum) {
        const Elf64_Shdr *ss = &shdrs[eh.e_shstrndx];
        if (ss->sh_offset + ss->sh_size <= elf_n)
            shstr = (const char *)(elf + ss->sh_offset);
    }

    for (i = 0; i < eh.e_shnum; i++) {
        const Elf64_Shdr *sh = &shdrs[i];
        const char *sname = (shstr && sh->sh_name < shdrs[eh.e_shstrndx].sh_size)
                            ? shstr + sh->sh_name : "";
        if (sh->sh_type == SHT_SYMTAB && sh->sh_entsize == sizeof(Elf64_Sym)) {
            if (sh->sh_offset + sh->sh_size <= elf_n && sh->sh_link < eh.e_shnum) {
                const Elf64_Shdr *st = &shdrs[sh->sh_link];
                if (st->sh_offset + st->sh_size <= elf_n) {
                    syms = (const Elf64_Sym *)(elf + sh->sh_offset);
                    nsyms = (uint32_t)(sh->sh_size / sizeof(Elf64_Sym));
                    strtab = (const char *)(elf + st->sh_offset);
                    strtab_sz = (size_t)st->sh_size;
                }
            }
        }
        if ((sh->sh_flags & SHF_ALLOC) && sh->sh_size > 0) {
            if (sh->sh_flags & SHF_WRITE)
                die("PIC blob contains writable section '%s' (%llu bytes); "
                    "not allowed in self-contained RVK",
                    sname, (unsigned long long)sh->sh_size);
            if (!strcmp(sname, ".got") || !strcmp(sname, ".plt"))
                die("PIC blob contains %s (%llu bytes); rebuild without GOT/PLT",
                    sname, (unsigned long long)sh->sh_size);
            if (sh->sh_type == SHT_NOBITS)
                die("PIC blob contains NOBITS section '%s'", sname);
            if (sh->sh_offset + sh->sh_size > elf_n)
                die("section '%s' out of bounds", sname);
            if (sh->sh_addr + sh->sh_size > max_end)
                max_end = sh->sh_addr + sh->sh_size;
        }
    }

    if (max_end == 0 || max_end > (32u << 20))
        die("invalid PIC code size %llu", (unsigned long long)max_end);
    if (!syms || !strtab)
        die("linked ELF missing .symtab");

    /* Align code blob size to 16 bytes */
    max_end = (max_end + 15u) & ~(uint64_t)15u;
    code = (uint8_t *)calloc(1, (size_t)max_end);
    if (!code) die("out of memory");

    for (i = 0; i < eh.e_shnum; i++) {
        const Elf64_Shdr *sh = &shdrs[i];
        if ((sh->sh_flags & SHF_ALLOC) && sh->sh_size > 0 &&
            sh->sh_type != SHT_NOBITS) {
            memcpy(code + sh->sh_addr, elf + sh->sh_offset, (size_t)sh->sh_size);
        }
    }

    for (ki = 0; ki < nrecs; ki++) {
        char want[RVK_NAME_MAX + 32];
        int found = 0;
        snprintf(want, sizeof(want), "__kuda_rv_entry_%s", recs[ki].name);
        for (i = 0; i < nsyms; i++) {
            const char *nm;
            if (syms[i].st_name >= strtab_sz) continue;
            nm = strtab + syms[i].st_name;
            if (!strcmp(nm, want)) {
                if (syms[i].st_value >= max_end || (syms[i].st_value & 1u))
                    die("bad entry offset 0x%llx for %s",
                        (unsigned long long)syms[i].st_value, recs[ki].name);
                recs[ki].entry_offset = (uint32_t)syms[i].st_value;
                found = 1;
                break;
            }
        }
        if (!found)
            die("entry symbol '%s' not found in linked ELF", want);
    }

    *code_size_out = (uint32_t)max_end;
    return code;
}

int main(int argc, char **argv)
{
    const char *inpath = NULL, *outpath = NULL;
    const char *incdirs[8];
    int n_incdirs = 0;
    const char *march = "rv64gcv_zfh_zvfh_zba_zbb_zbs_zicond";
    int verbose = 0, keep = 0, strict_fp32 = 0;
    int i;
    size_t sc_n = 0;
    uint8_t *sc;
    struct rvmeta_header mh;
    struct rvk_kernel_record *recs;
    char work[PATH_MAX];
    char cpath[PATH_MAX + 64], opath[PATH_MAX + 64];
    char ldspath[PATH_MAX + 64], elfpath[PATH_MAX + 64];
    char auto_rvinc[PATH_MAX + 32];
    const char *cc = NULL, *ld = NULL;
    int is_clang = 0;
    uint8_t *elf, *code;
    size_t elf_n = 0;
    uint32_t code_sz = 0;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-o") && i + 1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "-I") && i + 1 < argc) {
            if (n_incdirs < 8) incdirs[n_incdirs++] = argv[++i];
            else ++i;
        }
        else if (!strncmp(argv[i], "-I", 2) && argv[i][2]) {
            if (n_incdirs < 8) incdirs[n_incdirs++] = argv[i] + 2;
        }
        else if (!strcmp(argv[i], "--march") && i + 1 < argc) march = argv[++i];
        else if (!strcmp(argv[i], "--strict-fp32")) strict_fp32 = 1;
        else if (!strcmp(argv[i], "-v")) verbose = 1;
        else if (!strcmp(argv[i], "-keep")) keep = 1;
        else if (!inpath) inpath = argv[i];
        else die("unexpected argument '%s'", argv[i]);
    }
    if (!inpath || !outpath)
        die("usage: kudacc-rv <sidecar.rvmeta> -o <out.rvk> [-I <dir>...] [--march <arch>] [--strict-fp32] [-v] [-keep]");

    /* Auto-locate <exe_dir>/../include/rv so standalone kudacc-rv finds
     * kudacc_rv_rt.h / kudacc_spacemit_ime2.h even without explicit -I. */
    auto_rvinc[0] = '\0';
    {
        char exepath[PATH_MAX];
        if (realpath(argv[0], exepath) != NULL) {
            char *slash = strrchr(exepath, '/');
            if (slash) {
                *slash = '\0';
                snprintf(auto_rvinc, sizeof(auto_rvinc), "%s/../include/rv", exepath);
                if (access(auto_rvinc, R_OK) != 0) auto_rvinc[0] = '\0';
            }
        }
    }

    sc = read_file(inpath, &sc_n);
    /* Fail-closed consumer gate: the same R01..R12 semantic contract the
     * producer enforced, re-checked on the received bytes before any record
     * is consumed (mirrors the nv/qc/v3d kmeta gates). */
    {
        struct rvmeta_contract_report rep;
        if (rvmeta_contract_check(sc, sc_n, &rep) != 0) {
            char det[256];
            rvmeta_contract_format(&rep, det, sizeof det);
            die("rvmeta contract violation: %s", det);
        }
    }
    memcpy(&mh, sc, sizeof(mh));
    if (mh.flags & RVMETA_FLAG_STRICT_FP32)
        strict_fp32 = 1;

    recs = (struct rvk_kernel_record *)malloc((size_t)mh.kernel_count * sizeof(*recs));
    if (!recs) die("out of memory");
    memcpy(recs, sc + sizeof(mh), (size_t)mh.kernel_count * sizeof(*recs));

    if (keep) {
        snprintf(work, sizeof(work), ".");
    } else {
        snprintf(work, sizeof(work), "/tmp/kudacc-rv.XXXXXX");
        if (!mkdtemp(work)) die("mkdtemp: %s", strerror(errno));
    }
    snprintf(cpath, sizeof(cpath), "%s/kudacc_rv_kernels.c", work);
    snprintf(opath, sizeof(opath), "%s/kudacc_rv_kernels.o", work);
    snprintf(ldspath, sizeof(ldspath), "%s/kudacc_rv.lds", work);
    snprintf(elfpath, sizeof(elfpath), "%s/kudacc_rv_kernels.elf", work);

    write_file(cpath, sc + mh.c_offset, mh.c_bytes);
    write_file(ldspath, rvk_lds_text, strlen(rvk_lds_text));

    pick_rv_tools(&cc, &is_clang, &ld);

    /* Phase 1: compile freestanding C/RVV -> RV64 PIC object */
    {
        const char *av[56];
        int n = 0, k;
        char march_flag[128];
        char inc_flags[9][PATH_MAX + 4];
        int n_iflags = 0;
        snprintf(march_flag, sizeof(march_flag), "-march=%s", march);
        av[n++] = cc;
        if (is_clang) {
            av[n++] = "--target=riscv64-unknown-elf";
        }
        av[n++] = march_flag;
        av[n++] = "-mabi=lp64d";
        av[n++] = "-O3";
        av[n++] = "-falign-functions=64";
        av[n++] = "-fPIE";
        av[n++] = "-fvisibility=hidden";
        av[n++] = "-mcmodel=medany";
        av[n++] = "-mno-relax";
        av[n++] = "-ffreestanding";
        av[n++] = "-fno-builtin";
        av[n++] = "-fno-math-errno";
        av[n++] = "-fno-trapping-math";
        if (strict_fp32) {
            av[n++] = "-ffp-contract=off";
            av[n++] = "-DKUDACC_STRICT_FP32=1";
        } else {
            av[n++] = "-fno-signed-zeros";
            av[n++] = "-fassociative-math";
            av[n++] = "-ffp-contract=fast";
        }
        av[n++] = "-fno-stack-protector";
        av[n++] = "-fno-asynchronous-unwind-tables";
        av[n++] = "-fno-unwind-tables";
        av[n++] = "-Wno-pass-failed";
        av[n++] = "-Wno-parentheses-equality";
        for (k = 0; k < n_incdirs; k++) {
            snprintf(inc_flags[n_iflags], sizeof(inc_flags[0]), "-I%s", incdirs[k]);
            av[n++] = inc_flags[n_iflags++];
        }
        if (auto_rvinc[0]) {
            int dup = 0;
            for (k = 0; k < n_incdirs; k++)
                if (!strcmp(incdirs[k], auto_rvinc)) { dup = 1; break; }
            if (!dup && n_iflags < 9) {
                snprintf(inc_flags[n_iflags], sizeof(inc_flags[0]), "-I%s", auto_rvinc);
                av[n++] = inc_flags[n_iflags++];
            }
        }
        av[n++] = "-std=gnu99";
        av[n++] = "-c";
        av[n++] = cpath;
        av[n++] = "-o";
        av[n++] = opath;
        av[n] = NULL;
        if (run_cmd((char *const *)av, verbose) != 0)
            die("RV64 C compilation failed (%s)", cc);
    }

    /* Phase 2: link into VA=0 self-contained PIC ELF */
    {
        const char *av[16];
        int n = 0;
        av[n++] = ld;
        av[n++] = "-m";
        av[n++] = "elf64lriscv";
        av[n++] = "-T";
        av[n++] = ldspath;
        av[n++] = "--no-relax";
        av[n++] = "-e";
        av[n++] = "0";
        av[n++] = "-o";
        av[n++] = elfpath;
        av[n++] = opath;
        av[n] = NULL;
        if (run_cmd((char *const *)av, verbose) != 0)
            die("RV64 link failed (%s)", ld);
    }

    elf = read_file(elfpath, &elf_n);
    code = extract_elf_pic(elf, elf_n, recs, mh.kernel_count, &code_sz);

    /* Phase 3: write final .rvk image */
    {
        struct rvk_header hdr;
        uint32_t rec_bytes = mh.kernel_count * (uint32_t)sizeof(*recs);
        uint32_t code_off = ((uint32_t)sizeof(hdr) + rec_bytes + 63u) & ~63u;
        uint32_t total = code_off + code_sz;
        uint8_t *out = (uint8_t *)calloc(1, total);
        if (!out) die("out of memory");
        memset(&hdr, 0, sizeof(hdr));
        hdr.magic        = RVK_MAGIC;
        hdr.version      = RVK_VERSION;
        hdr.header_bytes = (uint32_t)sizeof(hdr);
        hdr.isa_flags    = isa_flags_from_march(march);
        hdr.kernel_count = mh.kernel_count;
        hdr.code_offset  = code_off;
        hdr.code_size    = code_sz;
        hdr.total_bytes  = total;
        memcpy(out, &hdr, sizeof(hdr));
        memcpy(out + sizeof(hdr), recs, rec_bytes);
        memcpy(out + code_off, code, code_sz);
        write_file(outpath, out, total);
        free(out);
        if (verbose)
            fprintf(stderr, "# kudacc-rv: %u kernels, %u bytes PIC code -> %s (%u bytes)\n",
                    mh.kernel_count, code_sz, outpath, total);
    }

    if (!keep) {
        unlink(cpath);
        unlink(opath);
        unlink(ldspath);
        unlink(elfpath);
        rmdir(work);
    }
    free(code);
    free(elf);
    free(recs);
    free(sc);
    return 0;
}
