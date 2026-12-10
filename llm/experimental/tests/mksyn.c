/*
 * mksyn.c - EXPERIMENTAL test helper: writes one synthetic GGUF model of the
 * stable CLI's selftest families (syn_models.h / cli_unit.c) to a file.
 * Used by llm/experimental/tests/run.sh for the llm_x smoke tests: the
 * stable `llm --synth` only writes the quantised llama mix, and the fold
 * smoke test needs F32 models.
 *
 * Usage: mksyn <arch> <f32|quant> <out.gguf> [ctx]
 *   arch   a family name of the selftest (llama, mistral, qwen2, qwen3,
 *          gemma, gemma2, phi3, gemma4)
 *   ctx    context length written into the file (default SYN_DEFAULT_CTX)
 * Exit status: 0 written, 1 write error, 2 usage error.
 *
 * Binary = this file + cli_unit.c + an engine TU (llm_ext_unit.c or llm.c)
 * + tok/gguf + kuda sim sources (the CLI references the engine API).
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "syn_models.h"

static void usage(void)
{
    int i;

    printf("用法：mksyn <架構> <f32|quant> <輸出.gguf> [ctx]\n架構：");
    for (i = 0; i < syn_count(); i++)
        printf("%s%s", i ? "、" : "", syn_arch(i));
    printf("\n");
}

int main(int argc, char **argv)
{
    int idx, quant, ctx = 0;
    char *end;
    long v;

    if (argc < 4 || argc > 5) {
        usage();
        return 2;
    }
    idx = syn_find(argv[1]);
    if (idx < 0) {
        printf("mksyn：沒有這個合成模型架構「%s」\n", argv[1]);
        usage();
        return 2;
    }
    if (strcmp(argv[2], "f32") == 0)
        quant = 0;
    else if (strcmp(argv[2], "quant") == 0)
        quant = 1;
    else {
        printf("mksyn：第二個參數必須是 f32 或 quant，收到「%s」\n", argv[2]);
        return 2;
    }
    if (argc == 5) {
        v = strtol(argv[4], &end, 10);
        if (*argv[4] == '\0' || *end != '\0' || v < 1 || v > 1 << 20) {
            printf("mksyn：ctx 必須是 1..1048576 的整數，收到「%s」\n", argv[4]);
            return 2;
        }
        ctx = (int)v;
    }
    if (syn_write_model(idx, argv[3], quant, ctx) != 0) {
        printf("mksyn：寫入 %s 失敗\n", argv[3]);
        return 1;
    }
    printf("mksyn：已寫入 %s（%s，%s%s）\n", argv[3], argv[1], quant ? "量化" : "F32",
           syn_untied(idx) == 1 ? "，獨立的 output.weight" : "，共用嵌入的 lm_head");
    return 0;
}
