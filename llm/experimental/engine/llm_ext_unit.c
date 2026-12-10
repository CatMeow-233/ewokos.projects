/*
 * llm_ext_unit.c - EXPERIMENTAL "unity" translation unit: the unmodified
 * stable engine plus the extension accessors of llm_ext.h.
 *
 * Experimental binaries compile this file INSTEAD of
 * libs/engine/src/llm.c (never both: every engine symbol would be defined
 * twice).  Stable binaries (llm, llm_server, board builds) never compile it,
 * so the stable engine object is not influenced by anything here.
 *
 * Do not put bin/llm/llm.c (or anything else that includes <unistd.h>) in
 * this translation unit: <unistd.h>'s dup() clashes with the engine's
 * file-scope `dup` buffer.
 */
#include "../../libs/engine/src/llm.c"
#include "llm_ext.inc"
