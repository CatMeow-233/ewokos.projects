/* ewokos_fixups.h -- included by config.h ahead of config-bot.h.
 *
 * EwokOS libc has no multibyte conversion runtime (see its <wchar.h>), so
 * bash is built without HANDLE_MULTIBYTE.  bash 5.3 does not compile in that
 * configuration as shipped; the declarations below supply what the affected
 * files reference so that upstream stays unmodified:
 *
 *   locale.c            MB_CUR_MAX
 *   lib/glob/smatch.c   locale_utf8locale (declared only in the multibyte
 *                       half of shmbutil.h)
 *   lib/readline/mbutil.c
 *                       mbstate_t, mbrtowc, towlower in two helpers that are
 *                       compiled unconditionally but only called from
 *                       multibyte code
 *   builtins/printf.def see mb_cur_max in the Makefile
 *   bashline.c          see the bashline.c rule in the Makefile
 *
 * The rest adapts to libc: declarations bash expects from headers that do
 * not carry them here.
 */

#ifndef _EWOKOS_FIXUPS_H_
#define _EWOKOS_FIXUPS_H_

#include <stddef.h>
#include <wchar.h>
/* strcasecmp/strncasecmp live here only; bash expects them from <string.h>. */
#include <strings.h>
#include <sys/wait.h>

/* Nothing is ever reported as continued (no job control). */
#ifndef WIFCONTINUED
#  define WIFCONTINUED(s) (0)
#endif

/* config-top.h asks for mktemp unconditionally; libc has mkstemp but no
   mktemp, so let lib/sh/tmpfile.c use its own name generator. */
#undef USE_MKTEMP

#ifndef MB_CUR_MAX
#  define MB_CUR_MAX 1
#endif

#ifndef mbstate_t
#  define mbstate_t int
#endif

extern int locale_mb_cur_max;
extern int locale_utf8locale;

/* Single-byte implementations in compat.c. */
extern size_t mbrtowc (wchar_t *, const char *, size_t, mbstate_t *);
extern wint_t towlower (wint_t);

/* Sink for the stray assignment in printf_builtin. */
extern int ewokos_printf_mb_cur_max;

#endif /* _EWOKOS_FIXUPS_H_ */
