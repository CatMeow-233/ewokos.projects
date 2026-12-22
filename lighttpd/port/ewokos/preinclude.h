/*
 * preinclude.h -- force-included into every lighttpd TU (-include).
 *
 * EwokOS <netinet/in.h> keeps the BSD union layout (s_un.s_addr) without
 * the usual `#define s_addr s_un.s_addr` convenience macro, because existing
 * in-tree consumers spell out .s_un.s_addr and a global macro would rewrite
 * those into .s_un.s_un.s_addr.  Upstream lighttpd uses the standard .s_addr
 * spelling, so provide the macro port-locally only (same idiom as the git
 * port's preinclude.h).
 */

#include <netinet/in.h>

#ifndef s_addr
#define s_addr s_un.s_addr
#endif

/* Port marker for EwokOS-specific adjustments to the vendored upstream
 * (see the clock-jump connection rebase in server.c).  Deliberately NOT
 * __ewokos__: that macro also gates SDK header variants. */
#ifndef LIGHTTPD_EWOKOS_PORT
#define LIGHTTPD_EWOKOS_PORT 1
#endif