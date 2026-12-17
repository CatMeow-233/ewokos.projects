#ifndef EWOKOS_PYTHON_PREINCLUDE_H
#define EWOKOS_PYTHON_PREINCLUDE_H

/* Force-included into every CPython TU (-include).  Only gaps that are pure
 * constants live here; real missing functions are completed in the EwokOS
 * libc (system/basic/libc) instead, per the projects port policy. */

#include <signal.h>

/* EwokOS <signal.h> defines the SIG* names but no NSIG; signalmodule and
 * faulthandler size their tables with it.  32 covers every name in the
 * platform header (highest is SIGSYS 31). */
#ifndef NSIG
#define NSIG 32
#endif

/* EwokOS <netinet/in.h> keeps the BSD union layout (s_un.s_addr) without
 * the usual `#define s_addr s_un.s_addr` convenience macro, because existing
 * in-tree consumers spell out .s_un.s_addr and a global macro would rewrite
 * those into .s_un.s_un.s_addr.  Upstream CPython uses the standard .s_addr
 * spelling, so provide the macro port-locally only (same idiom as the
 * lighttpd/git ports' preinclude.h). */
#include <netinet/in.h>

#ifndef s_addr
#define s_addr s_un.s_addr
#endif

#endif