/* ewokos_port.h -- EwokOS settings for bash, included by config.h ahead of
 * config-top.h.  This is also where the deviations of config.h from the
 * configure baseline are explained.
 *
 * Switched off in config.h:
 *   PROCESS_SUBSTITUTION, HAVE_DEV_FD, DEV_FD_PREFIX, HAVE_DEV_STDIN
 *       there is no /dev/fd or /dev/stdin, and FIFO semantics are unverified.
 *   NETWORK_REDIRECTIONS
 *       no getaddrinfo/gethostbyname/getservbyname for lib/sh/netopen.c.
 *   HAVE_HASH_BANG_EXEC
 *       the kernel only loads ELF images; bash interprets "#!" itself.
 *   CAN_REDEFINE_GETENV
 *       libc's getenv shares an object (libgloss compat.o) with half of
 *       stdio, so a second definition cannot coexist with it.
 *   GETCWD_BROKEN
 *       libc getcwd rejects a NULL buffer; compat.c wraps it instead of
 *       falling back to lib/sh/getcwd.c, whose ".." inode walk has nothing
 *       to stand on here.
 *   HAVE_DLOPEN, HAVE_DLSYM, HAVE_DLCLOSE, HAVE_LIBDL, HAVE_DLFCN_H
 *       `enable -f' would need an export table for a static bash.
 *   HAVE_WCTYPE_H, HAVE_WCTYPE_T
 *       the SDK has no <wctype.h>; configure found the toolchain's newlib
 *       copy, whose functions libc does not implement.
 * Switched on in config.h:
 *   HAVE_ISASCII, HAVE_ISBLANK, HAVE_ISGRAPH, HAVE_ISPRINT, HAVE_ISSPACE,
 *   HAVE_ISXDIGIT
 *       <ctype.h> defines them as static inlines, which a link test misses.
 *   HAVE_POSIX_SIGNALS
 *       sigaction/sigprocmask/sigset ops exist; configure's probe also
 *       wanted sigsuspend, which only job control uses.
 */

#ifndef _EWOKOS_PORT_H_
#define _EWOKOS_PORT_H_

/* <unistd.h> does not announce a POSIX version.  bash keys `int' wait
   status, the termios tty driver and POSIX signals off this macro. */
#ifndef _POSIX_VERSION
#  define _POSIX_VERSION 200809L
#endif

/* The SDK's libterminfo defines the termcap globals PC, BC and UP itself;
   readline must only declare them. */
#define NEED_EXTERN_PC 1

/* Same search path the system shell exports. */
#define DEFAULT_PATH_VALUE "/sbin:/bin:/bin/x"
#define STANDARD_UTILS_PATH "/bin:/sbin"

#endif /* _EWOKOS_PORT_H_ */
