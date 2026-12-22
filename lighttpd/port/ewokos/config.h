/*
 * config.h -- EwokOS port of lighttpd 1.4.85
 *
 * Hand-written feature matrix replacing the autotools/CMake configure step
 * (the EwokOS cross toolchain is freestanding: configure link/run probes do
 * not work).  Verified against system/basic/libc/libewoksys and
 * system/network/libs/socket headers.
 *
 * Crypto/TLS: everything routes through the wolfSSL already staged in the
 * shared SDK (HAVE_WOLFSSL_SSL_H selects USE_WOLFSSL_CRYPTO in sys-crypto.h,
 * so rand.c / algo_md5 / algo_sha1 / etag / auth all use wolfCrypt, and
 * mod_wolfssl provides the TLS module).  No OpenSSL, no /dev/urandom.
 */

#ifndef LIGHTTPD_EWOKOS_CONFIG_H
#define LIGHTTPD_EWOKOS_CONFIG_H

/* Package details */
#define LIGHTTPD_VERSION_ID 0x010455
#define PACKAGE_NAME "lighttpd"
#define PACKAGE_VERSION "1.4.85"
#define LIBRARY_DIR "/usr/lib/lighttpd"

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

/* Headers present in libewoksys / libsocket */
#define HAVE_GETOPT_H 1
#define HAVE_INTTYPES_H 1
/* HAVE_POLL_H deliberately not defined (see HAVE_POLL below) */
#define HAVE_PWD_H 1
#define HAVE_STDINT_H 1
#define HAVE_STDLIB_H 1
#define HAVE_STRINGS_H 1
#define HAVE_SYS_MMAN_H 1
#define HAVE_SYS_RESOURCE_H 1
#define HAVE_SYS_SELECT_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_SYS_UIO_H 1
#define HAVE_SYS_WAIT_H 1
#define HAVE_SYS_TIME_H 1
#define HAVE_UNISTD_H 1

/* wolfSSL (TLS module + wolfCrypt for all internal crypto) */
#define HAVE_WOLFSSL_SSL_H 1

/* zlib is staged in the SDK (mod_deflate) */
#define HAVE_ZLIB_H 1
#define HAVE_LIBZ 1

/* Types: off_t is long in libewoksys on every EwokOS arch.
 * SIZEOF_LONG_LONG must be defined too: sys-crypto-md.h / mod_wolfssl.c
 * undef BOTH macros when either is missing (wolfssl types.h workaround). */
#define HAVE_SOCKLEN_T 1
#define SIZEOF_LONG __SIZEOF_LONG__
#define SIZEOF_LONG_LONG 8
#define SIZEOF_OFF_T __SIZEOF_LONG__

/* Functions verified in libewoksys / libsocket */
#define HAVE_CLOCK_GETTIME 1
#define HAVE_FORK 1
#define HAVE_GETRLIMIT 1
#define HAVE_GETUID 1
#define HAVE_GMTIME_R 1
#define HAVE_INET_ATON 1
#define HAVE_INET_PTON 1
#define HAVE_LOCALTIME_R 1
#define HAVE_LSTAT 1
#define HAVE_MMAP 1
#define HAVE_PIPE2 1
/*
 * HAVE_POLL deliberately not defined: EwokOS <poll.h> encodes POLL* as the
 * VFS event bits (POLLOUT=2, POLLHUP=4, POLLNVAL=0x10, POLLPRI=0), while
 * upstream fdevent.c hardcodes the Linux POLL* values and runtime-asserts
 * POLL* == FDEVENT_* at init.  Use the select backend instead (EwokOS
 * select() is vfs_poll-based and fd_set semantics are standard).
 */
#define HAVE_PREAD 1
#define HAVE_PWRITE 1
#define HAVE_SELECT 1
/*
 * HAVE_SIGACTION deliberately not defined: EwokOS sigaction() has no
 * SA_SIGINFO/siginfo_t support, and upstream server.c assumes SA_SIGINFO
 * whenever HAVE_SIGACTION is set.  The plain signal() path (HAVE_SIGNAL)
 * provides the same handlers without the siginfo bookkeeping.
 */
#define HAVE_SIGNAL 1
#define HAVE_SRANDOM 1
#define HAVE_TIMEGM 1
#define HAVE_WRITEV 1

/*
 * Deliberately NOT defined (absent in EwokOS, upstream has fallbacks):
 *   HAVE_SYSLOG_H      log.c falls back to stderr/file logging
 *   HAVE_STRERROR_R    ck.c falls back to strerror()
 *   HAVE_MKOSTEMP      fdevent.c falls back to mkstemp()+fcntl()
 *   HAVE_MADVISE       only posix_madvise() exists; chunk.c skips hints
 *   HAVE_CHROOT        no chroot in libewoksys
 *   HAVE_GETENTROPY / HAVE_GETRANDOM / HAVE_ARC4RANDOM_BUF
 *                      rand.c uses wolfCrypt wc_RNG_GenerateBlock instead
 *   HAVE_IPV6          netd stack is IPv4-only
 *   HAVE_STRUCT_TM_GMTOFF  struct tm has no tm_gmtoff
 *   HAVE_SYS_INOTIFY_H / HAVE_INOTIFY_INIT  stat_cache uses stat polling
 *   HAVE_SENDFILE / HAVE_SPLICE / HAVE_COPY_FILE_RANGE  writev path
 *   HAVE_POSIX_SPAWN   mod_cgi uses fork/execve
 *   HAVE_CRYPT         mod_authn_file uses its own hash formats
 *   HAVE_PCRE          mod_rewrite/mod_redirect/mod_ssi not built
 *   HAVE_MALLOC_TRIM / HAVE_MALLOPT / HAVE_GETLOADAVG / HAVE_ISSETUGID
 */

/* Static build: all modules linked into the binary (no dlopen) */
#define LIGHTTPD_STATIC 1

#endif /* LIGHTTPD_EWOKOS_CONFIG_H */