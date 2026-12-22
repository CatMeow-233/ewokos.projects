/* pyconfig.h - hand-written CPython 3.12 configuration for EwokOS (aarch64).
 *
 * Follows the projects/ port convention (git, lighttpd, FLTK): no configure
 * run; every HAVE_* below was verified against the EwokOS SDK
 * (system/build_aarch64/virt/{include,lib}) with nm/grep before being set.
 * Features the platform lacks stay undefined so CPython compiles its own
 * fallbacks or drops the optional API.
 */
#ifndef Py_CONFIG_H
#define Py_CONFIG_H

/* --- platform identity ------------------------------------------------- */
#define _POSIX_THREADS 1
#define _POSIX_SEMAPHORES 1
#define _REENTRANT 1
#define _POSIX_C_SOURCE 200809L
#define STDC_HEADERS 1
#define TIME_WITH_SYS_TIME 1
#define HAVE_PROTOTYPES 1
#define RETSIGTYPE void

/* --- standard headers present in the SDK ------------------------------- */
#define HAVE_STDIO_H 1
#define HAVE_STDLIB_H 1
#define HAVE_STDINT_H 1
#define HAVE_INTTYPES_H 1
#define HAVE_STRING_H 1
#define HAVE_STRINGS_H 1
#define HAVE_UNISTD_H 1
#define HAVE_FCNTL_H 1
#define HAVE_ERRNO_H 1
#define HAVE_LIMITS_H 1
#define HAVE_FLOAT_H 1
#define HAVE_MATH_H 1
#define HAVE_TIME_H 1
#define HAVE_LOCALE_H 1
#define HAVE_WCHAR_H 1
#define HAVE_SETJMP_H 1
#define HAVE_SIGNAL_H 1
#define HAVE_DIRENT_H 1
#define HAVE_DLFCN_H 1
#define HAVE_PWD_H 1
#define HAVE_GRP_H 1
#define HAVE_TERMIOS_H 1
#define HAVE_ENDIAN_H 1
#define HAVE_POLL_H 1
#define HAVE_SCHED_H 1
#define HAVE_SEMAPHORE_H 1
#define HAVE_PTHREAD_H 1
#define HAVE_SYS_TYPES_H 1
#define HAVE_SYS_STAT_H 1
#define HAVE_SYS_TIME_H 1
#define HAVE_SYS_TIMES_H 1
#define HAVE_SYS_WAIT_H 1
#define HAVE_SYS_MMAN_H 1
#define HAVE_SYS_SELECT_H 1
#define HAVE_SYS_SOCKET_H 1
#define HAVE_SYS_UIO_H 1
#define HAVE_SYS_IOCTL_H 1
#define HAVE_SYS_PARAM_H 1
#define HAVE_SYS_RESOURCE_H 1
#define HAVE_SYS_STATVFS_H 1
#define HAVE_SYS_UTSNAME_H 1
#define HAVE_NETDB_H 1
#define HAVE_NETINET_IN_H 1
#define HAVE_ARPA_INET_H 1
/* added to the SDK for this port (see libewoksys include/) */
#define HAVE_SYS_RANDOM_H 1
#define HAVE_LANGINFO_H 1

/* --- data model (aarch64-none-elf, LP64) ------------------------------- */
#define SIZEOF_VOID_P 8
#define SIZEOF_INT 4
#define SIZEOF_LONG 8
#define SIZEOF_LONG_LONG 8
#define SIZEOF_SHORT 2
#define SIZEOF_SIZE_T 8
#define SIZEOF_TIME_T 8
#define SIZEOF_OFF_T 8
#define SIZEOF_FPOS_T 8
#define SIZEOF_PID_T 4
#define SIZEOF_PTHREAD_T 8
#define SIZEOF_PTHREAD_KEY_T 4
#define SIZEOF_WCHAR_T 4
#define SIZEOF_UINTPTR_T 8
#define SIZEOF__BOOL 1
#define SIZEOF_FLOAT 4
#define SIZEOF_DOUBLE 8
#define SIZEOF_LONG_DOUBLE 16
#define ALIGNOF_SHORT 2
#define ALIGNOF_INT 4
#define ALIGNOF_LONG 8
#define ALIGNOF_LONG_LONG 8
#define ALIGNOF_VOID_P 8
#define ALIGNOF_SIZE_T 8
#define ALIGNOF_FLOAT 4
#define ALIGNOF_DOUBLE 8
#define ALIGNOF_LONG_DOUBLE 16
#define ALIGNOF_MAX_ALIGN_T 16
#define HAVE_LONG_LONG 1
#define HAVE_LONG_DOUBLE 1
#define HAVE_SSIZE_T 1
#define HAVE_UINTPTR_T 1
#define HAVE_INTPTR_T 1
#define HAVE_C99_BOOL 1
#define HAVE_GCC_UINT128_T 1
#define HAVE_BUILTIN_ATOMIC 1
#define HAVE_STD_ATOMIC 1
#define HAVE_BUILTIN_MUL_OVERFLOW 1
#define PYLONG_BITS_IN_DIGIT 30
#define HAVE_LARGEFILE_SUPPORT 1
#define DOUBLE_IS_LITTLE_ENDIAN_IEEE754 1
/* aarch64 is little endian; wchar_t is 4-byte Unicode */
#define HAVE_USABLE_WCHAR_T 1
#define PTHREAD_KEY_T_IS_COMPATIBLE_WITH_INT 1
#define HAVE_PTHREAD_DESTRUCTOR 1

/* --- build options ------------------------------------------------------ */
#define WITH_DOC_STRINGS 1
#define WITH_FREELISTS 1
#define WITH_PYMALLOC 1
#define WITH_DECIMAL_CONTEXTVAR 1
#define PY_COERCE_C_LOCALE 1
#define HAVE_COMPUTED_GOTOS 1
#define PY_BUILTIN_HASHLIB_HASHES "md5,sha1,sha256,sha512,sha3,blake2"
/* No shared libpython: the interpreter stays a static ET_EXEC.  Runtime
 * extension loading IS supported through EwokOS libdl (system/basic/libs/dl):
 * .so extensions resolve their undefined Py* symbols against the export table
 * port/ewokos/main.c publishes with dl_host_publish_table() before startup. */
/* #undef Py_ENABLE_SHARED */
#define HAVE_DYNAMIC_LOADING 1
#define HAVE_DLOPEN 1
/* EwokOS <dlfcn.h> defines these as macros; RTLD_LAZY is accepted but binding
 * is always eager (see the header), which is what RTLD_NOW asks for anyway. */
#define HAVE_DECL_RTLD_LAZY 1
#define HAVE_DECL_RTLD_NOW 1
#define HAVE_DECL_RTLD_GLOBAL 1
#define HAVE_DECL_RTLD_LOCAL 1
#define HAVE_DECL_RTLD_NODELETE 1
#define HAVE_DECL_RTLD_NOLOAD 1
/* non-debug build: sys.abiflags is the empty string (sysmodule.c gates the
 * attribute on this macro, and sysconfig builds the _sysconfigdata module
 * name from it) */
#define ABIFLAGS ""
/* #undef Py_DEBUG */
/* #undef Py_TRACE_REFS */
/* #undef Py_GIL_DISABLED */
/* #undef COUNT_ALLOCS */
/* #undef PYSTATS */
/* #undef USE_STACKCHECK */
/* #undef PY_HAVE_PERF_TRAMPOLINE */
/* #undef WITH_DTRACE */
/* #undef WITH_VALGRIND */
/* #undef WITH_LIBINTL */
/* #undef WITH_EDITLINE */

/* --- ctype / string / stdlib ------------------------------------------- */
#define HAVE_SNPRINTF 1
#define HAVE_STRDUP 1
#define HAVE_STRERROR 1
#define HAVE_STRSIGNAL 1
#define HAVE_STRNLEN 1
#define HAVE_STRSEP 1
#define HAVE_MEMRCHR 1
#define HAVE_STRLCPY 1
#define HAVE_STRLCAT 1
#define HAVE_STRCOLL 1
#define HAVE_STRFTIME 1
#define HAVE_STRPTIME 1
#define HAVE_SETLOCALE 1
#define HAVE_LOCALECONV 1
#define HAVE_NL_LANGINFO 1
#define HAVE_CONFSTR 1
#define HAVE_ALLOCA 1
#define HAVE_MKSTEMP 1
#define HAVE_MKDTEMP 1
#define HAVE_SETENV 1
#define HAVE_PUTENV 1
#define HAVE_UNSETENV 1
#define HAVE_SYSTEM 1
#define HAVE_SETVBUF 1
#define HAVE_GETCWD 1
#define HAVE_REALPATH 1
#define HAVE_SYSCONF 1
#define HAVE_PATHCONF 1
#define HAVE_FPATHCONF 1
#define HAVE_GETPAGESIZE 1
#define HAVE_ALIGNED_ALLOC 1
/* locale-independent UTF-8 converters added to libc for this port */
#define HAVE_WCSTOMBS 1
#define HAVE_MBSTOWCS 1
/* #undef HAVE_WCSFTIME */
/* #undef HAVE_WCSCOLL */
/* #undef HAVE_WCSXFRM */
/* #undef HAVE_WMEMCMP */
/* #undef HAVE_MBRTOWC */
/* #undef HAVE_STRXFRM */
/* #undef HAVE_TEMPNAM */
/* #undef HAVE_TMPNAM */
/* #undef HAVE_GETC_UNLOCKED */

/* --- math (libopenlibm + libgloss tgamma) ------------------------------ */
#define HAVE_ACOSH 1
#define HAVE_ASINH 1
#define HAVE_ATANH 1
#define HAVE_EXPM1 1
#define HAVE_LOG1P 1
#define HAVE_LOG2 1
#define HAVE_ERF 1
#define HAVE_ERFC 1
#define HAVE_TGAMMA 1
/* #undef HAVE_FENV_H */
/* #undef HAVE_COMPLEX_H */
/* #undef HAVE_IEEEFP_H */

/* --- time --------------------------------------------------------------- */
#define HAVE_CLOCK 1
#define HAVE_CLOCK_GETTIME 1
#define HAVE_CLOCK_GETRES 1
#define HAVE_CLOCK_NANOSLEEP 1
#define HAVE_NANOSLEEP 1
#define HAVE_GETTIMEOFDAY 1
#define HAVE_MKTIME 1
#define HAVE_TIMEGM 1
#define HAVE_LOCALTIME_R 1
#define HAVE_GMTIME_R 1
#define HAVE_TIMES 1
#define HAVE_TZSET 1
#define HAVE_WORKING_TZSET 1
#define HAVE_TZNAME 1
#define HAVE_DECL_TZNAME 1
#define HAVE_STRUCT_TIMESPEC 1
/* #undef HAVE_CLOCK_SETTIME */
/* #undef HAVE_SETTIMEOFDAY */
/* #undef HAVE_ALTZONE */
/* #undef HAVE_TM_ZONE */
/* #undef HAVE_STRUCT_TM_TM_ZONE */
/* #undef HAVE_STRUCT_TM_TM_GMTOFF */

/* --- files / directories ------------------------------------------------ */
#define HAVE_OPENDIR 1
#define HAVE_DIRFD 1
#define HAVE_FDOPENDIR 1
#define HAVE_DIRENT_D_TYPE 1
#define HAVE_LSTAT 1
#define HAVE_STATVFS 1
#define HAVE_FSTATVFS 1
#define HAVE_STRUCT_STAT_ST_BLOCKS 1
#define HAVE_STRUCT_STAT_ST_BLKSIZE 1
#define HAVE_STRUCT_STAT_ST_RDEV 1
#define HAVE_CHMOD 1
#define HAVE_FCHMOD 1
#define HAVE_CHOWN 1
#define HAVE_MKDIR 1
#define HAVE_RMDIR 1
#define HAVE_RENAME 1
#define HAVE_UNLINK 1
#define HAVE_LINK 1
#define HAVE_SYMLINK 1
#define HAVE_READLINK 1
#define HAVE_CHDIR 1
#define HAVE_FCHDIR 1
#define HAVE_TRUNCATE 1
#define HAVE_FTRUNCATE 1
#define HAVE_FSYNC 1
#define HAVE_SYNC 1
#define HAVE_UTIMES 1
#define HAVE_MKFIFO 1
#define HAVE_UMASK 1
#define HAVE_ACCESS 1
#define HAVE_DUP 1
#define HAVE_DUP2 1
#define HAVE_PIPE 1
#define HAVE_PREAD 1
#define HAVE_PWRITE 1
#define HAVE_READV 1
#define HAVE_WRITEV 1
#define HAVE_FSEEKO 1
#define HAVE_FTELLO 1
#define HAVE_FCNTL 1
/* #undef HAVE_FLOCK */
/* #undef HAVE_OPENAT */
/* #undef HAVE_FSTATAT */
/* #undef HAVE_MKDIRAT */
/* #undef HAVE_MKFIFOAT */
/* #undef HAVE_MKNOD */
/* #undef HAVE_MKNODAT */
/* #undef HAVE_LINKAT */
/* #undef HAVE_SYMLINKAT */
/* #undef HAVE_READLINKAT */
/* #undef HAVE_RENAMEAT */
/* #undef HAVE_UNLINKAT */
/* #undef HAVE_FCHMODAT */
/* #undef HAVE_FCHOWN */
/* #undef HAVE_FCHOWNAT */
/* #undef HAVE_LCHOWN */
/* #undef HAVE_LCHMOD */
/* #undef HAVE_CHROOT */
/* #undef HAVE_FDATASYNC */
/* #undef HAVE_LOCKF */
/* #undef HAVE_SCANDIR */
/* #undef HAVE_ALPHASORT */
/* #undef HAVE_SENDFILE */
/* #undef HAVE_SPLICE */
/* #undef HAVE_COPY_FILE_RANGE */
/* #undef HAVE_POSIX_FALLOCATE */
/* #undef HAVE_POSIX_FADVISE */
/* #undef HAVE_PREADV */
/* #undef HAVE_PWRITEV */
/* #undef HAVE_DUP3 */
/* #undef HAVE_PIPE2 */
/* #undef HAVE_CLOSE_RANGE */
/* #undef HAVE_UTIMENSAT */
/* #undef HAVE_FUTIMENS */
/* #undef HAVE_FUTIMES */
/* #undef HAVE_LUTIMES */
/* #undef HAVE_UTIME_H */
/* #undef HAVE_SYS_FILE_H */
/* #undef HAVE_SYS_SYSMACROS_H */
/* #undef HAVE_DEVICE_MACROS */
/* #undef HAVE_MAKEDEV */

/* --- mmap --------------------------------------------------------------- */
#define HAVE_MMAP 1
#define HAVE_MUNMAP 1
#define HAVE_MAP_ANONYMOUS 1
/* #undef HAVE_MREMAP */
/* #undef HAVE_MADVISE */
/* #undef HAVE_MLOCK */
/* #undef HAVE_SHM_OPEN */

/* --- processes / users -------------------------------------------------- */
#define HAVE_FORK 1
#define HAVE_WORKING_FORK 1
#define HAVE_EXECV 1
#define HAVE_EXECVE 1
#define HAVE_WAITPID 1
#define HAVE_WAIT 1
#define HAVE_GETPID 1
#define HAVE_GETPPID 1
#define HAVE_GETUID 1
#define HAVE_GETEUID 1
#define HAVE_GETGID 1
#define HAVE_GETEGID 1
#define HAVE_SETUID 1
#define HAVE_SETGID 1
#define HAVE_GETPWNAM 1
#define HAVE_GETPWUID 1
#define HAVE_GETGRGID 1
#define HAVE_GETGRNAM 1
#define HAVE_GETPGID 1
#define HAVE_GETPGRP 1
#define HAVE_GETSID 1
#define HAVE_SETPGID 1
#define HAVE_SETSID 1
#define HAVE_GETPRIORITY 1
#define HAVE_SETPRIORITY 1
#define HAVE_NICE 1
#define HAVE_GETRUSAGE 1
#define HAVE_GETRLIMIT 1
#define HAVE_SETRLIMIT 1
#define HAVE_CTERMID 1
#define HAVE_TTYNAME 1
#define HAVE_UNAME 1
#define HAVE_GETHOSTNAME 1
#define HAVE_STRUCT_PASSWD_PW_GECOS 1
#define HAVE_STRUCT_PASSWD_PW_PASSWD 1
/* #undef HAVE_VFORK */
/* #undef HAVE_WORKING_VFORK */
/* #undef HAVE_FORK1 */
/* #undef HAVE_FORKPTY */
/* #undef HAVE_OPENPTY */
/* #undef HAVE_DEV_PTMX */
/* #undef HAVE_PTY_H */
/* #undef HAVE_LIBUTIL_H */
/* #undef HAVE_UTIL_H */
/* #undef HAVE_POSIX_SPAWN */
/* #undef HAVE_POSIX_SPAWNP */
/* #undef HAVE_SPAWN_H */
/* #undef HAVE_WAITID */
/* #undef HAVE_WAIT3 */
/* #undef HAVE_WAIT4 */
/* #undef HAVE_SETEUID */
/* #undef HAVE_SETEGID */
/* #undef HAVE_SETREUID */
/* #undef HAVE_SETREGID */
/* #undef HAVE_SETRESUID */
/* #undef HAVE_SETRESGID */
/* #undef HAVE_GETRESUID */
/* #undef HAVE_GETRESGID */
/* #undef HAVE_GETGROUPS */
/* #undef HAVE_SETGROUPS */
/* #undef HAVE_INITGROUPS */
/* #undef HAVE_GETLOGIN */
/* libc parses /etc/passwd and /etc/group with the full *ent family */
#define HAVE_GETPWENT 1
#define HAVE_GETGRENT 1
/* #undef HAVE_GETSPENT */
/* #undef HAVE_GETSPNAM */
/* #undef HAVE_SHADOW_H */
/* #undef HAVE_TCGETPGRP */
/* #undef HAVE_TCSETPGRP */
/* #undef HAVE_SETPGRP */
/* #undef HAVE_KILLPG */
/* #undef HAVE_PRLIMIT */
/* #undef HAVE_GETLOADAVG */
/* #undef HAVE_SYS_LOADAVG_H */

/* --- signals ------------------------------------------------------------ */
#define HAVE_KILL 1
#define HAVE_SIGACTION 1
#define HAVE_SIGPROCMASK 1
#define HAVE_PTHREAD_SIGMASK 1
#define HAVE_SIGSETJMP 1
#define HAVE_SIGFILLSET 1
#define HAVE_ALARM 1
#define HAVE_PAUSE 1
#define HAVE_GETITIMER 1
#define HAVE_SETITIMER 1
/* kernel only delivers STOP/KILL; the rest are inert registrations */
/* #undef HAVE_SIGALTSTACK */
/* #undef HAVE_SIGINTERRUPT */
/* #undef HAVE_SIGPENDING */
/* #undef HAVE_SIGWAIT */
/* #undef HAVE_SIGTIMEDWAIT */
/* #undef HAVE_SIGWAITINFO */
/* #undef HAVE_SIGSUSPEND */
/* #undef HAVE_SIGRELSE */
/* #undef HAVE_PTHREAD_KILL */
/* #undef HAVE_PTHREAD_ATFORK */
/* #undef HAVE_SIGINFO_T_SI_BAND */

/* --- threads / semaphores ----------------------------------------------- */
#define HAVE_SEM_OPEN 1
#define HAVE_SEM_TIMEDWAIT 1
#define HAVE_SEM_GETVALUE 1
#define HAVE_SEM_UNLINK 1
/* #undef HAVE_SEM_CLOCKWAIT */
/* #undef HAVE_PTHREAD_CONDATTR_SETCLOCK */
/* #undef HAVE_PTHREAD_GETCPUCLOCKID */
/* #undef HAVE_PTHREAD_STUBS */
/* #undef HAVE_PTHREAD_INIT */
/* #undef PTHREAD_SYSTEM_SCHED_SUPPORTED */
/* #undef HAVE_SCHED_SETAFFINITY */
/* #undef HAVE_SCHED_GETAFFINITY */
/* #undef HAVE_SCHED_SETPARAM */
/* #undef HAVE_SCHED_SETSCHEDULER */
/* #undef HAVE_SCHED_RR_GET_INTERVAL */
/* #undef HAVE_SCHED_GET_PRIORITY_MAX */

/* --- sockets / select --------------------------------------------------- */
#define ENABLE_IPV6 1
#define HAVE_SOCKET 1
#define HAVE_SOCKETPAIR 1
#define HAVE_BIND 1
#define HAVE_LISTEN 1
#define HAVE_ACCEPT 1
#define HAVE_CONNECT 1
#define HAVE_SHUTDOWN 1
#define HAVE_RECVFROM 1
#define HAVE_SENDTO 1
#define HAVE_GETSOCKNAME 1
#define HAVE_GETPEERNAME 1
#define HAVE_SETSOCKOPT 1
#define HAVE_GETADDRINFO 1
#define HAVE_GETNAMEINFO 1
#define HAVE_GAI_STRERROR 1
#define HAVE_ADDRINFO 1
#define HAVE_SOCKLEN_T 1
#define HAVE_SOCKADDR_STORAGE 1
#define HAVE_INET_ATON 1
#define HAVE_INET_NTOA 1
#define HAVE_INET_PTON 1
#define HAVE_GETHOSTBYNAME 1
#define HAVE_GETHOSTBYADDR 1
#define HAVE_SELECT 1
#define HAVE_POLL 1
#define HAVE_GETSERVBYNAME 1
#define HAVE_GETSERVBYPORT 1
#define HAVE_GETPROTOBYNAME 1
#define HAVE_HSTRERROR 1
#define HAVE_IF_NAMEINDEX 1
/* #undef HAVE_SYS_UN_H */
/* #undef HAVE_ACCEPT4 */
/* #undef HAVE_EPOLL */
/* #undef HAVE_KQUEUE */
/* #undef HAVE_EVENTFD */
/* #undef HAVE_SYS_EPOLL_H */
/* #undef HAVE_SYS_EVENT_H */
/* #undef HAVE_SYS_DEVPOLL_H */
/* #undef HAVE_SYS_POLL_H */
#define HAVE_NET_IF_H 1
/* #undef HAVE_NETPACKET_PACKET_H */
/* #undef HAVE_LINUX_CAN_H */
/* #undef HAVE_BLUETOOTH_H */
/* #undef HAVE_SOCKADDR_ALG */
/* #undef HAVE_SOCKADDR_SA_LEN */
/* #undef HAVE_GETHOSTBYNAME_R */

/* --- random ------------------------------------------------------------- */
#define HAVE_GETRANDOM 1
#define HAVE_GETENTROPY 1
/* #undef HAVE_GETRANDOM_SYSCALL */
/* #undef HAVE_LINUX_RANDOM_H */

/* --- termios / winsize -------------------------------------------------- */
#define HAVE_STRUCT_WINSZ 1

/* --- misc headers we deliberately do NOT have --------------------------- */
/* #undef HAVE_SYSLOG_H */
/* #undef HAVE_SYSEXITS_H */
/* #undef HAVE_CRYPT_H */
/* #undef HAVE_UUID_H */
/* #undef HAVE_CURSES_H */
/* #undef HAVE_NCURSES_H */
/* #undef HAVE_READLINE_READLINE_H */
/* #undef HAVE_EDITLINE_READLINE_H */
/* #undef HAVE_BZLIB_H */
/* #undef HAVE_LZMA_H */
/* #undef HAVE_LIBSQLITE3 */
/* #undef HAVE_GDBM_H */
/* #undef HAVE_NDBM_H */
/* #undef HAVE_DB_H */
/* #undef HAVE_FFI_H */
/* #undef HAVE_ALLOCA_H */
/* #undef HAVE_MALLOC_H */
/* #undef HAVE_IEEEFP_H */
/* #undef HAVE_WCTYPE_H */
/* #undef HAVE_LANGINFO_H_ALT */
/* #undef HAVE_SYS_XATTR_H */
/* #undef HAVE_SYS_SHM_H */
/* #undef HAVE_SYS_IPC_H */
/* #undef HAVE_SYS_SEM_H */
/* #undef HAVE_SYS_INOTIFY_H */
/* #undef HAVE_SYS_SIGNALFD_H */
/* #undef HAVE_SYS_TIMERFD_H */
/* #undef HAVE_SYS_EVENTFD_H */
/* #undef HAVE_SYS_MEMFD_H */
/* #undef HAVE_SYS_AUXV_H */
/* #undef HAVE_SYS_PRCTL_H */
/* #undef HAVE_SYS_SENDFILE_H */
/* #undef HAVE_SYS_SYSCALL_H */
/* #undef HAVE_SYS_UCONTEXT_H */
/* #undef HAVE_SYS_VFS_H */
/* #undef HAVE_SYS_STATFS_H */
/* #undef HAVE_SYS_MOUNT_H */
/* #undef HAVE_SYS_PROCFS_H */
/* #undef HAVE_SYS_PIDFD_H */
/* #undef HAVE_SYS_KERN_CONTROL_H */
/* #undef HAVE_SYS_BSDTTY_H */
/* #undef HAVE_SYS_DIR_H */
/* #undef HAVE_SYS_NDIR_H */
/* #undef HAVE_NDIR_H */
/* #undef HAVE_SYS_TERMIO_H */
/* #undef HAVE_TERM_H */
/* #undef HAVE_STROPTS_H */
/* #undef HAVE_RPC_RPC_H */
/* #undef HAVE_NET_ETHERNET_H */
/* #undef HAVE_ASM_TYPES_H */
/* #undef HAVE_MINIX_CONFIG_H */
/* #undef HAVE_CONIO_H */
/* #undef HAVE_DIRECT_H */
/* #undef HAVE_IO_H */
/* #undef HAVE_PROCESS_H */
/* #undef HAVE_SHADOW_H */
/* #undef HAVE_UTMP_H */
/* #undef HAVE_LOGIN_TTY */
/* #undef HAVE_CHFLAGS */
/* #undef HAVE_LCHFLAGS */
/* #undef HAVE_EXPLICIT_BZERO */
/* #undef HAVE_EXPLICIT_MEMSET */
/* #undef HAVE_MEMFD_CREATE */
/* #undef HAVE_SETNS */
/* #undef HAVE_UNSHARE */
/* #undef HAVE_PLOCK */
/* #undef HAVE_FDWALK */
/* #undef HAVE_FEXECVE */
/* #undef HAVE_TMPFILE */
/* #undef HAVE_GETWD */
/* #undef HAVE_FTIME */
/* #undef HAVE_FSEEK64 */
/* #undef HAVE_FTELL64 */
/* #undef HAVE_HTOLE64 */
/* #undef HAVE_BROKEN_MBSTOWCS */
/* #undef HAVE_BROKEN_NICE */
/* #undef HAVE_BROKEN_PIPE_BUF */
/* #undef HAVE_BROKEN_POLL */
/* #undef HAVE_BROKEN_POSIX_SEMAPHORES */
/* #undef HAVE_BROKEN_PTHREAD_SIGMASK */
/* #undef HAVE_BROKEN_SEM_GETVALUE */
/* #undef HAVE_BROKEN_UNSETENV */
/* #undef HAVE_GLIBC_MEMMOVE_BUG */
/* #undef HAVE_IPA_PURE_CONST_BUG */
/* #undef HAVE_NON_UNICODE_WCHAR_T_REPRESENTATION */
/* #undef HAVE_STAT_TV_NSEC */
/* #undef HAVE_STAT_TV_NSEC2 */
/* #undef HAVE_STRUCT_STAT_ST_BIRTHTIME */
/* #undef HAVE_STRUCT_STAT_ST_FLAGS */
/* #undef HAVE_STRUCT_STAT_ST_GEN */
/* #undef HAVE_ALIGNED_REQUIRED */
/* #undef MAJOR_IN_MKDEV */
/* #undef MAJOR_IN_SYSMACROS */
/* #undef GETPGRP_HAVE_ARG */
/* #undef SETPGRP_HAVE_ARG */
/* #undef SIGNED_RIGHT_SHIFT_ZERO_FILLS */
/* #undef X87_DOUBLE_ROUNDING */
/* #undef HAVE_GCC_ASM_FOR_X64 */
/* #undef HAVE_GCC_ASM_FOR_X87 */
/* #undef HAVE_GCC_ASM_FOR_MC68881 */
/* #undef DOUBLE_IS_BIG_ENDIAN_IEEE754 */
/* #undef DOUBLE_IS_ARM_MIXED_ENDIAN_IEEE754 */
/* #undef WORDS_BIGENDIAN */
/* #undef TIMEMODULE_LIB */
/* #undef THREAD_STACK_SIZE */
/* #undef ALT_SOABI */
/* #undef _PYTHONFRAMEWORK */
/* #undef WITH_NEXT_FRAMEWORK */
/* #undef WITH_DYLD */
/* #undef AC_APPLE_UNIVERSAL_BUILD */
/* #undef AIX_BUILDDATE */
/* #undef AIX_GENUINE_CPLUSPLUS */
/* #undef ANDROID_API_LEVEL */
/* #undef _BSD_SOURCE */
/* #undef _DARWIN_C_SOURCE */
/* #undef _NETBSD_SOURCE */
/* #undef _XOPEN_SOURCE */
/* #undef _XOPEN_SOURCE_EXTENDED */
/* #undef __BSD_VISIBLE */
/* #undef _FILE_OFFSET_BITS */
/* #undef _LARGEFILE_SOURCE */
/* #undef _LARGE_FILES */
/* #undef _INCLUDE__STDC_A1_SOURCE */

#endif /* Py_CONFIG_H */