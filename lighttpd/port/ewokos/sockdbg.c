/* syscall tracing wrappers, linked with --wrap=... when the build is
 * run as `make EWOK_SOCK_DBG=1`.  Diagnostic aid for the EwokOS port;
 * not part of upstream lighttpd.
 *
 * Trace lines go to /tmp/lighttpd-error.log via raw open/write: after
 * daemonize() the server may point fd 2 at /dev/null (fstat(2) on the
 * serial tty fails here), so fprintf(stderr) would be silently lost. */
#include <stdio.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <string.h>
#include <sys/types.h>

extern int __real_close(int fd);

/* dbg() itself does open/write/close; those libc calls route back through
 * the wrapped vfs_close below, so re-entry must be suppressed. */
static int dbg_busy;
int sock_dbg_fd = -1; /* logd trace fd; write wrappers skip it */
#define dbg_fd sock_dbg_fd

static void dbg(const char *fmt, ...) {
    if (dbg_busy) return;
    /* dbg()'s own open/write IPCs clobber errno; callers (wolfSSL's
     * TranslateIoReturnCode, lighttpd's EAGAIN checks) inspect errno AFTER
     * the wrapped syscall returns, so the trace must leave it untouched. */
    int saved_errno = errno;
    dbg_busy = 1;
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    if (n <= 0) { dbg_busy = 0; errno = saved_errno; return; }
    if (n > (int)sizeof(buf)) n = (int)sizeof(buf);
    /* Trace to /dev/log (logd): ext3 writes from this process concurrent
     * with the CGI child's fs traffic wedge sdfsd and lose/hang the trace.
     * Per-pid tag keeps parent/child lines apart in the shared log. */
    if (dbg_fd < 0)
        dbg_fd = open("/dev/log", O_WRONLY);
    char tag[24];
    int tn = snprintf(tag, sizeof(tag), "[ltp%d] ", (int)getpid());
    if (dbg_fd >= 0) {
        (void)write(dbg_fd, tag, (size_t)tn);
        (void)write(dbg_fd, buf, (size_t)n);
    }
    /* fd2 mirror: logd drops writes when its ring is full; the serial
     * console keeps the full trace for post-mortem. */
    (void)write(2, tag, (size_t)tn);
    (void)write(2, buf, (size_t)n);
    dbg_busy = 0;
    errno = saved_errno;
}

extern int __real_socket(int domain, int type, int protocol);

int __wrap_socket(int domain, int type, int protocol) {
    int fd = __real_socket(domain, type, protocol);
    dbg("DBG socket(%d, %d, %d) = %d\n", domain, type, protocol, fd);
    return fd;
}

extern int __real_pipe(int fds[2]);

int __wrap_pipe(int fds[2]) {
    int r = __real_pipe(fds);
    dbg("DBG pipe([%d,%d]) = %d\n", fds[0], fds[1], r);
    return r;
}

extern pid_t __real_fork(void);

pid_t __wrap_fork(void) {
    pid_t r = __real_fork();
    dbg("DBG fork() = %d\n", (int)r);
    return r;
}

extern int __real_execve(const char *path, char *const argv[], char *const envp[]);

int __wrap_execve(const char *path, char *const argv[], char *const envp[]) {
    dbg("DBG execve(%s) enter\n", path);
    int r = __real_execve(path, argv, envp);
    dbg("DBG execve(%s) = %d errno=%d\n", path, r, errno);
    return r;
}

extern int __real_dup2(int oldfd, int newfd);

int __wrap_dup2(int oldfd, int newfd) {
    int r = __real_dup2(oldfd, newfd);
    dbg("DBG dup2(%d,%d) = %d errno=%d\n", oldfd, newfd, r, errno);
    return r;
}

extern int __real_fchdir(int fd);

int __wrap_fchdir(int fd) {
    dbg("DBG fchdir(%d) enter\n", fd);
    int r = __real_fchdir(fd);
    dbg("DBG fchdir(%d) = %d errno=%d\n", fd, r, errno);
    return r;
}

extern pid_t __real_waitpid(pid_t pid, int *status, int options);

pid_t __wrap_waitpid(pid_t pid, int *status, int options) {
    pid_t r = __real_waitpid(pid, status, options);
    dbg("DBG waitpid(%d, opt=%d) = %d st=%d errno=%d\n",
            (int)pid, options, (int)r, status ? *status : -999, errno);
    return r;
}

extern ssize_t __real_read(int fd, void *buf, size_t count);

ssize_t __wrap_read(int fd, void *buf, size_t count) {
    ssize_t r = __real_read(fd, buf, count);
    dbg("DBG read(%d, %u) = %d errno=%d\n", fd, (unsigned)count, (int)r, errno);
    return r;
}

extern int __real_close(int fd);

int __wrap_close(int fd) {
    dbg("DBG close(%d) enter\n", fd);
    int r = __real_close(fd);
    dbg("DBG close(%d) = %d\n", fd, r);
    return r;
}

extern int __real_fcntl(int fd, int cmd, ...);

int __wrap_fcntl(int fd, int cmd, ...) {
    long arg = 0;
    va_list ap;
    va_start(ap, cmd);
    arg = va_arg(ap, long);
    va_end(ap);
    dbg("DBG fcntl(%d, cmd=%d, arg=%ld) enter\n", fd, cmd, arg);
    int r = __real_fcntl(fd, cmd, arg);
    dbg("DBG fcntl(%d, cmd=%d) = %d errno=%d\n", fd, cmd, r, errno);
    return r;
}

/* lighttpd-internal brackets around the CGI spawn path (mod_cgi ->
 * cgi_create_env -> fdevent_*).  All non-variadic globals, safe to wrap. */
#include <sys/stat.h>

extern int __real_fdevent_open_cloexec(const char *pathname, int symlinks, int flags, mode_t mode);

int __wrap_fdevent_open_cloexec(const char *pathname, int symlinks, int flags, mode_t mode) {
    int r = __real_fdevent_open_cloexec(pathname, symlinks, flags, mode);
    dbg("DBG open_cloexec(%s, fl=%d) = %d errno=%d\n", pathname, flags, r, errno);
    return r;
}

extern int __real_fdevent_open_devnull(void);

int __wrap_fdevent_open_devnull(void) {
    int r = __real_fdevent_open_devnull();
    dbg("DBG open_devnull() = %d\n", r);
    return r;
}

extern int __real_fdevent_open_dirname(char *path, int symlinks);

int __wrap_fdevent_open_dirname(char *path, int symlinks) {
    dbg("DBG open_dirname(%s) enter\n", path);
    int r = __real_fdevent_open_dirname(path, symlinks);
    dbg("DBG open_dirname(%s) = %d\n", path, r);
    return r;
}

extern int __real_fdevent_pipe_cloexec(int *fds, unsigned int bufsz_hint);

int __wrap_fdevent_pipe_cloexec(int *fds, unsigned int bufsz_hint) {
    int r = __real_fdevent_pipe_cloexec(fds, bufsz_hint);
    dbg("DBG pipe_cloexec([%d,%d]) = %d\n", fds[0], fds[1], r);
    return r;
}

extern int __real_fdevent_fcntl_set_nb(int fd);

int __wrap_fdevent_fcntl_set_nb(int fd) {
    int r = __real_fdevent_fcntl_set_nb(fd);
    dbg("DBG fcntl_set_nb(%d) = %d errno=%d\n", fd, r, errno);
    return r;
}

extern pid_t __real_fdevent_fork_execve(const char *name, char *argv[], char *envp[], int fdin, int fdout, int fderr, int dfd);

pid_t __wrap_fdevent_fork_execve(const char *name, char *argv[], char *envp[], int fdin, int fdout, int fderr, int dfd) {
    dbg("DBG fork_execve(%s, in=%d out=%d err=%d dfd=%d) enter\n", name, fdin, fdout, fderr, dfd);
    pid_t r = __real_fdevent_fork_execve(name, argv, envp, fdin, fdout, fderr, dfd);
    dbg("DBG fork_execve(%s) = %d\n", name, (int)r);
    return r;
}

#include "buffer.h"

extern const struct stat *__real_stat_cache_path_stat(const buffer *name);

const struct stat *__wrap_stat_cache_path_stat(const buffer *name) {
    const struct stat *r = __real_stat_cache_path_stat(name);
    dbg("DBG stat_cache(%s) = %s\n", name->ptr ? name->ptr : "?", r ? "ok" : "NULL");
    return r;
}

extern void *__real_stat_cache_get_entry_open(const buffer *name, int symlinks);

void *__wrap_stat_cache_get_entry_open(const buffer *name, int symlinks) {
    void *r = __real_stat_cache_get_entry_open(name, symlinks);
    dbg("DBG sce_open(%s) = %s\n", name->ptr ? name->ptr : "?", r ? "ok" : "NULL");
    return r;
}

extern ssize_t __real_recv(int fd, void *buf, size_t len, int flags);

ssize_t __wrap_recv(int fd, void *buf, size_t len, int flags) {
    ssize_t r = __real_recv(fd, buf, len, flags);
    dbg("DBG recv(%d, %u) = %d errno=%d\n", fd, (unsigned)len, (int)r, errno);
    return r;
}

#include <sys/select.h>
#include <poll.h>

extern int __real_select(int nfds, fd_set *r, fd_set *w, fd_set *e, struct timeval *tv);

int __wrap_select(int nfds, fd_set *r, fd_set *w, fd_set *e, struct timeval *tv) {
    int ret = __real_select(nfds, r, w, e, tv);
    /* idle rounds stay quiet (logd ring overflow drops writes) */
    if (ret != 0)
        dbg("DBG select(nfds=%d) = %d errno=%d\n", nfds, ret, errno);
    return ret;
}

extern int __real_poll(struct pollfd *fds, nfds_t nfds, int timeout);

int __wrap_poll(struct pollfd *fds, nfds_t nfds, int timeout) {
    int ret = __real_poll(fds, nfds, timeout);
    /* logd drops writes when its ring is full: stay quiet on idle rounds
     * (same fd set, ret==0) so the CGI-relevant lines survive.  Dump the
     * full set whenever it changes or anything is ready. */
    static int last_nfds = -1;
    static int last_fds[32];
    int changed = (nfds != last_nfds);
    if (!changed) {
        for (nfds_t i = 0; i < nfds && i < 32; ++i)
            if (fds[i].fd != last_fds[i]) { changed = 1; break; }
    }
    if (changed || ret > 0) {
        for (nfds_t i = 0; i < nfds; ++i)
            dbg("DBG poll[%u](fd=%d ev=%d re=%d) to=%d ret=%d\n",
                (unsigned)i, fds[i].fd, fds[i].events, fds[i].revents, timeout, ret);
        last_nfds = (int)nfds;
        for (nfds_t i = 0; i < nfds && i < 32; ++i)
            last_fds[i] = fds[i].fd;
    }
    return ret;
}

extern void __real__exit(int status);

void __wrap__exit(int status) {
    dbg("DBG _exit(%d)\n", status);
    __real__exit(status);
}

/* exec's close_on_exec_fds() closes every inherited FD_CLOEXEC fd through
 * vfs_close() (libc-internal, not close()): each one is an ipc_call to the
 * fd's mount driver.  Bracket them to see which fd the exec'ing child
 * stalls on (fd origin is known from the earlier trace lines). */
extern int __real_vfs_close(int fd);

int __wrap_vfs_close(int fd) {
    dbg("DBG vfs_close(%d) enter ra=%p\n", fd, __builtin_return_address(0));
    int r = __real_vfs_close(fd);
    dbg("DBG vfs_close(%d) = %d\n", fd, r);
    return r;
}

/* TEMP DEBUG: response-write visibility (fd9 writev/send never traced) and
 * shutdown() result (connection_handle_shutdown branches on it). */
extern ssize_t __real_write(int fd, const void *buf, size_t count);

ssize_t __wrap_write(int fd, const void *buf, size_t count) {
    ssize_t r = __real_write(fd, buf, count);
    if (fd != 2 && fd != sock_dbg_fd)
        dbg("DBG write(%d, %u) = %d errno=%d\n", fd, (unsigned)count, (int)r, errno);
    return r;
}

#include <sys/uio.h>
extern ssize_t __real_writev(int fd, const struct iovec *iov, int iovcnt);

ssize_t __wrap_writev(int fd, const struct iovec *iov, int iovcnt) {
    ssize_t r = __real_writev(fd, iov, iovcnt);
    if (fd != 2 && fd != sock_dbg_fd) {
        size_t tot = 0;
        for (int i = 0; i < iovcnt; ++i) tot += iov[i].iov_len;
        dbg("DBG writev(%d, n=%d len=%u) = %d errno=%d\n", fd, iovcnt, (unsigned)tot, (int)r, errno);
    }
    return r;
}

extern ssize_t __real_send(int fd, const void *buf, size_t len, int flags);

ssize_t __wrap_send(int fd, const void *buf, size_t len, int flags) {
    ssize_t r = __real_send(fd, buf, len, flags);
    dbg("DBG send(%d, %u) = %d errno=%d\n", fd, (unsigned)len, (int)r, errno);
    return r;
}

extern int __real_shutdown(int fd, int how);

int __wrap_shutdown(int fd, int how) {
    int r = __real_shutdown(fd, how);
    dbg("DBG shutdown(%d, %d) = %d errno=%d\n", fd, how, r, errno);
    return r;
}