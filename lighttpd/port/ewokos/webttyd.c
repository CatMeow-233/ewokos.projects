/*
 * webttyd -- loopback tty relay for the web terminal (term.cgi).
 *
 * Session model copied from sshd: each session is a child connected through
 * a pipe pair (child stdin / child stdout+stderr), spawned with the same
 * dup2/env/setuid recipe as become_login_process().  The child execs the
 * requested command DIRECTLY (e.g. vim) so it exits back to the web terminal's
 * original shell when done; with an empty command it execs /bin/shell for an
 * interactive session.  sshd relays those pipes to an SSH socket; here the
 * relay side is a loopback-only TCP listener (127.0.0.1:7681) speaking a tiny
 * framed request protocol to per-request term.cgi clients:
 *
 *   request:  [u8 op][32B session id][u32 payload len][payload]
 *   response: [u8 status][u32 payload len][payload]
 *
 *   OPEN  (1): payload [i32 uid][i32 gid][u16 n user][user]
 *                    [u16 n home][home][u16 n cmd][cmd]
 *              spawns the child in cwd=home; cmd (may be empty) is exec'd
 *              directly, or /bin/shell when empty.  status 0 = ok.
 *   SEND  (2): payload = raw keystrokes -> child stdin pipe.
 *   POLL  (3): payload [u32 wait_ms]; drains the child output pipe
 *              (NL->CRLF expanded exactly like sshd's pty path) and
 *              returns it.  status 0 = data (len may be 0), 1 = EOF
 *              (child gone; len carries the last bytes), 2 = no session.
 *   CLOSE (4): kills the child and drops the session.
 *
 * Single process, poll()-driven like sshd's session loop: session output
 * pipes are drained continuously into a per-session ring so a full pipe
 * never wedges the child, and a POLL wait yields immediately when another
 * request arrives at the listener.  Loopback bind keeps the relay off the
 * LAN; term.cgi authenticates the browser session before talking here.
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <time.h>
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <ewoksys/proc.h>
#include <ewoksys/vfs.h>
#include <ewoksys/core.h>
#include <ewoksys/klog.h>
#include <setenv.h>

#define TTY_PORT      7681
#define MAX_SESS      8
#define RING_CAP      (64*1024)
#define REQ_MAX       (16*1024)
#define ID_LEN        32
#define IDLE_MAX      1800   /* seconds without a request -> drop session */

#define OP_OPEN   1
#define OP_SEND   2
#define OP_POLL   3
#define OP_CLOSE  4

typedef struct {
    int used;
    char id[ID_LEN + 1];
    int pid;
    int in_w;               /* write end -> child stdin */
    int out_r;              /* read end <- child stdout/stderr */
    int eof;
    time_t last_use;
    char ring[RING_CAP];
    size_t ring_len;
} sess_t;

static sess_t sess[MAX_SESS];
static int listen_fd = -1;

/* ---- little-endian framing helpers ---- */

static void put_u32(uint8_t* p, uint32_t v) {
    p[0] = v & 0xff; p[1] = (v >> 8) & 0xff;
    p[2] = (v >> 16) & 0xff; p[3] = (v >> 24) & 0xff;
}
static uint32_t get_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static uint16_t get_u16(const uint8_t* p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static int set_nonblock(int fd) {
    int fl = fcntl(fd, F_GETFL, 0);
    if(fl < 0) return -1;
    return fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

/* simple word splitting: turn a command line into argv on spaces/tabs */
static int split_argv(char* cmd, char** argv, int max) {
    int n = 0;
    char* p = cmd;
    while(*p && n < max - 1) {
        while(*p == ' ' || *p == '\t') p++;
        if(*p == 0) break;
        argv[n++] = p;
        while(*p && *p != ' ' && *p != '\t') p++;
        if(*p) { *p = 0; p++; }
    }
    argv[n] = NULL;
    return n;
}

/* monotonic milliseconds, for total-time deadlines */
static long mono_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000L + t.tv_nsec / 1000000L;
}

/* write everything, polling on POLLOUT when the pipe/socket is full.
 * Bounded by a TOTAL deadline: on EwokOS a stale readiness edge can make
 * poll() return instantly forever, so a per-poll timeout alone would spin
 * inside this call and wedge the single-threaded relay. */
static int write_all(int fd, const void* buf, size_t len, int timeout_ms) {
    const uint8_t* p = (const uint8_t*)buf;
    size_t done = 0;
    long start = mono_ms();
    while(done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if(n > 0) { done += (size_t)n; continue; }
        if(n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
            return -1;
        long now = mono_ms();
        if(now - start >= timeout_ms) return -1;
        struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
        long p0 = mono_ms();
        if(poll(&pfd, 1, (int)(timeout_ms - (now - start))) <= 0)
            return -1;
        if(mono_ms() - p0 < 1) usleep(1000); /* instant stale wake: back off */
    }
    return 0;
}

/* read everything, bounded by a TOTAL deadline (see write_all). */
static int read_all(int fd, void* buf, size_t len, int timeout_ms) {
    uint8_t* p = (uint8_t*)buf;
    size_t done = 0;
    long start = mono_ms();
    while(done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if(n > 0) { done += (size_t)n; continue; }
        if(n == 0) return -1; /* peer closed mid-request */
        if(errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
            return -1;
        long now = mono_ms();
        if(now - start >= timeout_ms) return -1;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        long p0 = mono_ms();
        if(poll(&pfd, 1, (int)(timeout_ms - (now - start))) <= 0)
            return -1;
        if(mono_ms() - p0 < 1) usleep(1000); /* instant stale wake: back off */
    }
    return 0;
}

/* ---- session table ---- */

static sess_t* sess_find(const char* id) {
    for(int i = 0; i < MAX_SESS; i++)
        if(sess[i].used && strncmp(sess[i].id, id, ID_LEN) == 0)
            return &sess[i];
    return NULL;
}

static void sess_destroy(sess_t* s) {
    if(s->pid > 1) {
        kill(s->pid, SIGKILL);
        waitpid(s->pid, NULL, 0);
    }
    if(s->in_w >= 0) close(s->in_w);
    if(s->out_r >= 0) close(s->out_r);
    s->used = 0;
    s->pid = -1;
    s->in_w = s->out_r = -1;
    s->ring_len = 0;
    s->eof = 0;
}

/* NL -> CRLF expansion, identical to sshd's pty output path */
static void ring_push(sess_t* s, const uint8_t* data, size_t len) {
    for(size_t i = 0; i < len; i++) {
        if(s->ring_len + 2 > RING_CAP) {
            /* extreme backlog: drop the oldest half ring (client stalled) */
            size_t drop = RING_CAP / 2;
            memmove(s->ring, s->ring + drop, s->ring_len - drop);
            s->ring_len -= drop;
        }
        if(data[i] == '\n' && (i == 0 || data[i-1] != '\r'))
            s->ring[s->ring_len++] = '\r';
        s->ring[s->ring_len++] = (char)data[i];
    }
}

/* drain the child output pipe into the ring; returns bytes drained,
 * sets s->eof on write-end close (read 0 / POLLHUP with empty pipe) */
static size_t sess_drain(sess_t* s) {
    uint8_t buf[4096];
    size_t got = 0;
    for(;;) {
        ssize_t n = read(s->out_r, buf, sizeof(buf));
        if(n > 0) {
            ring_push(s, buf, (size_t)n);
            got += (size_t)n;
            continue;
        }
        if(n == 0) { s->eof = 1; break; }
        if(errno == EAGAIN || errno == EWOULDBLOCK) break;
        if(errno == EINTR) continue;
        s->eof = 1;
        break;
    }
    return got;
}

/* ---- spawn: sshd become_login_process()/spawn_child_session() recipe ---- */

static int sess_open(const char* id, int uid, int gid,
        const char* user, const char* home, const char* cmd, int cfd) {
    if(sess_find(id) != NULL)
        return -1;
    sess_t* s = NULL;
    for(int i = 0; i < MAX_SESS; i++)
        if(!sess[i].used) { s = &sess[i]; break; }
    if(s == NULL)
        return -1;

    int in[2], out[2];
    if(pipe(in) != 0 || pipe(out) != 0) {
        slog("webttyd: session pipe failed\n");
        return -1;
    }

    fflush(stdout);
    int pid = fork();
    if(pid < 0) {
        slog("webttyd: fork failed: %s\n", strerror(errno));
        close(in[0]); close(in[1]); close(out[0]); close(out[1]);
        return -1;
    }
    if(pid == 0) {
        /* child: drop the relay side and every inherited session fd */
        close(in[1]);
        close(out[0]);
        if(listen_fd >= 0) close(listen_fd);
        /* the relay client socket must not leak into the shell/vim: a held
         * open description keeps the netd sock slot + pcb alive past our
         * close() and leaves a half-closed loopback connection lingering. */
        if(cfd >= 0) close(cfd);
        for(int i = 0; i < MAX_SESS; i++) {
            if(!sess[i].used) continue;
            if(sess[i].in_w >= 0) close(sess[i].in_w);
            if(sess[i].out_r >= 0) close(sess[i].out_r);
        }
        if(dup2(in[0], 0) < 0 || dup2(out[1], 1) < 0 ||
                dup2(out[1], 2) < 0 || dup2(in[0], VFS_BACKUP_FD0) < 0)
            _exit(2);
        close(in[0]);
        close(out[1]);

        setenv("CONSOLE_ID", "web", 1);
        setenv("HOME", home, 1);
        setenv("USER", user, 1);
        core_set_env("CONSOLE_ID", "web");
        core_set_env("HOME", home);
        core_set_env("USER", user);
        setgid(gid);
        setuid(uid);
        /* run in the caller's cwd (home carries it); fall back to / */
        if(chdir(home) != 0)
            chdir("/");
        setenv("PATH", "/sbin:/bin:/bin/x", 1);
        if(cmd[0] == 0) {
            /* no command: interactive shell session */
            char* argv[] = { "shell", NULL };
            execv("/bin/shell", argv);
        }
        else {
            /* exec the command DIRECTLY as the session child (e.g. vim), so
             * when it exits the session ends and the web terminal returns to
             * its original shell -- no intermediate shell left behind. */
            char* argv[64];
            split_argv((char*)cmd, argv, 64);
            execvp(argv[0], argv);
        }
        _exit(127);
    }

    close(in[0]);
    close(out[1]);
    set_nonblock(in[1]);
    set_nonblock(out[0]);

    memset(s, 0, sizeof(*s));
    s->used = 1;
    snprintf(s->id, sizeof(s->id), "%s", id);
    s->pid = pid;
    s->in_w = in[1];
    s->out_r = out[0];
    s->last_use = time(NULL);

    slog("webttyd: session %.8s pid=%d uid=%d\n", id, pid, uid);
    return 0;
}

/* ---- request handling ---- */

static int send_resp(int cfd, uint8_t status, const void* payload, size_t len) {
    uint8_t hdr[5];
    hdr[0] = status;
    put_u32(hdr + 1, (uint32_t)len);
    if(write_all(cfd, hdr, sizeof(hdr), 2000) != 0)
        return -1;
    if(len > 0 && write_all(cfd, payload, len, 2000) != 0)
        return -1;
    return 0;
}

static void handle_client(int cfd) {
    uint8_t hdr[1 + ID_LEN + 4];
    if(read_all(cfd, hdr, sizeof(hdr), 3000) != 0) {
        return;
    }
    uint8_t op = hdr[0];
    char id[ID_LEN + 1];
    memcpy(id, hdr + 1, ID_LEN);
    id[ID_LEN] = 0;
    uint32_t plen = get_u32(hdr + 1 + ID_LEN);
    if(plen > REQ_MAX)
        return;
    uint8_t* pl = malloc(plen + 1);
    if(pl == NULL)
        return;
    if(plen > 0 && read_all(cfd, pl, plen, 3000) != 0) {
        free(pl);
        return;
    }
    pl[plen] = 0;

    sess_t* s = sess_find(id);
    if(s != NULL)
        s->last_use = time(NULL);

    if(op == OP_OPEN) {
        /* payload: uid, gid, user, home, cmd */
        if(s != NULL || plen < 8 + 6) {
            slog("webttyd: open reject dup=%d plen=%u\n", s != NULL, (unsigned)plen);
            send_resp(cfd, 2, NULL, 0);
            free(pl);
            return;
        }
        int uid = (int)get_u32(pl);
        int gid = (int)get_u32(pl + 4);
        size_t off = 8;
        /* copy out: the wire fields are packed back-to-back, so an in-place
         * NUL terminator would clobber the next field's u16 length prefix */
        static char user[64], home[512], cmd[REQ_MAX + 1];
        char* dsts[] = { user, home, cmd };
        size_t caps[] = { sizeof(user), sizeof(home), sizeof(cmd) };
        int got = 0;
        for(int i = 0; i < 3; i++) {
            if(off + 2 > plen) break;
            uint16_t n = get_u16(pl + off);
            off += 2;
            if(off + n > plen || n >= caps[i]) break;
            memcpy(dsts[i], pl + off, n);
            dsts[i][n] = 0;
            off += n;
            got++;
        }
        if(got < 3) {
            slog("webttyd: open parse failed plen=%u off=%u got=%d\n",
                    (unsigned)plen, (unsigned)off, got);
            send_resp(cfd, 2, NULL, 0);
            free(pl);
            return;
        }
        int rc = sess_open(id, uid, gid, user, home, cmd, cfd);
        if(rc != 0)
            slog("webttyd: sess_open failed rc=%d uid=%d\n", rc, uid);
        send_resp(cfd, rc == 0 ? 0 : 2, NULL, 0);
        free(pl);
        return;
    }

    if(s == NULL) {
        send_resp(cfd, 2, NULL, 0);
        free(pl);
        return;
    }

    if(op == OP_SEND) {
        int rc = (plen > 0) ? write_all(s->in_w, pl, plen, 500) : 0;
        send_resp(cfd, rc == 0 ? 0 : 2, NULL, 0);
    }
    else if(op == OP_POLL) {
        uint32_t wait_ms = plen >= 4 ? get_u32(pl) : 0;
        if(wait_ms > 300) wait_ms = 300;
        /* serve buffered output first */
        sess_drain(s);
        int status = s->eof ? 1 : 0;
        if(s->ring_len == 0 && !s->eof && wait_ms > 0) {
            /* Wait on the session pipe ALONE: multi-fd poll() degrades to a
             * 1ms busy-loop in vfsd on EwokOS and starves core services.
             * Single-fd poll is a real kernel block; the main loop's 200ms
             * cadence bounds how long a queued request waits. */
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            struct pollfd pf;
            pf.fd = s->out_r; pf.events = POLLIN; pf.revents = 0;
            int rc = poll(&pf, 1, (int)wait_ms);
            if(rc > 0 && (pf.revents & (POLLIN | POLLHUP | POLLERR)))
                sess_drain(s);
            /* Enforce the wait contract: a stale readiness edge can make poll()
             * return instantly with no data. The browser re-polls the instant a
             * response lands, so an instant empty reply hot-loops the relay at
             * 100% CPU. If no data arrived and poll returned before wait_ms
             * elapsed, sleep the remainder so the pacing cannot collapse. */
            if(s->ring_len == 0 && !s->eof) {
                clock_gettime(CLOCK_MONOTONIC, &t1);
                long elapsed = (t1.tv_sec - t0.tv_sec) * 1000 +
                               (t1.tv_nsec - t0.tv_nsec) / 1000000;
                if(elapsed < (long)wait_ms) {
                    usleep((useconds_t)(wait_ms - elapsed) * 1000);
                    sess_drain(s);  /* catch output that arrived during the sleep */
                }
            }
            status = s->eof ? 1 : 0;
        }
        size_t n = s->ring_len;
        uint8_t* rh = malloc(n + 5);
        if(rh == NULL) {
            send_resp(cfd, 2, NULL, 0);
            free(pl);
            return;
        }
        rh[0] = (uint8_t)status;
        put_u32(rh + 1, (uint32_t)n);
        if(n > 0) memcpy(rh + 5, s->ring, n);
        write_all(cfd, rh, n + 5, 2000);
        s->ring_len = 0;
        free(rh);
    }
    else if(op == OP_CLOSE) {
        sess_destroy(s);
        send_resp(cfd, 0, NULL, 0);
    }
    else {
        send_resp(cfd, 2, NULL, 0);
    }
    free(pl);
}

/* ---- main loop ---- */

int main(void) {
    listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if(listen_fd < 0) {
        slog("webttyd: socket failed\n");
        return 1;
    }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(TTY_PORT);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); /* preinclude.h maps s_addr */
    /* netd keeps stale local endpoints on released pcbs; without
     * SO_REUSEADDR a restart after kill can never rebind the port. */
    int one = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if(bind(listen_fd, (struct sockaddr*)&addr, sizeof(addr)) != 0 ||
            listen(listen_fd, 4) != 0) {
        slog("webttyd: bind/listen failed\n");
        return 1;
    }
    /* Non-blocking listener: accept() drains the backlog until EAGAIN instead
     * of parking in vfs_block. A blocking accept that fails while poll keeps
     * reporting POLLIN (a stale netd readiness edge) otherwise tight-loops at
     * 100% CPU and saturates netd's worker pool, wedging every new session. */
    set_nonblock(listen_fd);
    slog("webttyd: listening on 127.0.0.1:%d\n", TTY_PORT);

    for(;;) {
        /* Single-fd poll only (see OP_POLL): multi-fd poll busy-loops in
         * vfsd on EwokOS.  Session pipes are drained on the same 200ms
         * cadence; the ring absorbs bursts so the child never wedges. */
        struct pollfd pf;
        pf.fd = listen_fd; pf.events = POLLIN; pf.revents = 0;
        int rc = poll(&pf, 1, 200);

        for(int i = 0; i < MAX_SESS; i++)
            if(sess[i].used && sess[i].out_r >= 0)
                sess_drain(&sess[i]);

        /* reap exited children; mark their sessions EOF */
        int status;
        int pid;
        while((pid = waitpid(-1, &status, WNOHANG)) > 0) {
            for(int i = 0; i < MAX_SESS; i++)
                if(sess[i].used && sess[i].pid == pid) {
                    sess_drain(&sess[i]);
                    sess[i].eof = 1;
                    sess[i].pid = -1;
                }
        }

        /* idle cleanup */
        time_t now = time(NULL);
        for(int i = 0; i < MAX_SESS; i++)
            if(sess[i].used && now - sess[i].last_use > IDLE_MAX) {
                slog("webttyd: idle session %.8s dropped\n", sess[i].id);
                sess_destroy(&sess[i]);
            }

        if(rc > 0 && (pf.revents & POLLIN)) {
            int got = 0;
            for(;;) {
                int cfd = accept(listen_fd, NULL, NULL);
                if(cfd < 0) {
                    break;  /* EAGAIN: backlog drained */
                }
                got = 1;
                handle_client(cfd);
                close(cfd);
            }
            /* poll said readable but accept yielded nothing: a stale readiness
             * edge or a backlog emptied by a racing client. Back off so the
             * loop never spins hammering netd with failing accept IPCs. */
            if(!got)
                usleep(5000);
        }
    }
    return 0;
}