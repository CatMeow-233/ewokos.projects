/*
 * term.cgi -- request/response backend for the web terminal (www/term.html).
 *
 * Actions (POST, application/x-www-form-urlencoded):
 *   login  user=&pass=          -> "OK <token>\n<user>\n<home>\n<uid>\n"
 *   exec   token=&cmd=          -> raw command output; new cwd in X-Term-Cwd
 *   ping   token=               -> "OK\n" + X-Term-Cwd (session resume)
 *   logout token=               -> "OK\n"
 *
 * Interactive console (vim & friends): the one-shot exec model has no tty,
 * so full-screen apps run in a real sshd-style shell session held by
 * webttyd (loopback relay, pipe stdio -- same spawn recipe as sshd):
 *   ttyopen  token=&cmd=        -> "OK <ttyid>\n" (spawns shell, feeds cmd)
 *   ttysend  token=&id=&keys=   -> "OK\n" (raw keystrokes incl. ESC)
 *   ttypoll  token=&id=&wait=   -> raw output bytes; X-Tty-Eof: 1 when the
 *                                  shell exited
 *   ttyclose token=&id=         -> "OK\n"
 *
 * Credentials go through sessiond (session_check), exactly like sshd.
 * Each exec forks /bin/shell -c with the session uid/gid and login env
 * (CONSOLE_ID/HOME/USER), so commands behave like a console one-shot.
 * The shell line is prefixed with "cd <cwd>" (the builtin, which works
 * in the exec'd shell even where the CGI child's chdir IPC fails) and
 * suffixed with "; echo <marker>; pwd"; the trailing marker line carries
 * the post-command cwd back into the session file, which gives
 * persistent `cd` across requests without a resident daemon.
 * Session files live in /tmp/webterm (fallback /home/root/.webterm).
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <time.h>
#include <poll.h>
#include <sys/wait.h>
#include <sys/stat.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <ewoksys/session.h>
#include <ewoksys/core.h>
#include <setenv.h>

#define TOKEN_LEN      32
#define CMD_MAX        4096
#define OUT_CAP        (256*1024)
#define CWD_MARKER     "__EWOK_TERM_CWD__"
#define SESS_DIR_TMP   "/tmp/webterm"
#define SESS_DIR_HOME  "/home/root/.webterm"

static char g_body[CMD_MAX + 512];
static char g_cwd[512], g_home[512], g_user[64];
static int g_uid, g_gid;

/* ---- form helpers ---- */

static int hexval(char c) {
    if(c >= '0' && c <= '9') return c - '0';
    if(c >= 'a' && c <= 'f') return c - 'a' + 10;
    if(c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void url_decode(char* dst, size_t dstsz, const char* src) {
    size_t o = 0;
    for(; *src != 0 && o + 1 < dstsz; src++) {
        if(*src == '%' && hexval(src[1]) >= 0 && hexval(src[2]) >= 0) {
            dst[o++] = (char)(hexval(src[1])*16 + hexval(src[2]));
            src += 2;
        }
        else if(*src == '+')
            dst[o++] = ' ';
        else
            dst[o++] = *src;
    }
    dst[o] = 0;
}

/* fetch one form field (decoded) into dst; returns 1 when present */
static int form_get(const char* body, const char* key, char* dst, size_t dstsz) {
    size_t klen = strlen(key);
    const char* p = body;
    dst[0] = 0;
    while(p != NULL && *p != 0) {
        const char* eq = strchr(p, '=');
        const char* amp = strchr(p, '&');
        if(eq != NULL && (amp == NULL || eq < amp) &&
                (size_t)(eq - p) == klen && strncmp(p, key, klen) == 0) {
            char raw[CMD_MAX + 64];
            size_t n = amp != NULL ? (size_t)(amp - eq - 1) : strlen(eq + 1);
            if(n >= sizeof(raw)) n = sizeof(raw) - 1;
            memcpy(raw, eq + 1, n);
            raw[n] = 0;
            url_decode(dst, dstsz, raw);
            return 1;
        }
        p = amp != NULL ? amp + 1 : NULL;
    }
    return 0;
}

/* ---- session store ---- */

static int token_valid(const char* t) {
    if(strlen(t) != TOKEN_LEN) return 0;
    for(int i = 0; i < TOKEN_LEN; i++)
        if(hexval(t[i]) < 0) return 0;
    return 1;
}

static void session_path(char* buf, size_t sz, const char* dir, const char* tok) {
    snprintf(buf, sz, "%s/%s", dir, tok);
}

static int session_read(const char* tok) {
    char path[256];
    const char* dirs[] = { SESS_DIR_TMP, SESS_DIR_HOME };
    for(int i = 0; i < 2; i++) {
        session_path(path, sizeof(path), dirs[i], tok);
        FILE* f = fopen(path, "r");
        if(f == NULL) continue;
        int ok = fscanf(f, "%511s %511s %63s %d %d",
                g_cwd, g_home, g_user, &g_uid, &g_gid) == 5;
        fclose(f);
        if(ok) return 1;
    }
    return 0;
}

static void session_write(const char* tok) {
    char path[256];
    const char* dirs[] = { SESS_DIR_TMP, SESS_DIR_HOME };
    for(int i = 0; i < 2; i++) {
        mkdir(dirs[i], 0700); /* EEXIST is fine */
        session_path(path, sizeof(path), dirs[i], tok);
        FILE* f = fopen(path, "w");
        if(f == NULL) continue;
        fprintf(f, "%s %s %s %d %d\n", g_cwd, g_home, g_user, g_uid, g_gid);
        fclose(f);
        return;
    }
}

static void session_drop(const char* tok) {
    char path[256];
    session_path(path, sizeof(path), SESS_DIR_TMP, tok);
    unlink(path);
    session_path(path, sizeof(path), SESS_DIR_HOME, tok);
    unlink(path);
}

/* ---- responses ---- */

static void reply_text(const char* fmt, const char* a, const char* b,
        const char* c, const char* d) {
    printf("Content-Type: text/plain; charset=utf-8\r\n"
           "Cache-Control: no-store\r\n\r\n");
    printf(fmt, a, b, c, d);
    fflush(stdout);
}

static void reply_err(const char* msg) {
    printf("Content-Type: text/plain; charset=utf-8\r\n"
           "Cache-Control: no-store\r\n\r\n"
           "ERR %s\n", msg);
    fflush(stdout);
}

/* ---- exec ---- */

static void run_command(const char* tok, const char* cmd) {
    /* cd is done by the shell builtin: chdir() from the CGI fork child
     * needs a vfsd IPC that does not survive there, while the builtin
     * inside the exec'd shell is proven to work.  No quoting: the shell
     * cd takes the raw argument. */
    char wrapper[CMD_MAX + 640];
    snprintf(wrapper, sizeof(wrapper), "cd %s; %s; echo %s; pwd",
            g_cwd, cmd, CWD_MARKER);

    int fds[2];
    if(pipe(fds) != 0) {
        reply_err("pipe failed");
        return;
    }
    fflush(stdout); /* drain CGI headers/buffer before fork */
    int pid = fork();
    if(pid == 0) {
        dup2(fds[1], 1);
        dup2(fds[1], 2);
        close(fds[0]);
        close(fds[1]);
        setenv("CONSOLE_ID", "web", 1);
        setenv("HOME", g_home, 1);
        setenv("USER", g_user, 1);
        setenv("EWOK_SHELL_CMD", wrapper, 1);
        core_set_env("CONSOLE_ID", "web");
        core_set_env("HOME", g_home);
        core_set_env("USER", g_user);
        core_set_env("EWOK_SHELL_CMD", wrapper);
        setgid(g_gid);
        setuid(g_uid);
        char* argv[] = { "shell", "-c", NULL };
        execv("/bin/shell", argv);
        printf("execv /bin/shell failed\n");
        _exit(1);
    }
    if(pid < 0) {
        close(fds[0]);
        close(fds[1]);
        reply_err("fork failed");
        return;
    }
    close(fds[1]);

    char* out = malloc(OUT_CAP + 512);
    size_t used = 0;
    if(out != NULL) {
        char buf[4096];
        ssize_t n;
        while((n = read(fds[0], buf, sizeof(buf))) > 0) {
            if(used < OUT_CAP) {
                size_t keep = (size_t)n;
                if(used + keep > OUT_CAP) keep = OUT_CAP - used;
                memcpy(out + used, buf, keep);
                used += keep;
            }
            /* beyond the cap: keep draining so the child never blocks */
        }
        out[used] = 0;
    }
    close(fds[0]);
    int status;
    waitpid(pid, &status, 0);

    /* split trailing "<marker><cwd>\n" off the output.  /bin/echo emits no
     * trailing newline, so the marker glues to the pwd line (and possibly
     * to an unterminated last output line); the last bare marker wins. */
    const char* newcwd = g_cwd;
    char cwdbuf[512];
    if(out != NULL) {
        char* m = NULL;
        for(char* p = out; (p = strstr(p, CWD_MARKER)) != NULL; p++)
            m = p; /* last occurrence wins */
        if(m != NULL) {
            *m = 0;
            used = (size_t)(m - out);
            snprintf(cwdbuf, sizeof(cwdbuf), "%s", m + strlen(CWD_MARKER));
            size_t l = strlen(cwdbuf);
            while(l > 0 && (cwdbuf[l-1] == '\n' || cwdbuf[l-1] == '\r'))
                cwdbuf[--l] = 0;
            if(l > 0) newcwd = cwdbuf;
        }
    }
    snprintf(g_cwd, sizeof(g_cwd), "%s", newcwd);
    session_write(tok);

    printf("Content-Type: text/plain; charset=utf-8\r\n"
           "Cache-Control: no-store\r\n"
           "X-Term-Cwd: %s\r\n\r\n", g_cwd);
    if(out != NULL) {
        fwrite(out, 1, used, stdout);
        free(out);
    }
    fflush(stdout);
}

/* ---- interactive tty via webttyd (sshd-style pipe sessions) ---- */

#define TTY_PORT   7681
#define OP_OPEN    1
#define OP_SEND    2
#define OP_POLL    3
#define OP_CLOSE   4

static void put_u32(unsigned char* p, uint32_t v) {
    p[0] = v & 0xff; p[1] = (v >> 8) & 0xff;
    p[2] = (v >> 16) & 0xff; p[3] = (v >> 24) & 0xff;
}
static uint32_t get_u32(const unsigned char* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
        ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static void put_u16(unsigned char* p, uint16_t v) {
    p[0] = v & 0xff; p[1] = (v >> 8) & 0xff;
}

static long mono_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000L + t.tv_nsec / 1000000L;
}

static int relay_write_all(int fd, const void* buf, size_t len) {
    const unsigned char* p = (const unsigned char*)buf;
    size_t done = 0;
    long start = mono_ms();
    while(done < len) {
        ssize_t n = write(fd, p + done, len - done);
        if(n > 0) { done += (size_t)n; continue; }
        if(n < 0 && errno != EAGAIN && errno != EINTR) return -1;
        long now = mono_ms();
        if(now - start >= 2000) return -1;
        struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
        long p0 = mono_ms();
        if(poll(&pfd, 1, (int)(2000 - (now - start))) <= 0) return -1;
        if(mono_ms() - p0 < 1) usleep(1000); /* instant stale wake: back off */
    }
    return 0;
}

static int relay_read_all(int fd, void* buf, size_t len, int timeout_ms) {
    unsigned char* p = (unsigned char*)buf;
    size_t done = 0;
    long start = mono_ms();
    while(done < len) {
        ssize_t n = read(fd, p + done, len - done);
        if(n > 0) { done += (size_t)n; continue; }
        if(n == 0) return -1;
        if(errno != EAGAIN && errno != EINTR) return -1;
        long now = mono_ms();
        if(now - start >= timeout_ms) return -1;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        long p0 = mono_ms();
        if(poll(&pfd, 1, (int)(timeout_ms - (now - start))) <= 0) return -1;
        if(mono_ms() - p0 < 1) usleep(1000); /* instant stale wake: back off */
    }
    return 0;
}

/* one framed request/response round trip to the loopback relay.
 * resp payload is malloc'd; caller frees. returns status byte or -1. */
static char g_relay_err[64];
static int relay_call(uint8_t op, const char* id,
        const void* payload, size_t plen,
        unsigned char** resp, size_t* resp_len) {
    *resp = NULL;
    *resp_len = 0;
    g_relay_err[0] = 0;
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if(fd < 0) { snprintf(g_relay_err, sizeof(g_relay_err), "socket: %s", strerror(errno)); return -1; }
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(TTY_PORT);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); /* preinclude.h maps s_addr */
    /* non-blocking connect with a total deadline: a blocking connect() on a
     * wedged loopback listener never returns and leaves this CGI resident. */
    int fl = fcntl(fd, F_GETFL, 0);
    fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    if(connect(fd, (struct sockaddr*)&addr, sizeof(addr)) != 0) {
        if(errno != EINPROGRESS && errno != EAGAIN && errno != EWOULDBLOCK) {
            snprintf(g_relay_err, sizeof(g_relay_err), "connect: %s", strerror(errno));
            close(fd);
            return -1;
        }
        struct pollfd pfd = { .fd = fd, .events = POLLOUT, .revents = 0 };
        if(poll(&pfd, 1, 2000) <= 0) {
            snprintf(g_relay_err, sizeof(g_relay_err), "connect: timeout");
            close(fd);
            return -1;
        }
        int soerr = 0; socklen_t sl = sizeof(soerr);
        if(getsockopt(fd, SOL_SOCKET, SO_ERROR, &soerr, &sl) != 0 || soerr != 0) {
            snprintf(g_relay_err, sizeof(g_relay_err), "connect: %s", strerror(soerr ? soerr : errno));
            close(fd);
            return -1;
        }
    }
    unsigned char hdr[1 + TOKEN_LEN + 4];
    hdr[0] = op;
    memcpy(hdr + 1, id, TOKEN_LEN);
    put_u32(hdr + 1 + TOKEN_LEN, (uint32_t)plen);
    if(relay_write_all(fd, hdr, sizeof(hdr)) != 0 ||
            (plen > 0 && relay_write_all(fd, payload, plen) != 0)) {
        snprintf(g_relay_err, sizeof(g_relay_err), "send: %s", strerror(errno));
        close(fd);
        return -1;
    }
    unsigned char rh[5];
    if(relay_read_all(fd, rh, sizeof(rh), 3000) != 0) {
        snprintf(g_relay_err, sizeof(g_relay_err), "recv hdr: %s", strerror(errno));
        close(fd);
        return -1;
    }
    uint32_t n = get_u32(rh + 1);
    if(n > OUT_CAP) {
        snprintf(g_relay_err, sizeof(g_relay_err), "recv len %u", (unsigned)n);
        close(fd);
        return -1;
    }
    unsigned char* buf = malloc(n + 1);
    if(buf == NULL) {
        snprintf(g_relay_err, sizeof(g_relay_err), "oom");
        close(fd);
        return -1;
    }
    if(n > 0 && relay_read_all(fd, buf, n, 3000) != 0) {
        snprintf(g_relay_err, sizeof(g_relay_err), "recv body: %s", strerror(errno));
        free(buf);
        close(fd);
        return -1;
    }
    buf[n] = 0;
    close(fd);
    *resp = buf;
    *resp_len = n;
    return rh[0];
}

static void gen_id(char* id) {
    srand((unsigned)time(NULL) ^ (unsigned)getpid() ^ (unsigned)rand());
    for(int i = 0; i < TOKEN_LEN; i++)
        id[i] = "0123456789abcdef"[rand() % 16];
    id[TOKEN_LEN] = 0;
}

static void tty_open(const char* cmd) {
    char id[TOKEN_LEN + 1];
    gen_id(id);
    /* webttyd execs the command directly as the session child and chdirs to
     * the "home" field, so pass the raw command and the session cwd (no shell
     * "cd" line -- that would leave an intermediate shell after the command). */
    unsigned char pl[CMD_MAX + 1280];
    size_t off = 0;
    put_u32(pl + off, (uint32_t)g_uid); off += 4;
    put_u32(pl + off, (uint32_t)g_gid); off += 4;
    const char* strs[] = { g_user, g_cwd, cmd };
    for(int i = 0; i < 3; i++) {
        size_t n = strlen(strs[i]);
        put_u16(pl + off, (uint16_t)n); off += 2;
        memcpy(pl + off, strs[i], n); off += n;
    }
    unsigned char* resp = NULL;
    size_t rlen = 0;
    int st = relay_call(OP_OPEN, id, pl, off, &resp, &rlen);
    free(resp);
    if(st != 0) {
        char msg[128];
        snprintf(msg, sizeof(msg), "tty relay unavailable (webttyd not running?) %s",
                g_relay_err);
        reply_err(msg);
        return;
    }
    reply_text("OK %s\n", id, "", "", "");
}

static void tty_send(const char* id, const char* keys) {
    unsigned char* resp = NULL;
    size_t rlen = 0;
    int st = relay_call(OP_SEND, id, keys, strlen(keys), &resp, &rlen);
    free(resp);
    if(st != 0) {
        reply_err("tty session gone");
        return;
    }
    reply_text("OK\n", "", "", "", "");
}

static void tty_poll(const char* id, const char* waitstr) {
    unsigned char pl[4];
    put_u32(pl, (uint32_t)strtoul(waitstr, NULL, 10));
    unsigned char* resp = NULL;
    size_t rlen = 0;
    int st = relay_call(OP_POLL, id, pl, sizeof(pl), &resp, &rlen);
    if(st < 0 || st == 2) {
        free(resp);
        printf("Content-Type: application/octet-stream\r\n"
               "Cache-Control: no-store\r\n"
               "X-Tty-Eof: 1\r\n\r\n");
        fflush(stdout);
        return;
    }
    printf("Content-Type: application/octet-stream\r\n"
           "Cache-Control: no-store\r\n"
           "X-Tty-Eof: %d\r\n\r\n", st == 1 ? 1 : 0);
    if(rlen > 0)
        fwrite(resp, 1, rlen, stdout);
    free(resp);
    fflush(stdout);
}

static void tty_close(const char* id) {
    unsigned char* resp = NULL;
    size_t rlen = 0;
    relay_call(OP_CLOSE, id, NULL, 0, &resp, &rlen);
    free(resp);
    reply_text("OK\n", "", "", "", "");
}

int main(void) {
    char action[16], tok[64], user[64], pass[96], cmd[CMD_MAX + 1];
    long clen = 0;
    const char* cl = getenv("CONTENT_LENGTH");
    if(cl != NULL) clen = strtol(cl, NULL, 10);
    if(clen < 0 || clen >= (long)sizeof(g_body)) clen = 0;
    size_t got = fread(g_body, 1, (size_t)clen, stdin);
    g_body[got] = 0;

    form_get(g_body, "action", action, sizeof(action));
    form_get(g_body, "token", tok, sizeof(tok));

    if(strcmp(action, "login") == 0) {
        form_get(g_body, "user", user, sizeof(user));
        form_get(g_body, "pass", pass, sizeof(pass));
        session_info_t info;
        memset(&info, 0, sizeof(info));
        if(user[0] == 0 || session_check(user, pass, &info) != 0) {
            reply_err("invalid username or password");
            return 0;
        }
        char token[TOKEN_LEN + 1];
        srand((unsigned)time(NULL) ^ (unsigned)getpid());
        for(int i = 0; i < TOKEN_LEN; i++)
            token[i] = "0123456789abcdef"[rand() % 16];
        token[TOKEN_LEN] = 0;
        snprintf(g_cwd, sizeof(g_cwd), "%s", info.home[0] != 0 ? info.home : "/");
        snprintf(g_home, sizeof(g_home), "%s", g_cwd);
        snprintf(g_user, sizeof(g_user), "%s", info.user);
        g_uid = info.uid;
        g_gid = info.gid;
        session_write(token);
        char uidstr[16];
        snprintf(uidstr, sizeof(uidstr), "%d", info.uid);
        reply_text("OK %s\n%s\n%s\n%s\n", token, info.user, g_home, uidstr);
        return 0;
    }

    if(!token_valid(tok) || !session_read(tok)) {
        reply_err("session expired, login again");
        return 0;
    }

    if(strcmp(action, "exec") == 0) {
        form_get(g_body, "cmd", cmd, sizeof(cmd));
        run_command(tok, cmd);
        return 0;
    }
    if(strcmp(action, "ttyopen") == 0) {
        form_get(g_body, "cmd", cmd, sizeof(cmd));
        tty_open(cmd);
        return 0;
    }
    if(strcmp(action, "ttysend") == 0 || strcmp(action, "ttypoll") == 0 ||
            strcmp(action, "ttyclose") == 0) {
        char id[TOKEN_LEN + 1];
        form_get(g_body, "id", id, sizeof(id));
        if(!token_valid(id)) {
            reply_err("bad tty id");
            return 0;
        }
        if(strcmp(action, "ttysend") == 0) {
            form_get(g_body, "keys", cmd, sizeof(cmd));
            tty_send(id, cmd);
        }
        else if(strcmp(action, "ttypoll") == 0) {
            char wait[16];
            if(!form_get(g_body, "wait", wait, sizeof(wait)))
                snprintf(wait, sizeof(wait), "200");
            tty_poll(id, wait);
        }
        else {
            tty_close(id);
        }
        return 0;
    }
    if(strcmp(action, "ping") == 0) {
        printf("Content-Type: text/plain; charset=utf-8\r\n"
               "Cache-Control: no-store\r\n"
               "X-Term-Cwd: %s\r\n\r\nOK\n", g_cwd);
        fflush(stdout);
        return 0;
    }
    if(strcmp(action, "logout") == 0) {
        session_drop(tok);
        reply_text("OK\n", "", "", "", "");
        return 0;
    }
    reply_err("unknown action");
    return 0;
}