# lighttpd — web server port with wolfSSL TLS

Cross-compiled port of upstream lighttpd 1.4.85, built **statically** with
the native `mod_wolfssl` module against the in-tree wolfSSL
(`system/network/libs/wolfssl`) — no OpenSSL anywhere.  With
`HAVE_WOLFSSL_SSL_H` the upstream `sys-crypto.h` also routes rand / MD5 /
SHA1 / ETag / auth hashing through wolfCrypt, so the whole binary needs no
`/dev/urandom` and no other crypto library.

| Directory | Content |
|---|---|
| `upstream` | Upstream lighttpd source tree (tag `lighttpd-1.4.85`, zero local diff) |
| `port/ewokos` | Hand-written `config.h`, `plugin-static.h` (24 static modules), `wolfssl/options.h` shim, `preinclude.h` (`s_addr` macro, `LIGHTTPD_EWOKOS_PORT`), ELF CGI (sysinfo/top/svcinfo), port-local `mod_status.c` (upstream copy + back-to-parent link) and `server.c` (upstream copy + clock-jump connection rebase) |
| `etc` | `lighttpd.conf` installed to `rootfs/etc/lighttpd.conf` |
| `www` | Sample docroot installed to `rootfs/www` |

## Build

```bash
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt
make clean
```

Optional syscall tracing for port diagnostics (wraps socket/fork/exec/
read/write/select/... through `port/ewokos/sockdbg.c`, logs to `/dev/log`):

```bash
make ARCH=aarch64 HW=virt EWOK_SOCK_DBG=1
```

The Makefile builds the host-side `lemon` parser generator into
`$(ARCH)/gen` (upstream stays untouched), builds wolfssl/socket SDK
archives on demand, and links:

```
-lwolfssl -lsocket -lz -lopenlibm $(EWOK_LIBC)
```

Products:

- `rootfs/sbin/lighttpd`
- `rootfs/etc/lighttpd.conf`, `rootfs/etc/lighttpd/server-cert.pem` +
  `server-key.pem` (wolfSSL test pair — replace for real use).  The key
  must be a **key-only** PEM in `ssl.privkey`: mod_wolfssl's key parser
  rejects a concatenated cert+key blob.
- `rootfs/www/index.html`, `rootfs/www/cgi-bin/sysinfo.cgi`

## Runtime

```sh
lighttpd -f /etc/lighttpd.conf      # daemonizes (fork works on EwokOS)
lighttpd -D -f /etc/lighttpd.conf   # or stay in foreground
```

- HTTP on :80, HTTPS on :443 (`ssl.engine`, `ssl.pemfile`).
- Logs go to `/tmp/lighttpd-error.log` / `/tmp/lighttpd-access.log`.
- CGI: EwokOS `execve()` has no shebang support, so CGI programs must be
  compiled ELF binaries (see `port/ewokos/sysinfo.cgi.c`); the config maps
  `.cgi` to direct execution.

## Platform notes

- IPv4 only; no PCRE in-tree, so `mod_rewrite`/`mod_redirect`/`mod_ssi`
  are not built.  `mod_deflate` is (zlib).
- `HAVE_SIGACTION` is intentionally unset: EwokOS has no
  `SA_SIGINFO`/`siginfo_t`, upstream assumes it whenever `HAVE_SIGACTION`
  is defined, so the plain `signal()` handler path is used.
- Host-side additions this port relies on (all in `system/`):
  `SO_REUSEADDR` (incl. TIME_WAIT reuse) and `TCP_NODELAY` in netd,
  `netinet/tcp.h`, `sa_family_t`, `MSG_*` constants, `h_errno` /
  `gethostbyaddr`, `inet_aton`, `sigjmp_buf`/`sigsetjmp`, `SIGHUP` and
  `SA_NOCLDSTOP`/`SA_NODEFER` constants, `fchdir`/`fstatat`/`fdopendir`/
  `setgroups`/`initgroups`, and a `wolfSSL_CertManagerLoadCRLFile` shim
  (`wolfssl/support/crl_file.c`) for the `NO_FILESYSTEM` build.
- EwokOS semantics fixed while validating this port (permanent, in
  `system/`):
  - `select()` exceptfds now reports only `POLLERR|POLLNVAL`; `POLLHUP`
    belongs in readfds.  The old mapping made lighttpd treat a CGI
    pipe's write-end close as an exception and kill the connection
    before the response body was drained.
  - `shutdown()` returns `ENOSYS`: EwokOS has no half-close (netd's
    `SOCK_CLOSE` fully tears the socket down), so mapping `SHUT_WR` onto
    it truncated in-flight responses.  lighttpd falls back to a plain
    `close()`, which still sends a graceful FIN.
  - wolfSSL `user_settings.h` no longer defines `WOLFSSL_USER_IO`: no
    in-tree consumer registers `CBIORecv`/`CBIOSend`, so the built-in
    `EmbedReceive`/`EmbedSend` socket callbacks must stay enabled or TLS
    handshakes fail with `SOCKET_ERROR_E` before any byte hits the wire.
  - `netinet/in.h` gained `in6_addr`/`sockaddr_in6` and `inet_pton()`
    gained an `AF_INET6` parser: wolfSSL's `OPENSSL_ALL` build forces
    `WOLFSSL_IP_ALT_NAME`, whose `MatchIPv6` needs those types even
    though the EwokOS stack itself remains IPv4-only.
- `mod_extforward`'s PROXY-protocol sniffing needs `MSG_PEEK`, which the
  stack does not implement — leave that feature unconfigured.

## QEMU validation (porting.qemu, aarch64 virt)

Verified end-to-end on the headless `porting.qemu` image (host forwards
8080→80, 8443→443):

- HTTP static page, HTTP CGI (`sysinfo.cgi`), HTTPS static page and
  HTTPS CGI all return 200 with correct bodies (TLSv1.3 handshake).
- Repeated mixed HTTP-CGI + HTTPS request rounds stay at 200.
- `killall lighttpd` followed by a fresh start rebinds :80/:443
  (`SO_REUSEADDR`) and serves 200 again.