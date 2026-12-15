SYS_DIR = ../../system
# Default ARCH/HW exactly like projects/make.inc so a bare `make` here works
# without a machine env (same idiom as projects/git).
ifeq ($(ARCH),)
ARCH=aarch64
endif
ifeq ($(HW),)
HW=virt
endif
include $(SYS_DIR)/platform/$(ARCH)/make.rule

BUILD_DIR = $(SYS_DIR)/build_$(ARCH)/$(HW)
TARGET_DIR = $(BUILD_DIR)/rootfs
UPSTREAM = upstream
PORT = port/ewokos
GEN = $(ARCH)/gen

# lemon is a BUILD-host parser generator (configparser.y -> configparser.c);
# it never runs on the target, so compile it with the host compiler.
HOSTCC ?= cc

# Core sources, mirroring upstream src/Makefile.am common_src + src
# (win32 files excluded; they compile to empty TUs off _WIN32 anyway).
COMMON_SRCS = \
	src/base64.c src/buffer.c src/burl.c src/log.c \
	src/http_header.c src/http_kv.c src/http_status.c src/keyvalue.c \
	src/chunk.c src/http_chunk.c src/fdevent.c src/fdevent_fdnode.c \
	src/gw_backend.c src/stat_cache.c src/http_etag.c src/array.c \
	src/algo_md5.c src/algo_sha1.c src/algo_splaytree.c \
	src/configfile-glue.c src/http-header-glue.c src/http_cgi.c \
	src/http_date.c src/plugin.c src/reqpool.c src/request.c \
	src/sock_addr.c src/rand.c src/fdlog_maint.c src/fdlog.c \
	src/sys-setjmp.c src/ck.c

CORE_SRCS = \
	src/response.c src/connections.c src/h1.c \
	src/sock_addr_cache.c src/network.c src/network_write.c \
	src/fdevent_impl.c src/http_range.c src/data_config.c src/configfile.c \
	src/h2.c src/ls-hpack/lshpack.c src/algo_xxhash.c

# Static modules; keep in sync with port/ewokos/plugin-static.h.
# mod_wolfssl is the TLS module (native wolfSSL API, links SDK libwolfssl).
# mod_status and server.c are built from port-local copies (see rules
# below), not upstream.
MOD_SRCS = \
	src/mod_access.c src/mod_accesslog.c src/mod_ajp13.c src/mod_alias.c \
	src/mod_auth.c src/mod_auth_api.c src/mod_authn_file.c src/mod_cgi.c \
	src/mod_deflate.c src/mod_dirlisting.c src/mod_evhost.c src/mod_expire.c \
	src/mod_extforward.c src/mod_fastcgi.c src/mod_indexfile.c \
	src/mod_proxy.c src/mod_scgi.c src/mod_setenv.c src/mod_simple_vhost.c \
	src/mod_sockproxy.c src/mod_staticfile.c \
	src/mod_userdir.c src/mod_wolfssl.c src/mod_wstunnel.c

SRCS = $(COMMON_SRCS) $(CORE_SRCS) $(MOD_SRCS)
OBJS = $(patsubst %.c,$(ARCH)/%.o,$(SRCS)) $(ARCH)/src/server.o $(ARCH)/src/mod_status.o $(GEN)/configparser.o

CFLAGS += -O2 -ffreestanding \
	-DHAVE_CONFIG_H -DHAVE_VERSIONSTAMP_H -DLIGHTTPD_STATIC \
	-DWOLFSSL_USER_SETTINGS \
	-DWOLFSSL_NO_ML_KEM \
	-include $(PORT)/preinclude.h \
	-I$(PORT) -I$(PORT)/include -I$(GEN) -I$(UPSTREAM)/src \
	-I$(BUILD_DIR)/include \
	-Wno-unused-parameter -Wno-sign-compare

LDFLAGS = -L $(BUILD_DIR)/lib

# Optional syscall tracing for port diagnostics: make EWOK_SOCK_DBG=1
ifdef EWOK_SOCK_DBG
OBJS += $(ARCH)/port/ewokos/sockdbg.o
DBG_LDFLAGS = --wrap=socket --wrap=pipe --wrap=fork --wrap=execve \
	--wrap=dup2 --wrap=fchdir --wrap=waitpid --wrap=read --wrap=close --wrap=fcntl \
	--wrap=fdevent_open_cloexec --wrap=fdevent_open_devnull \
	--wrap=fdevent_open_dirname --wrap=fdevent_pipe_cloexec \
	--wrap=fdevent_fcntl_set_nb --wrap=fdevent_fork_execve \
	--wrap=stat_cache_path_stat --wrap=stat_cache_get_entry_open \
	--wrap=recv --wrap=select --wrap=poll --wrap=_exit --wrap=vfs_close \
	--wrap=write --wrap=writev --wrap=send --wrap=shutdown
endif

TASK = $(TARGET_DIR)/sbin/lighttpd
SYSINFO_CGI = $(TARGET_DIR)/www/cgi-bin/sysinfo.cgi
TOP_CGI = $(TARGET_DIR)/www/cgi-bin/top.cgi
SVCINFO_CGI = $(TARGET_DIR)/www/cgi-bin/svcinfo.cgi
TERM_CGI = $(TARGET_DIR)/www/cgi-bin/term.cgi
WEBTTYD = $(TARGET_DIR)/sbin/webttyd

all: $(TASK) $(SYSINFO_CGI) $(TOP_CGI) $(SVCINFO_CGI) $(TERM_CGI) $(WEBTTYD) install-data

# SDK prerequisites: wolfssl/socket come from the system network libs (build
# them on demand like projects/git does for libtinyhttpsc); libz/libewoksys
# are staged by the regular system build before projs runs.
$(BUILD_DIR)/lib/libwolfssl.a $(BUILD_DIR)/lib/libsocket.a:
	$(MAKE) -C $(SYS_DIR)/network/libs ARCH="$(ARCH)" HW="$(HW)" wolfssl

$(TASK): $(OBJS) $(BUILD_DIR)/lib/libwolfssl.a $(BUILD_DIR)/lib/libsocket.a \
		$(BUILD_DIR)/lib/libz.a $(BUILD_DIR)/lib/libewoksys.a
	$(LD) -Ttext=100 $(OBJS) -o $(TASK) $(LDFLAGS) $(DBG_LDFLAGS) \
		-lwolfssl -lsocket -lz -lopenlibm $(EWOK_LIBC)

$(ARCH)/%.o: $(UPSTREAM)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

# Port-local mod_status: identical to upstream except a back-to-parent
# link on the HTML status page (upstream submodule stays at zero diff).
$(ARCH)/src/mod_status.o: $(PORT)/mod_status.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

# Port-local server.c: identical to upstream except the EwokOS clock-jump
# connection rebase (LIGHTTPD_EWOKOS_PORT); upstream stays at zero diff.
$(ARCH)/src/server.o: $(PORT)/server.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

$(ARCH)/port/ewokos/sockdbg.o: $(PORT)/sockdbg.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c -o $@ $<

# Generated parser: lemon runs on the host, output stays out of upstream/.
$(GEN)/lemon: $(UPSTREAM)/src/lemon.c
	@mkdir -p $(GEN)
	$(HOSTCC) -O2 -o $@ $<

$(GEN)/configparser.c $(GEN)/configparser.h: $(UPSTREAM)/src/configparser.y $(UPSTREAM)/src/lempar.c $(GEN)/lemon
	@mkdir -p $(GEN)
	$(GEN)/lemon -q -T$(UPSTREAM)/src/lempar.c -d$(GEN) $(UPSTREAM)/src/configparser.y

$(GEN)/configparser.o: $(GEN)/configparser.c $(GEN)/configparser.h
	$(CC) $(CFLAGS) -c -o $@ $(GEN)/configparser.c

$(GEN)/versionstamp.h:
	@mkdir -p $(GEN)
	@echo '#define REPO_VERSION "-ewokos"' > $@

$(ARCH)/src/server.o: $(GEN)/versionstamp.h
$(ARCH)/src/configfile.o: $(GEN)/configparser.h

# CGI programs: EwokOS execve() has no shebang support, so they are real ELFs.
# sysinfo page: serves www/sysinfo.html; ?j=1 execs /bin/sysinfo -j (JSON
# feed for the console-layout dashboard, built by system/basic/bin/sysinfo).
$(SYSINFO_CGI): $(PORT)/sysinfo.cgi.c $(BUILD_DIR)/lib/libewoksys.a
	@mkdir -p $(dir $@) $(ARCH)
	$(CC) $(CFLAGS) -c -o $(ARCH)/sysinfo.cgi.o $(PORT)/sysinfo.cgi.c
	$(LD) -Ttext=100 $(ARCH)/sysinfo.cgi.o -o $@ $(LDFLAGS) $(EWOK_LIBC)
	chmod 755 $@

# top page: serves www/top.html; ?j=1 execs /bin/top -j (add &t=1 for the
# thread view), the JSON feed for the console-layout process dashboard.
$(TOP_CGI): $(PORT)/top.cgi.c $(BUILD_DIR)/lib/libewoksys.a
	@mkdir -p $(dir $@) $(ARCH)
	$(CC) $(CFLAGS) -c -o $(ARCH)/top.cgi.o $(PORT)/top.cgi.c
	$(LD) -Ttext=100 $(ARCH)/top.cgi.o -o $@ $(LDFLAGS) $(EWOK_LIBC)
	chmod 755 $@

# svcinfo page: serves www/svcinfo.html; ?j=1 execs /bin/svcinfo -j.
$(SVCINFO_CGI): $(PORT)/svcinfo.cgi.c $(BUILD_DIR)/lib/libewoksys.a
	@mkdir -p $(dir $@) $(ARCH)
	$(CC) $(CFLAGS) -c -o $(ARCH)/svcinfo.cgi.o $(PORT)/svcinfo.cgi.c
	$(LD) -Ttext=100 $(ARCH)/svcinfo.cgi.o -o $@ $(LDFLAGS) $(EWOK_LIBC)
	chmod 755 $@

# web terminal backend: sessiond auth + per-request /bin/shell -c with a
# session-file cwd (see port/ewokos/term.cgi.c and www/term.html).  The
# tty* actions talk to webttyd over loopback, hence -lsocket.
$(TERM_CGI): $(PORT)/term.cgi.c $(BUILD_DIR)/lib/libewoksys.a $(BUILD_DIR)/lib/libsocket.a
	@mkdir -p $(dir $@) $(ARCH)
	$(CC) $(CFLAGS) -c -o $(ARCH)/term.cgi.o $(PORT)/term.cgi.c
	$(LD) -Ttext=100 $(ARCH)/term.cgi.o -o $@ $(LDFLAGS) -lsocket $(EWOK_LIBC)
	chmod 755 $@

# webttyd: sshd-style resident shell-session relay for interactive console
# apps (vim & friends) in the web terminal; loopback-only listener on 7681.
$(WEBTTYD): $(PORT)/webttyd.c $(BUILD_DIR)/lib/libewoksys.a $(BUILD_DIR)/lib/libsocket.a
	@mkdir -p $(dir $@) $(ARCH)
	$(CC) $(CFLAGS) -c -o $(ARCH)/webttyd.o $(PORT)/webttyd.c
	$(LD) -Ttext=100 $(ARCH)/webttyd.o -o $@ $(LDFLAGS) -lsocket $(EWOK_LIBC)
	chmod 755 $@

# Runtime data: config, docroot and a demo TLS certificate (wolfSSL test
# cert/key).  mod_wolfssl's key parser only accepts a key-only PEM, so the
# cert and key are installed as separate files (ssl.pemfile / ssl.privkey).
WOLFSSL_CERTS = $(SYS_DIR)/network/libs/wolfssl/certs

install-data:
	mkdir -p $(TARGET_DIR)/sbin $(TARGET_DIR)/etc/lighttpd $(TARGET_DIR)/www/cgi-bin
	cp etc/lighttpd.conf $(TARGET_DIR)/etc/lighttpd.conf
	cp www/index.html $(TARGET_DIR)/www/index.html
	cp www/style.css $(TARGET_DIR)/www/style.css
	cp www/term.html $(TARGET_DIR)/www/term.html
	cp www/sysinfo.html $(TARGET_DIR)/www/sysinfo.html
	cp www/svcinfo.html $(TARGET_DIR)/www/svcinfo.html
	cp www/top.html $(TARGET_DIR)/www/top.html
	cp $(WOLFSSL_CERTS)/server-cert.pem $(TARGET_DIR)/etc/lighttpd/server-cert.pem
	cp $(WOLFSSL_CERTS)/server-key.pem $(TARGET_DIR)/etc/lighttpd/server-key.pem

clean:
	rm -rf $(ARCH)
	rm -f $(TASK) $(SYSINFO_CGI) $(TOP_CGI) $(SVCINFO_CGI) $(TERM_CGI) $(WEBTTYD)
	rm -f $(TARGET_DIR)/etc/lighttpd.conf $(TARGET_DIR)/www/index.html \
		$(TARGET_DIR)/www/style.css $(TARGET_DIR)/www/term.html \
		$(TARGET_DIR)/www/sysinfo.html $(TARGET_DIR)/www/svcinfo.html \
		$(TARGET_DIR)/www/top.html
	rm -f $(TARGET_DIR)/www/cgi-bin/sysinfo.cgi $(TARGET_DIR)/www/cgi-bin/top.cgi \
		$(TARGET_DIR)/www/cgi-bin/svcinfo.cgi $(TARGET_DIR)/www/cgi-bin/term.cgi
	rm -rf $(TARGET_DIR)/etc/lighttpd

.PHONY: all clean install-data