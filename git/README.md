# git — Git port with http(s) remote support

Cross-compiled port of upstream Git, producing `git` and the http(s)
remote helpers:

| Directory | Content |
|---|---|
| `upstream` | Upstream Git source tree — submodule of `https://github.com/git/git.git` pinned at `v2.47.1`, kept pristine |
| `port/ewokos` | EwokOS compatibility layer (curl / netinet / sys / syslog / utime gap-filling headers and compat implementations), plus `config.mak` (cross-build configuration) and `upstream.patch` (source deltas against `v2.47.1`) |

## Build

```bash
git submodule update --init git/upstream   # once, from projects/
make ARCH=aarch64 HW=virt   # defaults to aarch64/virt
make clean
```

`make` copies `port/ewokos/config.mak` into `upstream/` and applies
`port/ewokos/upstream.patch`; `make clean` reverts both, returning the
submodule to zero diff.

Products:

- `rootfs/bin/git`
- `rootfs/usr/libexec/git-core/{git,git-remote-http,git-remote-https}`

## Porting notes

- EwokOS libc's `<regex.h>` only provides POSIX regexec without
  `REG_STARTEND`, so git builds its own `compat/regex` via
  `NO_REGEX=NeedsStartEnd`;
- http(s) remotes depend on **libtinyhttpsc** (from
  `../browser/libs/ewebview/libtinyhttpsc`; this Makefile builds it first
  automatically);
- this Makefile includes `system/platform/$(ARCH)/make.rule` directly
  (not `projects/make.inc`) and defaults ARCH/HW itself, so a bare
  `make clean` works too.