/*
 * newlib-flavor shim for the shared C++ runtime.
 *
 * The toolchain's libsupc++.a/libstdc++.a are built against newlib and
 * reference a few reentrancy/stdio symbols EwokOS's libc does not carry.
 * This object supplies the minimum that makes the link close; it is linked
 * into the interpreter (TARGET_OBJS) and its symbols are published through
 * the pyexport table so a C++ .so's undefined references resolve too.
 *
 * Everything here is link-satisfying minimum, NOT full newlib semantics:
 * the only consumer of _impure_ptr inside libsupc++ is the verbose
 * terminate handler (vterminate.cc), which is reached only after
 * std::set_terminate installs it - nothing in this port does, and an
 * uncaught exception in a plugin is a bug the tests treat as fatal anyway.
 * The pointer therefore names a zeroed reent-shaped block: dereferencing
 * its stdio fields is not a supported path.
 *
 * Iterate this file against the ACTUAL undefined-symbol list of the probe
 * link and of _ewokcpp.so - do not pre-implement newlib surface nothing
 * references.
 */

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <errno.h>
#include <sys/random.h>

/* struct _reent is large and configuration-dependent; the shim only needs
 * its address to exist. 512 bytes covers the newlib-nano layout with room
 * to spare, zero-initialized like a fresh reent. */
static uint8_t shim_reent[512] __attribute__((aligned(8)));
void* _impure_ptr = (void*)shim_reent;

/* newlib's XPG strerror_r variant; EwokOS libc only has strerror(). Copy
 * into the caller's buffer, truncating like the XPG contract allows. */
int __xpg_strerror_r(int errnum, char* buf, size_t buflen) {
	const char* s;
	size_t i;
	if(buf == NULL || buflen == 0)
		return EINVAL;
	s = strerror(errnum);
	if(s == NULL)
		s = "unknown error";
	for(i = 0; i + 1 < buflen && s[i] != 0; i++)
		buf[i] = s[i];
	buf[i] = 0;
	return 0;
}

/* libstdc++'s random.o is pulled into any C++ .so that uses std::string: it
 * carries the weak char_traits<char>::length/compare definitions. Its
 * std::random_device backend references newlib's arc4random, which EwokOS
 * libc does not have. Back it with the port's entropy source (sys/random.h)
 * rather than a pseudo-random stub - same quality caveat as getentropy
 * itself: fine for seeds, not a cryptographic RNG. Nothing in the demo
 * extension constructs a random_device; this only has to resolve. */
uint32_t arc4random(void) {
	uint32_t v = 0;
	if(getentropy(&v, sizeof(v)) != 0)
		return 0;
	return v;
}