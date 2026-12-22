/*
 * wolfssl/options.h stub for the EwokOS SDK wolfSSL build.
 *
 * The EwokOS wolfSSL (system/network/libs/wolfssl) is built with
 * WOLFSSL_USER_SETTINGS instead of a configure-generated options.h, so the
 * real feature matrix lives in <user_settings.h> staged at the SDK include
 * root.  Upstream lighttpd (mod_wolfssl.c, sys-crypto-md.h, algo_*.c)
 * includes <wolfssl/options.h> unconditionally; this shim redirects it.
 */

#ifndef WOLFSSL_OPTIONS_H
#define WOLFSSL_OPTIONS_H

#include <user_settings.h>

#endif /* WOLFSSL_OPTIONS_H */