/* buildconf.h -- configuration for the tools that run on the build host
   (mkbuiltins, mksyntax).  Hand-written counterpart of buildconf.h.in; the
   feature switches at the bottom must agree with config.h. */

#if !defined (BUILDCONF_H_)
#define BUILDCONF_H_

/* pacify glibc */
#ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 2
#  define _XOPEN_SOURCE 500
#endif

#define HAVE_LOCALE_H 1

#define HAVE_UNISTD_H 1
#define HAVE_STRING_H 1
#define HAVE_STDLIB_H 1

#define HAVE_RENAME 1

/* #undef PROCESS_SUBSTITUTION */

#define EXTENDED_GLOB 1

#endif /* BUILDCONF_H */
