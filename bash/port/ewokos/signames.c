/* signames.c -- builds upstream support/signames.c for EwokOS.
 *
 * <signal.h> numbers SIGSTOP as 0 (SYS_SIG_STOP), which is the slot bash
 * reserves for the EXIT pseudo-signal: left alone, initialize_signames ()
 * would rename slot 0 and `trap ... EXIT' would stop resolving.  Hide the
 * macro from the table instead; SIGSTOP is not a job-control stop here
 * anyway.
 */

#include <config.h>

#include <signal.h>
#undef SIGSTOP

#include <support/signames.c>
