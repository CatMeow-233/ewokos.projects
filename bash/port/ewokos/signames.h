/* signames.h -- what support/mksignames emits when cross-compiling: the table
   is filled in at startup by initialize_signames () in support/signames.c,
   compiled for the target, instead of being generated on the build host. */

/* A translation list so we can be polite to our users. */
extern char *signal_names[];

extern void initialize_signames (void);
