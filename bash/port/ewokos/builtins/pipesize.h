/*
 * pipesize.h
 *
 * Upstream generates this by measuring a pipe on the build host, which says
 * nothing about the target.  An EwokOS pipe is a shared-memory ring of
 * SHM_PIPE_DATA_SIZE (4096*32 - 64) bytes; here-documents up to PIPESIZE are
 * written to a pipe without a reader, so stay well inside it.
 */

#define PIPESIZE 65536
