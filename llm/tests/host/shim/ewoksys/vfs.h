#ifndef VFS_SHIM_H
#define VFS_SHIM_H
#include <stdint.h>
uint8_t *vfs_readfile(const char *fname, int *sz);
#endif