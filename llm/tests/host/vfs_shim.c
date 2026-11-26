/* host stand-in for ewoksys vfs_readfile (tinyjson's json_parse_file only) */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

uint8_t *vfs_readfile(const char *fname, int *sz)
{
    FILE *f = fopen(fname, "rb");
    if (!f)
        return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)n + 1);
    if (fread(buf, 1, (size_t)n, f) != (size_t)n) {
        free(buf);
        fclose(f);
        return NULL;
    }
    buf[n] = 0;
    fclose(f);
    if (sz)
        *sz = (int)n;
    return buf;
}