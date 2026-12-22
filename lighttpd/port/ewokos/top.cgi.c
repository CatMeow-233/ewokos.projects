/*
 * top.cgi -- web twin of the full-screen top process view.
 *
 *   GET /cgi-bin/top.cgi          -> the dashboard page (/www/top.html)
 *   GET /cgi-bin/top.cgi?j=1      -> one JSON sample from `/bin/top -j`
 *   GET /cgi-bin/top.cgi?j=1&t=1  -> same, thread view (`top -j -t`)
 *
 * The page mirrors the console layout (bold tasks/memory summary, cpu
 * idle line, reverse-video column header, load-sorted rows capped to
 * the window height, PROC truncated to the window width) and polls the
 * JSON feed at the console's 2s cadence, redrawing in place -- no
 * full-page reloads.  The JSON child inherits the CGI stdout pipe, so
 * no output buffering/capture is needed here.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/wait.h>

static void serve_json(int threads) {
    printf("Content-Type: application/json\r\n"
           "Cache-Control: no-store\r\n\r\n");
    fflush(stdout); /* drain before fork so the child never re-emits it */

    int pid = fork();
    if(pid == 0) {
        char* argv[4];
        int n = 0;
        argv[n++] = "top";
        argv[n++] = "-j";
        if(threads)
            argv[n++] = "-t";
        argv[n] = NULL;
        execv("/bin/top", argv);
        printf("{\"error\":\"execv /bin/top failed\"}\n");
        _exit(1);
    }
    if(pid > 0) {
        int status;
        waitpid(pid, &status, 0);
    }
    else {
        printf("{\"error\":\"fork failed\"}\n");
    }
    fflush(stdout);
}

static void serve_page(void) {
    printf("Content-Type: text/html; charset=utf-8\r\n\r\n");
    int fd = open("/www/top.html", O_RDONLY);
    if(fd < 0) {
        printf("<!DOCTYPE html><title>top</title>"
               "<p>top page missing (/www/top.html)</p>");
        fflush(stdout);
        return;
    }
    char buf[4096];
    ssize_t n;
    while((n = read(fd, buf, sizeof(buf))) > 0)
        fwrite(buf, 1, (size_t)n, stdout);
    close(fd);
    fflush(stdout);
}

int main(void) {
    const char* qs = getenv("QUERY_STRING");
    if(qs != NULL && strstr(qs, "j=1") != NULL)
        serve_json(strstr(qs, "t=1") != NULL);
    else
        serve_page();
    return 0;
}