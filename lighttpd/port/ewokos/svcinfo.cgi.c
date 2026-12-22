/*
 * svcinfo.cgi -- web twin of the curses svcinfo view.
 *
 *   GET /cgi-bin/svcinfo.cgi        -> the dashboard page (/www/svcinfo.html)
 *   GET /cgi-bin/svcinfo.cgi?j=1    -> one JSON sample from `/bin/svcinfo -j`
 *
 * The page mirrors the console layout (two column-major columns sorted
 * by calls, '*' activity marks, rate column, pagination) and polls the
 * JSON feed once per second like the curses 1s refresh loop; rates and
 * '*' are derived in the browser between successive samples.  The JSON
 * child inherits the CGI stdout pipe to lighttpd.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/wait.h>

static void serve_json(void) {
    printf("Content-Type: application/json\r\n"
           "Cache-Control: no-store\r\n\r\n");
    fflush(stdout); /* drain before fork so the child never re-emits it */

    int pid = fork();
    if(pid == 0) {
        char* argv[] = { "svcinfo", "-j", NULL };
        execv("/bin/svcinfo", argv);
        printf("{\"error\":\"execv /bin/svcinfo failed\"}\n");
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
    int fd = open("/www/svcinfo.html", O_RDONLY);
    if(fd < 0) {
        printf("<!DOCTYPE html><title>svcinfo</title>"
               "<p>svcinfo page missing (/www/svcinfo.html)</p>");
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
        serve_json();
    else
        serve_page();
    return 0;
}