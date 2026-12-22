/*
 * sysinfo.cgi -- web twin of the curses sysinfo dashboard.
 *
 *   GET /cgi-bin/sysinfo.cgi        -> the dashboard page (/www/sysinfo.html)
 *   GET /cgi-bin/sysinfo.cgi?j=1    -> one JSON sample from `/bin/sysinfo -j`
 *
 * The page mirrors the console layout (MEMORY | CPU CORES panels,
 * PHYSICAL MAP, footer) and polls the JSON feed once per second,
 * redrawing in place exactly like the curses 1s refresh loop -- no
 * full-page reloads.  The JSON child inherits the CGI stdout pipe, so
 * no output buffering/capture is needed here.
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
        char* argv[] = { "sysinfo", "-j", NULL };
        execv("/bin/sysinfo", argv);
        printf("{\"error\":\"execv /bin/sysinfo failed\"}\n");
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
    int fd = open("/www/sysinfo.html", O_RDONLY);
    if(fd < 0) {
        printf("<!DOCTYPE html><title>sysinfo</title>"
               "<p>sysinfo page missing (/www/sysinfo.html)</p>");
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