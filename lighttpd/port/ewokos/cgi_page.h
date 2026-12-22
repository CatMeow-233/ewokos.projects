/*
 * cgi_page.h -- shared GUI chrome for the listing CGI pages
 * (sysinfo/top/svcinfo), matching www/index.html's desktop look.
 * Both pull the same stylesheet (/style.css, installed by install-data);
 * this header only emits the markup skeleton around the tool listing:
 * menu bar, a top taskbar with the way back to the desktop, and a
 * terminal-style window (title bar + dark pre body).
 *
 * Usage: cgi_head(...) -> fflush(stdout) -> fork/exec the tool with
 * stdout inherited -> waitpid -> cgi_tail(...).  The fflush between
 * head and fork stays in the caller so the child never re-emits the
 * buffered header.
 */
#ifndef CGI_PAGE_H
#define CGI_PAGE_H

#include <stdio.h>

/* title: window/page title ("Processes — top"); app: menu-bar label;
 * cmd: the tool invocation shown in the title bar and taskbar. */
static void cgi_head(const char* title, const char* app, const char* cmd) {
    printf("Content-Type: text/html\r\n\r\n");
    printf("<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
           "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
           "<title>%s on EwokOS</title>"
           "<meta http-equiv=\"refresh\" content=\"3\">"
           "<link rel=\"stylesheet\" href=\"/style.css\">"
           "</head><body>\n", title);
    printf("<div class=\"menubar\">"
           "<span class=\"brand\"><span class=\"mark\"></span>EwokOS</span>"
           "<span class=\"menu\">%s</span>"
           "<span class=\"spacer\"></span>"
           "<span class=\"badge live\">LIVE · 3s</span>"
           "<a class=\"backlink\" href=\"/\">Desktop</a>"
           "</div>\n", app);
    printf("<div class=\"desktop wide\">"
           "<div class=\"taskbar\">"
           "<a class=\"startbtn\" href=\"/\">EwokOS</a>"
           "<span class=\"task\">%s · auto-refresh 3s</span>"
           "<span class=\"spacer\"></span>"
           "<span class=\"hint\">served by lighttpd · TLS by wolfSSL</span>"
           "</div>\n", cmd);
    printf("<div class=\"window\">"
           "<div class=\"titlebar\">"
           "<span class=\"dots\"><span class=\"dot r\"></span><span class=\"dot y\"></span>"
           "<span class=\"dot g\"></span></span>"
           "<span class=\"title\">%s</span>"
           "<span class=\"spacer\"></span>"
           "<span class=\"meta\">%s</span>"
           "</div>"
           "<div class=\"winbody term\"><pre class=\"listing\">\n", title, cmd);
}

static void cgi_tail(void) {
    printf("</pre></div></div></div></body></html>\n");
}

#endif /* CGI_PAGE_H */