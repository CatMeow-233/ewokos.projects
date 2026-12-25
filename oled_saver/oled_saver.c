/*
 * oled_saver — full-screen OLED screensaver for EwokOS
 *
 * Modeled on system/xwin/apps/xDemo/xDemo.c (plain C, xwin + graph + font,
 * x_run loop, ESC-to-quit), but designed from the ground up for OLED
 * panels, where power draw and panel aging are proportional to how many
 * pixels are lit and how bright they are.
 *
 * OLED power rules baked into the design:
 *   1. Pure black canvas (0xff000000): every OLED subpixel is electrically
 *      OFF, so an idle screen draws ~zero light power and the panel ages
 *      evenly (no ember / logo burn-in).
 *   2. Pixel economy: the only content is one dim clock block (a few
 *      percent of the panel); no backgrounds, no decoration.
 *   3. Dim colors only (~5-10% luminance; no white, no big bright fills,
 *      no full-screen gradients): OLED power tracks pixel brightness.
 *   4. No fixed content: the clock block does not sit still - every
 *      1.2-3.0 s it REAPPEARS at a brand new random position on the
 *      panel, and its seconds digits keep ticking.  No pixel stays lit
 *      for long -> no burn-in.
 *   5. Modest 10 fps animation and any-key / mouse-press exit, like a
 *      classic screensaver.
 */

#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <setjmp.h>
#include <time.h>
#include <math.h>

#include <ewoksys/proc.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/vdevice.h>
#include <graph/graph.h>
#include <font/font.h>
#include <x/x.h>
#include <x/xwin.h>
#include <png.h>

#define CLOCK_FRAC   10          /* clock font size = canvas_h / CLOCK_FRAC */
#define FRAME_US     100000      /* repaint every 100 ms -> 10 fps          */
#define DUMP_EVERY   50          /* --dump: PNG frame every N frames (~5 s) */
#define IP_EVERY     100         /* re-query /dev/net0 IP every N frames (10s) */
/* Anti-burn-in motion: the clock block does not move smoothly - every
   1.2-3.0 s it simply REAPPEARS at a brand new random position on the
   panel ("random teleport").  Nothing stays at the same spot, and no
   path ever repeats. */
#define JUMP_MIN_US    1200000ULL /* clock block re-roll: 1.2-3.0 s */
#define JUMP_RNG_US    1800000ULL

typedef struct {
    x_theme_t theme;
    font_t* font;

    /* wall clock (fall back to uptime when the RTC is unset) */
    int hour, min, sec;
    bool use_rtc;

    /* first interface IPv4 (via dev_cmd /dev/net0 "ip"); "--" when unset */
    char ip[32];
    uint32_t ipTick;

    /* clock block random-teleport position: re-rolled every JUMP_* usec */
    int blockX, blockY;
    uint64_t nextJump;

    /* optional debug self-check: --dump <path> writes a PNG of the
       rendered frame every DUMP_EVERY frames */
    char dumpPath[128];
    uint32_t dumpCount;

    bool closed;
} saver_t;

static saver_t _s;

static void saver_ip_update(void); /* forward: used by saver_init */

static void saver_init(void) {
    memset(&_s, 0, sizeof(_s));
    x_get_theme(&_s.theme);
    _s.font = font_new(_s.theme.fontName, true);

    time_t now = time(NULL);
    /* no RTC / not set (epoch ~1970): treat time() as unusable */
    _s.use_rtc = (now > 946684800LL); /* 2000-01-01 00:00:00 UTC */

    /* deterministic-ish seed from the kernel microsecond counter */
    uint64_t tic;
    kernel_tic(NULL, &tic);
    srand((unsigned)(tic & 0xffffffffu) ^ (unsigned)getpid());
    saver_ip_update();
    _s.ipTick = IP_EVERY;
}

/* Random-teleport position for the whole clock block: every 1.2-3.0 s
   re-roll a fresh random center inside the on-screen safe area, so the
   block simply reappears at a new spot instead of travelling there.
   (cx/cy ranges are clamped by on_repaint with the current text metrics.) */
static void block_jump_update(int cxMin, int cxMax, int cyMin, int cyMax, uint64_t now) {
    if(now >= _s.nextJump) {
        _s.nextJump = now + JUMP_MIN_US + (uint64_t)(rand() % JUMP_RNG_US);
        if(cxMax < cxMin) cxMax = cxMin;
        if(cyMax < cyMin) cyMax = cyMin;
        _s.blockX = cxMin + (int)(rand() % (uint32_t)(cxMax - cxMin + 1));
        _s.blockY = cyMin + (int)(rand() % (uint32_t)(cyMax - cyMin + 1));
    }
    /* stay on-screen if the window/metrics changed since the last roll */
    if(_s.blockX < cxMin) _s.blockX = cxMin;
    if(_s.blockX > cxMax) _s.blockX = cxMax;
    if(_s.blockY < cyMin) _s.blockY = cyMin;
    if(_s.blockY > cyMax) _s.blockY = cyMax;
}

/* wall clock when the RTC is set, otherwise uptime-derived HH:MM:SS */
static void time_update(void) {
    time_t now = time(NULL);
    if(_s.use_rtc) {
        struct tm ti;
        localtime_r(&now, &ti);
        _s.hour = ti.tm_hour;
        _s.min  = ti.tm_min;
        _s.sec  = ti.tm_sec;
    } else {
        uint64_t us;
        kernel_tic(NULL, &us);
        uint32_t s = (uint32_t)(us / 1000000ULL);
        _s.hour = (s / 3600) % 24;
        _s.min  = (s / 60) % 60;
        _s.sec  = s % 60;
    }
}

/* query the first non-loopback IPv4 from the network driver:
   dev_cmd(/dev/net0, "ip") returns a JSON array of interfaces, pretty
   printed (whitespace/newlines), e.g.
   [ { "ip": "192.168.5.27", "netmask": ..., }, { "ip": "127.0.0.1", ... } ]
   "--" when unavailable. */
static void saver_ip_update(void) {
    _s.ip[0] = 0;
    char* ret = dev_cmd("/dev/net0", "ip");
    if(ret != NULL) {
        const char* p = ret;
        while((p = strstr(p, "\"ip\"")) != NULL) {
            p += 4;
            while(*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
                p++;
            if(*p != ':')
                continue;
            p++;
            while(*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')
                p++;
            if(*p != '"')
                continue;
            p++;
            const char* q = strchr(p, '"');
            if(q == NULL)
                break;
            size_t n = (size_t)(q - p);
            if(n >= sizeof(_s.ip))
                n = sizeof(_s.ip) - 1;
            memcpy(_s.ip, p, n);
            _s.ip[n] = 0;
            /* skip the loopback address, prefer the real LAN IP */
            if(strcmp(_s.ip, "127.0.0.1") == 0) {
                _s.ip[0] = 0;
                p = q + 1;
                continue;
            }
            break;
        }
        free(ret);
    }
    if(_s.ip[0] == 0)
        snprintf(_s.ip, sizeof(_s.ip), "--");
}

/* draw str centered on (cx, cy) */
static void draw_text_c(graph_t* g, int cx, int cy, const char* str,
        font_t* font, uint32_t size, uint32_t color) {
    uint32_t tw, th;
    font_text_size(str, font, size, &tw, &th);
    graph_draw_text_font(g, cx - (int)(tw >> 1), cy - (int)(th >> 1),
            str, font, size, color);
}

/* write the just-rendered frame (ARGB, top-down) as a PNG. Debug helper
   for verifying the OLED picture on the device; not part of the normal run. */
static void dump_frame_png(graph_t* g, const char* path) {
    FILE* fp = fopen(path, "wb");
    if(fp == NULL)
        return;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, NULL, NULL, NULL);
    if(png == NULL) {
        fclose(fp);
        return;
    }
    png_infop info = png_create_info_struct(png);
    if(info == NULL) {
        png_destroy_write_struct(&png, NULL);
        fclose(fp);
        return;
    }
    if(setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        fclose(fp);
        return;
    }

    png_init_io(png, fp);
    png_set_IHDR(png, info, (png_uint_32)g->w, (png_uint_32)g->h, 8,
            PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
            PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    uint8_t* row = (uint8_t*)malloc((size_t)g->w * 4);
    if(row != NULL) {
        for(int y = 0; y < g->h; y++) {
            uint32_t* src = g->buffer + (size_t)y * (uint32_t)g->w;
            uint8_t* dst = row;
            for(int x = 0; x < g->w; x++) {
                uint32_t c = src[x];
                dst[0] = (uint8_t)(c >> 16); /* r */
                dst[1] = (uint8_t)(c >> 8);  /* g */
                dst[2] = (uint8_t)(c);       /* b */
                dst[3] = (uint8_t)(c >> 24); /* a */
                dst += 4;
            }
            png_write_row(png, row);
        }
        free(row);
    }
    png_write_end(png, info);
    png_destroy_write_struct(&png, &info);
    fclose(fp);
}

static void on_resize(xwin_t* xwin) {
    (void)xwin;
    /* canvas changed: force a fresh random position on the next frame */
    _s.nextJump = 0;
}

static void on_event(xwin_t* xwin, xevent_t* ev) {
    if(_s.closed)
        return;

    bool quit = false;
    if(ev->type == XEVT_IM) {
        quit = true; /* any key exits, classic screensaver behavior */
    }
    else if(ev->type == XEVT_MOUSE) {
        if(ev->state == MOUSE_STATE_DOWN || ev->state == MOUSE_STATE_CLICK)
            quit = true;
    }
    else if(ev->type == XEVT_WIN &&
            ev->value.window.event == XEVT_WIN_CLOSE) {
        quit = true;
    }

    if(quit) {
        _s.closed = true;
        xwin_close(xwin);
    }
}

static void on_repaint(xwin_t* xwin, graph_t* g) {
    (void)xwin;
    int w = g->w;
    int h = g->h;
    uint64_t now;
    kernel_tic(NULL, &now);

    time_update();

    /* re-query the IP every IP_EVERY frames (cheap, infrequent) */
    if(--_s.ipTick == 0) {
        _s.ipTick = IP_EVERY;
        saver_ip_update();
    }

    /* 1. the whole canvas is pure black: OLED pixels OFF */
    graph_clear(g, 0xff000000);

    /* 2. the dim clock block: re-appears at a fresh random position every
       1.2-3.0 s (anti burn-in; nothing stays in one spot) */
    uint32_t fs = (uint32_t)(h / CLOCK_FRAC);
    if(fs < 24)
        fs = 24;
    uint32_t fss = (fs * 2) / 5; /* seconds glyph size */

    char clockStr[16];
    snprintf(clockStr, sizeof(clockStr), "%02d:%02d", _s.hour, _s.min);

    uint32_t tw, th, tw2, th2;
    font_text_size(clockStr, _s.font, fs, &tw, &th);
    int twi = (int)tw, thi = (int)th;

    char secStr[8];
    snprintf(secStr, sizeof(secStr), "%02d", _s.sec);
    font_text_size(secStr, _s.font, fss, &tw2, &th2);
    int tw2i = (int)tw2;

    /* safe area: clock (and the seconds badge at its right) on the top
       side, date + IP lines below it at the bottom side */
    int rightExt = twi / 2 + (int)(fss / 2) + 6 + tw2i;
    int botExt   = thi / 2 + 2 * (int)fss + 10;
    int cxMin = twi / 2 + 8;
    int cxMax = w - rightExt - 8;
    int cyMin = thi / 2 + 8;
    int cyMax = h - botExt - 8;
    block_jump_update(cxMin, cxMax, cyMin, cyMax, now);

    int cx = _s.blockX;
    int cy = _s.blockY;

    draw_text_c(g, cx, cy, clockStr, _s.font, fs, 0xff131313);

    /* seconds as a small glyph right of the clock */
    draw_text_c(g, cx + twi / 2 + (int)(fss / 2) + 6,
            cy + thi / 2 - (int)(th2 >> 1) - (int)(th2 / 8),
            secStr, _s.font, fss, 0xff0f0f0f);

    /* 4. date / RTC hint under the clock, then the IP line below it */
    char dateStr[48];
    if(_s.use_rtc) {
        time_t nowt = time(NULL);
        struct tm ti;
        localtime_r(&nowt, &ti);
        snprintf(dateStr, sizeof(dateStr), "%04d-%02d-%02d",
                ti.tm_year + 1900, ti.tm_mon + 1, ti.tm_mday);
    } else {
        snprintf(dateStr, sizeof(dateStr), "RTC unset - showing uptime");
    }
    int lineY = cy + thi / 2 + (int)(fss / 2) + 4;
    draw_text_c(g, cx, lineY, dateStr, _s.font, fss, 0xff0d0d0d);

    char ipStr[48];
    snprintf(ipStr, sizeof(ipStr), "IP %s", _s.ip);
    draw_text_c(g, cx, lineY + (int)fss + 6, ipStr, _s.font, fss, 0xff0e0e0e);

    /* optional debug: snapshot this rendered frame as PNG every DUMP_EVERY
       frames (normal runs never take this path) */
    if(_s.dumpPath[0] != '\0' && --_s.dumpCount == 0) {
        _s.dumpCount = DUMP_EVERY;
        dump_frame_png(g, _s.dumpPath);
    }
}

static void loop(void* p) {
    xwin_t* xwin = (xwin_t*)p;
    xwin_repaint(xwin);
    usleep(FRAME_US);
}

int main(int argc, char* argv[]) {
    x_t x;
    x_init(&x, NULL);
    saver_init();

    /* optional debug self-check: --dump <path> PNGs the rendered frame */
    if(argc >= 3 && strcmp(argv[1], "--dump") == 0) {
        strncpy(_s.dumpPath, argv[2], sizeof(_s.dumpPath) - 1);
        _s.dumpCount = 2; /* first snapshot right away */
    }

    /* natural screen size, if the server reports it */
    int w = 720, h = 480;
    xscreen_info_t scr;
    if(x_screen_info(&scr, 0) == 0 && scr.size.w > 0 && scr.size.h > 0) {
        w = scr.size.w;
        h = scr.size.h;
    }

    x.on_loop = loop;
    xwin_t* xwin = xwin_open(&x, -1, 0, 0, w, h, "oledSaver",
            XWIN_STYLE_NO_FRAME | XWIN_STYLE_NO_TITLE | XWIN_STYLE_NO_RESIZE);
    if(xwin == NULL)
        return -1;

    xwin->on_resize = on_resize;
    xwin->on_event  = on_event;
    xwin->on_repaint= on_repaint;
    xwin_fullscreen(xwin);
    xwin_top(xwin);
    xwin_hide_cursor(xwin, true);
    xwin_set_visible(xwin, true);

    x_run(&x, xwin);
    xwin_destroy(xwin);

    if(_s.font != NULL)
        font_free(_s.font);
    return 0;
}