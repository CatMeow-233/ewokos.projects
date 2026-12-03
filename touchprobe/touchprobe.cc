/*
 * touchprobe: on-device latency measurement for the robokala touch chain.
 *
 * Injects controlled XEVT_TOUCH_MT frames straight into xserverd via
 * X_DCNTL_INPUT (the exact channel xtouch uses), bypassing goodixd/SPI,
 * while a probe window logs every synthetic mouse event it receives with
 * kernel_tic_ms timestamps and measures how long each update() blocks in
 * the compositor present handshake.
 *
 * Separates the two suspected lag sources:
 *   - input gating: PRESS->DOWN delivery delay, PRESS->first DRAG delay
 *     (MT_DRAG_HOLD_MS), and MOVE edges lost inside the hold window
 *   - render/present: per-update() blocking time on the real display path
 *
 * All output goes to slog (/dev/log). Diagnostic only, no policy changes.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <ewoksys/klog.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/vdevice.h>
#include <ewoksys/proto.h>
#include <x/xcntl.h>
#include <x/xevent.h>
#include <x/xwin.h>
#include <x++/X.h>
#include <x++/XWin.h>
#include <Widget/Widget.h>
#include <Widget/WidgetWin.h>
#include <Widget/WidgetX.h>
#include <Widget/RootWidget.h>
#include <graph/graph.h>

using namespace Ewok;

#define PX0 300
#define PY0 250
#define STEPS 30
#define STEP_DX 8
#define STEP_MS 10
#define ROUNDS 3

static int _x_pid = -1;
static volatile int _ready = 0;
static volatile int _focused = 0;

/* -inject X Y [steps]: windowless mode, swipes whatever window is at (X,Y)
   (e.g. a maximized game) so its own client path is the one under test. */
static int _inject_mode = 0;
static int _inj_x = PX0, _inj_y = PY0, _inj_steps = 200;

static uint64_t now_ms(void) {
    return kernel_tic_ms(0);
}

static void mt_frame(int n, uint32_t id, int32_t state, int32_t x, int32_t y) {
    xevent_t ev;
    proto_t in;
    memset(&ev, 0, sizeof(xevent_t));
    ev.type = XEVT_TOUCH_MT;
    ev.state = n;
    ev.value.touch.touchs[0].id = id;
    ev.value.touch.touchs[0].state = state;
    ev.value.touch.touchs[0].x = x;
    ev.value.touch.touchs[0].y = y;
    PF->init(&in)->add(&in, &ev, sizeof(xevent_t));
    dev_cntl_by_pid(_x_pid, X_DCNTL_INPUT, &in, NULL);
    PF->clear(&in);
}

static void* injector(void* arg) {
    (void)arg;
    /* wait for the window to be up and focused */
    for(int i = 0; i < 200 && !_ready; i++)
        usleep(50000);
    for(int i = 0; i < 100 && !_focused; i++)
        usleep(50000);
    slog("touchprobe: inject start focused=%d x_pid=%d t=%llu",
            _focused, _x_pid, (unsigned long long)now_ms());
    if(_x_pid <= 0) {
        slog("touchprobe: no xserver pid, abort");
        return NULL;
    }

    for(int round = 0; round < (_inject_mode ? 1 : ROUNDS); round++) {
        usleep(800000);
        uint64_t t0 = now_ms();
        int steps = _inject_mode ? _inj_steps : STEPS;
        int dx = _inject_mode ? 4 : STEP_DX;
        mt_frame(1, 0, TOUCH_STATE_PRESS, _inj_x, _inj_y);
        slog("touchprobe: INJ press r=%d t=%llu", round, (unsigned long long)t0);
        for(int i = 1; i <= steps; i++) {
            usleep(STEP_MS * 1000);
            uint64_t t = now_ms();
            mt_frame(1, 0, TOUCH_STATE_MOVE, _inj_x + i * dx, _inj_y);
            if(!_inject_mode || (i % 20) == 0) {
                slog("touchprobe: INJ move r=%d i=%d dt=%llu t=%llu",
                        round, i, (unsigned long long)(t - t0), (unsigned long long)t);
            }
        }
        usleep(STEP_MS * 1000);
        uint64_t t = now_ms();
        mt_frame(1, 0, TOUCH_STATE_RELEASE, _inj_x + steps * dx, _inj_y);
        slog("touchprobe: INJ release r=%d dt=%llu t=%llu",
                round, (unsigned long long)(t - t0), (unsigned long long)t);
    }
    usleep(500000);
    slog("touchprobe: inject done t=%llu", (unsigned long long)now_ms());
    _exit(0);
    return NULL;
}

class ProbeWidget : public Widget {
    uint32_t frames;
public:
    ProbeWidget() : frames(0) { }

    bool onMouse(xevent_t* ev) override {
        if(ev->type != XEVT_MOUSE && ev->type != XEVT_TOUCH)
            return false;
        uint64_t t = now_ms();
        const char* s = "other";
        switch(ev->state) {
            case MOUSE_STATE_DOWN: s = "DOWN"; break;
            case MOUSE_STATE_DRAG: s = "DRAG"; break;
            case MOUSE_STATE_UP: s = "UP"; break;
            case MOUSE_STATE_MOVE: s = "MOVE"; break;
            case MOUSE_STATE_CLICK: s = "CLICK"; break;
        }
        slog("touchprobe: RCV %s x=%d y=%d t=%llu",
                s, ev->value.mouse.x, ev->value.mouse.y, (unsigned long long)t);
        if(ev->state == MOUSE_STATE_DOWN || ev->state == MOUSE_STATE_DRAG) {
            uint64_t u0 = now_ms();
            update();
            uint64_t u1 = now_ms();
            slog("touchprobe: UPDATE block=%llu t=%llu",
                    (unsigned long long)(u1 - u0), (unsigned long long)u1);
        }
        return true;
    }

    void onRepaint(graph_t* g, XTheme* theme, const grect_t& r) override {
        (void)theme;
        frames++;
        uint32_t c = (frames & 1) ? 0xff204080 : 0xff804020;
        graph_fill_rect(g, r.x, r.y, r.w, r.h, c);
    }
};

class ProbeWin : public WidgetWin {
public:
    ProbeWin() : WidgetWin() {
        RootWidget* root = new RootWidget();
        setRoot(root);
        root->add(new ProbeWidget());
    }
    void onFocus(void) override {
        _focused = 1;
        slog("touchprobe: focused t=%llu", (unsigned long long)now_ms());
    }
    void onUnfocus(void) override {
        _focused = 0;
        slog("touchprobe: unfocused t=%llu", (unsigned long long)now_ms());
    }
    void onShow(void) override {
        _ready = 1;
        slog("touchprobe: shown t=%llu", (unsigned long long)now_ms());
    }
};

int main(int argc, char** argv) {
    if(argc >= 4 && strcmp(argv[1], "-inject") == 0) {
        _inject_mode = 1;
        _inj_x = atoi(argv[2]);
        _inj_y = atoi(argv[3]);
        if(argc >= 5)
            _inj_steps = atoi(argv[4]);
        _x_pid = dev_get_pid("/dev/x");
        _ready = 1;
        _focused = 1;
        slog("touchprobe: inject-only at %d,%d steps=%d x_pid=%d",
                _inj_x, _inj_y, _inj_steps, _x_pid);
        injector(NULL);
        return 0;
    }
    X x;
    ProbeWin win;
    grect_t wr;
    wr.x = 100; wr.y = 100; wr.w = 600; wr.h = 400;
    win.open(&x, -1, wr, "touchprobe", XWIN_STYLE_NORMAL, true);

    _x_pid = dev_get_pid("/dev/x");
    slog("touchprobe: start x_pid=%d t=%llu", _x_pid, (unsigned long long)now_ms());

    pthread_t th;
    pthread_create(&th, NULL, injector, NULL);
    widgetXRun(&x, &win);
    return 0;
}