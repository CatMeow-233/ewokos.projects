/*
 * wifispectrum — WiFi channel-spectrum analyzer for EwokOS
 *
 * Drives the WCN6855 wlan driver's proven scan path (devcmd "scan" /
 * "scan-results" on /dev/wl0) and renders per-channel BSS signal strength:
 * a live bar spectrum (strongest RSSI per channel) over a scrolling
 * waterfall history. This is a channel-occupancy view, not a raw RF FFT:
 * the WCN6855 firmware's hardware spectral scan was measured unusable
 * (scan enable kills the link), so the analyzer builds its picture from
 * scan results instead.
 *
 * Keys: ESC quit, 2/5 select band, SPACE pause. Click the band buttons.
 */
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include <ewoksys/kernel_tic.h>
#include <ewoksys/vdevice.h>
#include <graph/graph.h>
#include <font/font.h>
#include <x/x.h>
#include <x/xwin.h>

#define WL_DEV        "/dev/wl0"
#define FRAME_US      33000
#define HEADER_H      36
#define STATUS_H      24
#define AXIS_W        46
#define CELL_H        3
#define HIST_ROWS     128
#define SLOTS_2G      14
#define SLOTS_5G      33
#define SLOTS_MAX     33
#define SCAN_GAP_MS   2500
#define SCAN_POLL_MS  250
#define SCAN_TIMEOUT_MS 12000
#define RSSI_MIN      (-100)
#define RSSI_MAX      (-30)

typedef struct {
	int rssi;
	uint8_t cnt;
} slot_t;

typedef struct {
	slot_t s[2][SLOTS_MAX];
	int aps[2];
} sweep_t;

enum { ST_IDLE, ST_WAIT };

typedef struct {
	x_theme_t theme;
	font_t* font;

	int band;
	bool paused;
	bool closed;

	int state;
	uint64_t next_ms, wait_t0, last_poll;
	int sweeps;
	char status[64];

	sweep_t hist[HIST_ROWS];
	uint64_t hist_ms[HIST_ROWS];
	int hist_head, hist_count;

	/* band button hit rects, filled during repaint */
	int btn_x[2], btn_y[2], btn_w[2], btn_h[2];
} spec_t;

static spec_t _s;

static uint32_t rssi_color(int rssi) {
	int t = rssi - RSSI_MIN;
	if(t < 0) t = 0;
	if(t > 100) t = 100;
	int r, g, b;
	if(t < 25) {
		r = 31 + (0 - 31) * t / 25;
		g = 111 + (188 - 111) * t / 25;
		b = 235 + (212 - 235) * t / 25;
	}
	else if(t < 50) {
		int u = t - 25;
		r = 0 + (63 - 0) * u / 25;
		g = 188 + (185 - 188) * u / 25;
		b = 212 + (80 - 212) * u / 25;
	}
	else if(t < 75) {
		int u = t - 50;
		r = 63 + (210 - 63) * u / 25;
		g = 185 + (153 - 185) * u / 25;
		b = 80 + (34 - 80) * u / 25;
	}
	else {
		int u = t - 75;
		r = 210 + (248 - 210) * u / 25;
		g = 153 + (81 - 153) * u / 25;
		b = 34 + (73 - 34) * u / 25;
	}
	return 0xff000000u | ((uint32_t)r << 16) | ((uint32_t)g << 8) | (uint32_t)b;
}

static int slots_of(int band) {
	return band == 0 ? SLOTS_2G : SLOTS_5G;
}

static int slot_mhz(int band, int slot) {
	return band == 0 ? 2412 + slot * 5 : 5180 + slot * 20;
}

static int slot_channel(int band, int slot) {
	if(band == 0)
		return slot == 13 ? 14 : slot + 1;
	return (slot_mhz(1, slot) - 5000) / 5;
}

/* map a scanned frequency to (band, slot); -1 when out of range */
static int mhz_slot(unsigned mhz, int* band) {
	if(mhz >= 2412 && mhz <= 2484) {
		*band = 0;
		return mhz == 2484 ? 13 : (int)((mhz - 2412) / 5);
	}
	if(mhz >= 5180 && mhz <= 5825) {
		*band = 1;
		return (int)((mhz - 5180) / 20);
	}
	return -1;
}

static void push_sweep(const sweep_t* sw, uint64_t now) {
	_s.hist_head = (_s.hist_head + 1) % HIST_ROWS;
	_s.hist[_s.hist_head] = *sw;
	_s.hist_ms[_s.hist_head] = now;
	if(_s.hist_count < HIST_ROWS)
		_s.hist_count++;
	_s.sweeps++;
}

/* parse one "scan-results" reply; when the scan is finished aggregate the
 * AP lines into a fresh sweep and push it onto the history ring */
static void poll_results(uint64_t now) {
	char* r = dev_cmd(WL_DEV, "scan-results");
	unsigned pending = 1, active = 1, aps = 0;
	if(r == NULL) {
		snprintf(_s.status, sizeof(_s.status), "scan-results: no reply");
		return;
	}
	sscanf(r, "scan pending=%u active=%u cancelling=%*u done=%*u reason=%*u events=%*u management_rx=%*u aps=%u",
			&pending, &active, &aps);

	bool done = (pending == 0 && active == 0) ||
			(now - _s.wait_t0 >= SCAN_TIMEOUT_MS);
	if(!done) {
		snprintf(_s.status, sizeof(_s.status), "scanning... aps=%u", aps);
		free(r);
		return;
	}

	sweep_t sw;
	memset(&sw, 0, sizeof(sw));
	char* line = strchr(r, '\n');
	while(line != NULL) {
		line++;
		unsigned mhz = 0;
		int rssi = 0;
		if(sscanf(line, "%*s %u MHz %d dBm", &mhz, &rssi) == 2) {
			int band = 0;
			int slot = mhz_slot(mhz, &band);
			if(slot >= 0 && slot < slots_of(band)) {
				slot_t* sl = &sw.s[band][slot];
				if(sl->cnt == 0 || rssi > sl->rssi)
					sl->rssi = rssi;
				if(sl->cnt < 255)
					sl->cnt++;
				sw.aps[band]++;
			}
		}
		line = strchr(line, '\n');
	}
	free(r);

	push_sweep(&sw, now);
	snprintf(_s.status, sizeof(_s.status), "sweep %d: %u APs", _s.sweeps, aps);
	_s.state = ST_IDLE;
	_s.next_ms = now + SCAN_GAP_MS;
}

static void loop(void* p) {
	xwin_t* xwin = (xwin_t*)p;
	uint64_t now = kernel_tic_ms(0);

	if(!_s.paused) {
		if(_s.state == ST_IDLE && now >= _s.next_ms) {
			char* r = dev_cmd(WL_DEV, "scan");
			if(r != NULL && strstr(r, "started") != NULL) {
				_s.state = ST_WAIT;
				_s.wait_t0 = now;
				_s.last_poll = 0;
				snprintf(_s.status, sizeof(_s.status), "scanning...");
			}
			else {
				_s.next_ms = now + 1500;
				snprintf(_s.status, sizeof(_s.status), "scan busy, retry");
			}
			free(r);
		}
		else if(_s.state == ST_WAIT && now - _s.last_poll >= SCAN_POLL_MS) {
			_s.last_poll = now;
			poll_results(now);
		}
	}

	xwin_repaint(xwin);
	usleep(FRAME_US);
}

static void draw_header(graph_t* g, int vw) {
	graph_fill_rect(g, 0, 0, vw, HEADER_H, 0xff161b22);
	graph_draw_text_font(g, 10, 9, "WiFi Spectrum", _s.font,
			_s.theme.fontSize, 0xff58a6ff);

	const char* labels[2] = { "2.4G", "5G" };
	for(int i = 0; i < 2; i++) {
		int x = 150 + i * 70;
		_s.btn_x[i] = x;
		_s.btn_y[i] = 6;
		_s.btn_w[i] = 62;
		_s.btn_h[i] = 24;
		uint32_t bg = _s.band == i ? 0xff1f6feb : 0xff21262d;
		graph_fill_rect(g, x, 6, 62, 24, bg);
		uint32_t tw, th;
		font_text_size(labels[i], _s.font, _s.theme.fontSize, &tw, &th);
		graph_draw_text_font(g, x + (62 - (int)tw) / 2, 6 + (24 - (int)th) / 2,
				labels[i], _s.font, _s.theme.fontSize, 0xffc9d1d9);
	}

	const sweep_t* cur = _s.hist_count > 0 ? &_s.hist[_s.hist_head] : NULL;
	int aps = cur != NULL ? cur->aps[_s.band] : 0;
	char line[96];
	snprintf(line, sizeof(line), "APs:%d  sweeps:%d  %s", aps, _s.sweeps,
			_s.paused ? "PAUSED" : (_s.state == ST_WAIT ? "scan" : "idle"));
	uint32_t tw, th;
	font_text_size(line, _s.font, _s.theme.fontSize, &tw, &th);
	graph_draw_text_font(g, vw - (int)tw - 10, 9, line, _s.font,
			_s.theme.fontSize, 0xff8b949e);
}

static void draw_spectrum(graph_t* g, int vw, int y0, int h) {
	int px = AXIS_W;
	int py = y0 + 6;
	int pw = vw - AXIS_W - 10;
	int ph = h - 28;
	if(pw < 32 || ph < 32)
		return;

	uint32_t fs = _s.theme.fontSize;
	uint32_t small = fs > 12 ? fs - 2 : fs;
	char lab[16];

	for(int dbm = RSSI_MIN; dbm <= RSSI_MAX; dbm += 10) {
		int y = py + ph * (RSSI_MAX - dbm) / (RSSI_MAX - RSSI_MIN);
		graph_line(g, px, y, px + pw, y, 0xff21262d);
		snprintf(lab, sizeof(lab), "%d", dbm);
		uint32_t tw, th;
		font_text_size(lab, _s.font, small, &tw, &th);
		graph_draw_text_font(g, px - (int)tw - 6, y - (int)th / 2, lab,
				_s.font, small, 0xff8b949e);
	}

	const sweep_t* cur = _s.hist_count > 0 ? &_s.hist[_s.hist_head] : NULL;
	int n = slots_of(_s.band);
	int slot_w = pw / n;
	int bar_w = slot_w * 6 / 10;
	if(bar_w < 2)
		bar_w = 2;

	for(int i = 0; i < n; i++) {
		int cx = px + i * slot_w + slot_w / 2;
		if(cur != NULL && cur->s[_s.band][i].cnt > 0) {
			int rssi = cur->s[_s.band][i].rssi;
			int t = rssi - RSSI_MIN;
			if(t < 0) t = 0;
			if(t > 100) t = 100;
			int bh = ph * t / 100;
			if(bh < 2)
				bh = 2;
			graph_fill_rect(g, cx - bar_w / 2, py + ph - bh, bar_w, bh,
					rssi_color(rssi));
			snprintf(lab, sizeof(lab), "%u", cur->s[_s.band][i].cnt);
			uint32_t tw, th;
			font_text_size(lab, _s.font, small, &tw, &th);
			graph_draw_text_font(g, cx - (int)tw / 2, py + ph - bh - (int)th - 1,
					lab, _s.font, small, 0xff8b949e);
		}
		snprintf(lab, sizeof(lab), "%d", slot_channel(_s.band, i));
		uint32_t tw, th;
		font_text_size(lab, _s.font, small, &tw, &th);
		graph_draw_text_font(g, cx - (int)tw / 2, py + ph + 4, lab,
				_s.font, small, 0xff8b949e);
	}
}

static void draw_waterfall(graph_t* g, int vw, int y0, int h) {
	int px = AXIS_W;
	int pw = vw - AXIS_W - 10;
	if(pw < 32 || h < CELL_H)
		return;

	int n = slots_of(_s.band);
	int slot_w = pw / n;
	int rows = h / CELL_H;
	if(rows > _s.hist_count)
		rows = _s.hist_count;
	uint64_t now = kernel_tic_ms(0);
	uint32_t small = _s.theme.fontSize > 12 ? _s.theme.fontSize - 2 : _s.theme.fontSize;

	for(int row = 0; row < rows; row++) {
		int idx = (_s.hist_head - row + HIST_ROWS) % HIST_ROWS;
		const sweep_t* sw = &_s.hist[idx];
		int y = y0 + row * CELL_H;
		for(int i = 0; i < n; i++) {
			uint32_t color = sw->s[_s.band][i].cnt > 0 ?
					rssi_color(sw->s[_s.band][i].rssi) : 0xff0d1117;
			int x = px + i * slot_w;
			int w = slot_w;
			if(i == n - 1)
				w = px + pw - x;
			for(int dy = 0; dy < CELL_H; dy++) {
				uint32_t* dst = g->buffer + (uint32_t)(y + dy) * (uint32_t)g->w + (uint32_t)x;
				for(int k = 0; k < w; k++)
					dst[k] = color;
			}
		}
		if(row % 16 == 0 && row > 0) {
			char lab[16];
			snprintf(lab, sizeof(lab), "%us",
					(unsigned)((now - _s.hist_ms[idx]) / 1000));
			uint32_t tw, th;
			font_text_size(lab, _s.font, small, &tw, &th);
			graph_draw_text_font(g, px - (int)tw - 6, y - (int)th / 2, lab,
					_s.font, small, 0xff8b949e);
		}
	}
}

static void on_repaint(xwin_t* xwin, graph_t* g) {
	(void)xwin;
	int vw = g->w;
	int vh = g->h;
	graph_clear(g, 0xff0d1117);

	draw_header(g, vw);

	int body = vh - HEADER_H - STATUS_H;
	int spec_h = body * 45 / 100;
	draw_spectrum(g, vw, HEADER_H, spec_h);
	graph_line(g, AXIS_W, HEADER_H + spec_h, vw - 10, HEADER_H + spec_h, 0xff30363d);
	draw_waterfall(g, vw, HEADER_H + spec_h + 1, body - spec_h - 1);

	int sy = vh - STATUS_H;
	graph_fill_rect(g, 0, sy, vw, STATUS_H, 0xff161b22);
	char line[128];
	snprintf(line, sizeof(line), "%s   |   ESC quit  2/5 band  SPACE pause", _s.status);
	graph_draw_text_font(g, 8, sy + 4, line, _s.font,
			_s.theme.fontSize, 0xff8b949e);
}

static void shutdown(xwin_t* xwin) {
	if(_s.closed)
		return;
	_s.closed = true;
	xwin_close(xwin);
}

static void on_event(xwin_t* xwin, xevent_t* ev) {
	if(ev->type == XEVT_IM) {
		int v = ev->value.im.value;
		if(v == 27)
			shutdown(xwin);
		else if(v == '2')
			_s.band = 0;
		else if(v == '5')
			_s.band = 1;
		else if(v == ' ')
			_s.paused = !_s.paused;
	}
	else if(ev->type == XEVT_MOUSE && ev->state == MOUSE_STATE_CLICK) {
		gpos_t pos = xwin_get_inside_pos(xwin, ev->value.mouse.x, ev->value.mouse.y);
		for(int i = 0; i < 2; i++) {
			if(pos.x >= _s.btn_x[i] && pos.x < _s.btn_x[i] + _s.btn_w[i] &&
					pos.y >= _s.btn_y[i] && pos.y < _s.btn_y[i] + _s.btn_h[i])
				_s.band = i;
		}
	}
	else if(ev->type == XEVT_WIN && ev->value.window.event == XEVT_WIN_CLOSE) {
		shutdown(xwin);
	}
}

int main(int argc, char** argv) {
	(void)argc;
	(void)argv;
	memset(&_s, 0, sizeof(_s));
	_s.next_ms = kernel_tic_ms(0) + 500;
	snprintf(_s.status, sizeof(_s.status), "idle");

	x_t x;
	x_init(&x, NULL);
	x_get_theme(&_s.theme);
	_s.font = font_new(_s.theme.fontName, true);

	x.on_loop = loop;
	xwin_t* xwin = xwin_open(&x, -1, 40, 40, 960, 640,
			"WiFi Spectrum", XWIN_STYLE_NORMAL);
	if(xwin == NULL)
		return -1;
	xwin->on_event = on_event;
	xwin->on_repaint = on_repaint;
	xwin_set_visible(xwin, true);

	x_run(&x, xwin);
	xwin_destroy(xwin);
	if(_s.font != NULL)
		font_free(_s.font);
	return 0;
}