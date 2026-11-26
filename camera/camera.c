/*
 * camera — UVC webcam preview for EwokOS (projects/camera)
 *
 * Windowed xwin app (plain C, x_run loop like oled_saver/xDemo). Talks to
 * usbhostd's UVC claim on /dev/usb0 (ewoksys/usb_uvc.h): starts the stream
 * with USB_UVC_CMD_START, attaches the shm double buffer the driver
 * publishes whole frames into, converts YUY2 -> ARGB (or decodes MJPEG
 * with libjpeg) and blits aspect-fit into the window with an fps status
 * bar. ESC or the close button stops the stream and exits.
 */
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#include <ewoksys/kernel_tic.h>
#include <ewoksys/vdevice.h>
#include <ewoksys/proto.h>
#include <ewoksys/usb_uvc.h>
#include <sys/shm.h>
#include <graph/graph.h>
#include <graph/graph_jpeg.h>
#include <font/font.h>
#include <x/x.h>
#include <x/xwin.h>

#define USB_DEV      "/dev/usb0"
#define FRAME_US     33000      /* ~30 fps render loop */
#define RETRY_MS     2000
#define STATUS_H     24

typedef struct {
	x_theme_t theme;
	font_t* font;

	/* driver stream */
	bool streaming;
	int shm_id;
	usb_uvc_shm_header_t* hdr;
	uint8_t* shm_buf[2];
	uint32_t cap;
	int w, h, format;

	/* frame staging */
	uint8_t* copy;
	graph_t* yuy2_g;
	graph_t* jpeg_g;
	graph_t* render_g;
	uint32_t last_seq;
	bool have_frame;

	/* fps */
	uint32_t fps_count;
	uint64_t fps_t0;
	int fps;

	uint64_t next_retry_ms;
	bool closed;
} cam_t;

static cam_t _c;

static uint8_t clamp8(int v) {
	if(v < 0) return 0;
	if(v > 255) return 255;
	return (uint8_t)v;
}

static void yuy2_to_argb(const uint8_t* src, uint32_t size, graph_t* g) {
	uint32_t px = (uint32_t)g->w * (uint32_t)g->h;
	for(uint32_t i = 0; i < px; i += 2) {
		/* one macropixel (Y0 U Y1 V) -> 2 pixels */
		uint32_t off = i * 2u;
		if(off + 3 >= size) {
			break;
		}
		int y0 = src[off];
		int u  = (int)src[off + 1] - 128;
		int y1 = src[off + 2];
		int v  = (int)src[off + 3] - 128;
		int r = (298 * v + 409) >> 8;
		int gu = (-100 * u - 208 * v + 347) >> 8;
		int b = (516 * u + 274) >> 8;
		g->buffer[i] = 0xff000000u |
				((uint32_t)clamp8(y0 + r) << 16) |
				((uint32_t)clamp8(y0 + gu) << 8) |
				(uint32_t)clamp8(y0 + b);
		if(i + 1 < px) {
			g->buffer[i + 1] = 0xff000000u |
					((uint32_t)clamp8(y1 + r) << 16) |
					((uint32_t)clamp8(y1 + gu) << 8) |
					(uint32_t)clamp8(y1 + b);
		}
	}
}

static void cam_detach(void) {
	if(_c.hdr != NULL) {
		shmdt(_c.hdr);
	}
	_c.hdr = NULL;
	_c.shm_buf[0] = NULL;
	_c.shm_buf[1] = NULL;
	_c.shm_id = -1;
	_c.streaming = false;
	_c.have_frame = false;
	_c.render_g = NULL;
	_c.last_seq = 0;
	if(_c.copy != NULL) {
		free(_c.copy);
		_c.copy = NULL;
	}
	if(_c.yuy2_g != NULL) {
		graph_free(_c.yuy2_g);
		_c.yuy2_g = NULL;
	}
	if(_c.jpeg_g != NULL) {
		graph_free(_c.jpeg_g);
		_c.jpeg_g = NULL;
	}
}

/* query the driver; attach the shm segment when a stream is live */
static bool cam_query(void) {
	proto_t out;
	PF->init(&out);
	int claimed = 0, ready = 0, streaming = 0, format = 0, w = 0, h = 0, shm_id = -1;
	if(dev_cntl(USB_DEV, USB_UVC_CMD_INFO, NULL, &out) == 0) {
		claimed = proto_read_int(&out);
		ready = proto_read_int(&out);
		streaming = proto_read_int(&out);
		format = proto_read_int(&out);
		w = proto_read_int(&out);
		h = proto_read_int(&out);
		shm_id = proto_read_int(&out);
	}
	PF->clear(&out);
	(void)ready;
	(void)format; /* authoritative format comes from the shm header */

	if(!claimed || !streaming || shm_id <= 0 || w <= 0 || h <= 0) {
		if(_c.streaming) {
			cam_detach(); /* stream died (unplug / driver error) */
		}
		return false;
	}
	if(_c.streaming && _c.shm_id == shm_id) {
		return true;
	}

	cam_detach();
	uint8_t* base = (uint8_t*)shmat(shm_id, 0, 0);
	if(base == (void*)-1) {
		return false;
	}
	usb_uvc_shm_header_t* hdr = (usb_uvc_shm_header_t*)base;
	if(hdr->magic != USB_UVC_SHM_MAGIC || hdr->cap == 0) {
		shmdt(base);
		return false;
	}
	_c.hdr = hdr;
	_c.shm_id = shm_id;
	_c.cap = hdr->cap;
	_c.shm_buf[0] = base + sizeof(usb_uvc_shm_header_t);
	_c.shm_buf[1] = _c.shm_buf[0] + hdr->cap;
	_c.w = (int)hdr->w;
	_c.h = (int)hdr->h;
	_c.format = (int)hdr->format;
	_c.copy = (uint8_t*)malloc(hdr->cap);
	if(_c.format == UVC_FRAME_FMT_YUY2) {
		_c.yuy2_g = graph_new(NULL, _c.w, _c.h);
	}
	if(_c.copy == NULL ||
			(_c.format == UVC_FRAME_FMT_YUY2 && _c.yuy2_g == NULL)) {
		cam_detach();
		return false;
	}
	_c.streaming = true;
	_c.last_seq = hdr->seq; /* start from the next fresh frame */
	return true;
}

static void cam_try_start(void) {
	proto_t out;
	PF->init(&out);
	int claimed = 0;
	if(dev_cntl(USB_DEV, USB_UVC_CMD_INFO, NULL, &out) == 0) {
		claimed = proto_read_int(&out);
	}
	PF->clear(&out);
	if(claimed) {
		dev_cntl(USB_DEV, USB_UVC_CMD_START, NULL, NULL);
	}
}

/* pull the newest complete frame out of the shm double buffer */
static void cam_fetch_frame(void) {
	usb_uvc_shm_header_t* h = _c.hdr;
	if(h == NULL || h->seq == _c.last_seq) {
		return;
	}
	uint32_t idx = h->index;
	uint32_t size = h->size;
	if(idx > 1 || size == 0 || size > _c.cap) {
		return;
	}
	memcpy(_c.copy, _c.shm_buf[idx], size);
	if(h->index != idx) {
		return; /* flipped mid-copy: retry next loop pass */
	}
	_c.last_seq = h->seq;

	if(_c.format == UVC_FRAME_FMT_YUY2) {
		yuy2_to_argb(_c.copy, size, _c.yuy2_g);
		_c.render_g = _c.yuy2_g;
	}
	else {
		graph_t* g = jpeg_image_new_from_data(_c.copy, size);
		if(g != NULL) {
			if(_c.jpeg_g != NULL) {
				graph_free(_c.jpeg_g);
			}
			_c.jpeg_g = g;
			_c.render_g = g;
		}
	}
	if(_c.render_g != NULL) {
		_c.have_frame = true;
		_c.fps_count++;
	}
}

static grect_t fit_rect(int dw, int dh, int sw, int sh) {
	grect_t out = {0, 0, dw, dh};
	if(sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) {
		return out;
	}
	int w = dw;
	int h = (sh * dw) / sw;
	if(h > dh) {
		h = dh;
		w = (sw * dh) / sh;
	}
	out.x = (dw - w) / 2;
	out.y = (dh - h) / 2;
	out.w = w;
	out.h = h;
	return out;
}

static void on_repaint(xwin_t* xwin, graph_t* g) {
	(void)xwin;
	int vw = g->w;
	int vh = g->h - STATUS_H;
	if(vh < 16) {
		vh = g->h;
	}
	graph_clear(g, 0xff101418);

	if(_c.have_frame && _c.render_g != NULL) {
		grect_t r = fit_rect(vw, vh, _c.render_g->w, _c.render_g->h);
		graph_blt_fit(_c.render_g, 0, 0, _c.render_g->w, _c.render_g->h,
				g, r.x, r.y, r.w, r.h);
	}
	else {
		const char* msg = _c.streaming ? "waiting for frames..." :
				"no camera - plug a UVC webcam";
		uint32_t fs = _c.theme.fontSize;
		uint32_t tw, th;
		font_text_size(msg, _c.font, fs, &tw, &th);
		graph_draw_text_font(g, (vw - (int)tw) / 2, (vh - (int)th) / 2,
				msg, _c.font, fs, 0xff8a93a0);
	}

	/* status bar */
	int sy = g->h - STATUS_H;
	graph_fill_rect(g, 0, sy, g->w, STATUS_H, 0xff1c222b);
	char line[96];
	if(_c.streaming) {
		snprintf(line, sizeof(line), "%dx%d %s  %d fps",
				_c.w, _c.h,
				_c.format == UVC_FRAME_FMT_MJPEG ? "MJPEG" : "YUY2",
				_c.fps);
	}
	else {
		snprintf(line, sizeof(line), "camera: not streaming");
	}
	graph_draw_text_font(g, 6, sy + 4, line, _c.font,
			_c.theme.fontSize, 0xffc8d0da);
}

static void cam_shutdown(xwin_t* xwin) {
	if(_c.closed) {
		return;
	}
	_c.closed = true;
	dev_cntl(USB_DEV, USB_UVC_CMD_STOP, NULL, NULL);
	cam_detach();
	xwin_close(xwin);
}

static void on_event(xwin_t* xwin, xevent_t* ev) {
	if(ev->type == XEVT_IM && ev->value.im.value == 27) {
		cam_shutdown(xwin);
	}
	else if(ev->type == XEVT_WIN &&
			ev->value.window.event == XEVT_WIN_CLOSE) {
		cam_shutdown(xwin);
	}
}

static void loop(void* p) {
	xwin_t* xwin = (xwin_t*)p;
	uint64_t now = kernel_tic_ms(0);

	if(_c.streaming) {
		cam_fetch_frame();
		if(now - _c.fps_t0 >= 1000) {
			_c.fps = (int)_c.fps_count;
			_c.fps_count = 0;
			_c.fps_t0 = now;
		}
	}
	/* periodic driver check: (re)connect when idle, and detect a stream
	   that died (unplug / driver error) so we detach and retry */
	if(now >= _c.next_retry_ms) {
		_c.next_retry_ms = now + RETRY_MS;
		if(!cam_query()) {
			cam_try_start();
			cam_query();
		}
	}

	xwin_repaint(xwin);
	usleep(FRAME_US);
}

int main(int argc, char** argv) {
	(void)argc;
	(void)argv;
	memset(&_c, 0, sizeof(_c));
	_c.shm_id = -1;

	x_t x;
	x_init(&x, NULL);
	x_get_theme(&_c.theme);
	_c.font = font_new(_c.theme.fontName, true);
	_c.fps_t0 = kernel_tic_ms(0);

	/* first connect attempt before the window opens so the window can be
	   sized to the camera frame */
	cam_try_start();
	cam_query();
	int w = _c.streaming ? _c.w : 640;
	int h = _c.streaming ? _c.h : 480;
	if(w > 1280) w = 1280;
	if(h > 720) h = 720;

	x.on_loop = loop;
	xwin_t* xwin = xwin_open(&x, -1, 64, 48, w, h + STATUS_H,
			"Camera", XWIN_STYLE_NORMAL);
	if(xwin == NULL) {
		return -1;
	}
	xwin->on_event = on_event;
	xwin->on_repaint = on_repaint;
	xwin_set_visible(xwin, true);

	x_run(&x, xwin);
	xwin_destroy(xwin);
	cam_detach();
	if(_c.font != NULL) {
		font_free(_c.font);
	}
	return 0;
}