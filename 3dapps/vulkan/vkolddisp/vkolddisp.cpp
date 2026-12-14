/*
 * vkolddisp.cpp - retro CRT console: the "Improved 96-bit 8x12 Font" look
 * (Shadertoy lc3BRn, JoostAB, fork of Flyguy's Mt2GWD) wrapping a real
 * terminal, wired to /bin/shell exactly like system/xwin/apps/xterm.
 *
 * Shell plumbing (xterm precedent): main() forks; the child publishes
 * /dev/vkconsole<pid> as a char device (tty line discipline from libewoksys)
 * and runs the GUI in a pthread; the parent sets that device as stdio and
 * proc_exec()s /bin/shell.  Shell output lands in an output queue, keyboard
 * events go through tty_input() (echo back through the same queue), and
 * gterminal parses the byte stream into a scrollback textgrid - the same
 * engine xterm uses, so ANSI colours/attributes, cursor addressing, CPR
 * replies (vi geometry probe) and selection all behave identically.
 *
 * Display: the textgrid is re-stamped through the lc3BRn font engine
 * (olddisp.c) into a coverage grid whenever the content, cursor-blink phase
 * or window size changes - bold/bright maps to GLOW, reverse
 * video and selection to INVERT, SGR flash to BLINK, underline to UNDERLINE,
 * all on the reference's green phosphor.  The grid is expanded into a
 * window-sized RGBA8 texture, losslessly encoded
 * (R = cov>=1, G = cov>=2) and uploaded bottom-up into a host-visible linear
 * image.  The VERBATIM Buffer B (scanlines) + Image tabs run as the fragment
 * shader (shaders/vkolddisp.frag, embedded SPIR-V in vkolddisp_spirv.h), so
 * the retro scanline background is preserved pixel-exactly.
 *
 * Presentation rides the EwokOS WSI path as in vkfonts/vkmatrix:
 * vkCreateEwokOSSurfaceVK + a present callback blitting into the window graph.
 * The mouse serves the terminal: drag-select, wheel scrollback, right-click
 * paste; a plain tap toggles the soft keyboard (xim_vkey) as in xterm.
 */
#include <vulkan/vulkan.h>
#include <x/x.h>
#include <x/xwin.h>
#include <x/xcntl.h>
#include <graph/graph.h>
#include <gterminal/gterminal.h>
#include <clipboard/clipboard.h>
#include <ewoksys/kernel_tic.h>
#include <ewoksys/vfs.h>
#include <ewoksys/vdevice.h>
#include <ewoksys/charbuf.h>
#include <ewoksys/proc.h>
#include <ewoksys/syscall.h>
extern "C" {
#include <ewoksys/signal.h>   /* no __cplusplus guard of its own */
}
#include <ewoksys/keydef.h>
#include <ewoksys/tty.h>
#include <ewoksys/wait.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <setenv.h>
#include <pthread.h>
#include <string>

#include "olddisp.h"
#include "vkolddisp_spirv.h"

/* Fullscreen coverage mesh.  The GPU geom rasterizer runs a TEXTURED fragment
 * shader in its cooperative shape: ONE 8x8 workgroup per triangle, the 64 lanes
 * striding that triangle's screen bbox.  A single fullscreen triangle therefore
 * serialises the whole panel onto 64 lanes (~64000 px/lane at 2560x1600), which
 * overruns the Adreno dispatch watchdog and wedges the board.  Partitioning the
 * screen into a grid of small triangles spreads the raster across many
 * workgroups (the same regime imgui's font atlas uses), each with a tiny bbox.
 * The fragment shader depends only on gl_FragCoord, so the subdivision leaves
 * every pixel's colour unchanged.  40x25 cells = 6000 vertices (<= the 20480
 * vertex staging cap); at 2560x1600 each cell is 64x64 px. */
#define OD_GRID_X 40
#define OD_GRID_Y 25
#define OD_VERTS  (OD_GRID_X * OD_GRID_Y * 6)

/* the EwokOS surface entry (a WSI extension: resolve via proc addr) */
typedef VkResult (VKAPI_PTR *PFN_vkCreateEwokOSSurfaceVK_t)(
    VkInstance instance, uint32_t width, uint32_t height, VkFormat format,
    void *present_fn, void *user, VkSurfaceKHR *pSurface);

#define OLDDISP_W 800
#define OLDDISP_H 480

/* one 8x12 font cell at the reference's DOWN_SCALE=2 */
#define CELL_W 16
#define CELL_H 24

/* ---- app state ----------------------------------------------------------- */
#define MAX_SC_IMAGES 4

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void          *map;
    VkDeviceSize   size;
} hbuf_t;

/* std140 Params UBO (binding 0): vec2@0, float@8, int@12, float@16, vec4@32 */
typedef struct {
    float    resolution[2];
    float    time;
    int32_t  frame;
    float    time_delta;
    float    pad[3];
    float    date[4];
} olddisp_ubo_t;

typedef struct {
    VkInstance       instance;
    VkSurfaceKHR     surface;
    VkPhysicalDevice phys;
    VkDevice         device;
    VkQueue          queue;
    uint32_t         qfi;
    VkSwapchainKHR   swapchain;
    VkFormat         format;
    uint32_t         width, height;      /* window / swapchain extent */
    VkImage          sc_images[MAX_SC_IMAGES];
    VkImageView      sc_views[MAX_SC_IMAGES];
    VkFramebuffer    sc_fbs[MAX_SC_IMAGES];
    uint32_t         sc_count;
    VkRenderPass     rp;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout pl;
    VkPipeline       pipeline;
    VkDescriptorPool dpool;
    VkDescriptorSet  dset;
    /* resources */
    hbuf_t           pos;      /* vec2 fullscreen-triangle corners */
    hbuf_t           ubo;      /* olddisp_ubo_t, rewritten each frame */
    VkImage          cov;      /* window-sized RGBA8 coverage (dynamic) */
    VkDeviceMemory   cov_mem;
    VkImageView      cov_view;
    void            *cov_map;  /* stays mapped; olddisp_encode() writes it */
    uint8_t         *cov_grid; /* font-space coverage, malloc'd per size */
    VkSampler        sampler;
    VkCommandPool    cpool;
    VkCommandBuffer  cmd;
    VkFence          fence;
    VkSemaphore      acquired;
    int              ready;
} vk_olddisp;

static vk_olddisp T;
static graph_t *g_cur;

/* effect state */
static float effect_time = 0.0f;   /* accumulated iTime */
static int   effect_frame = 0;     /* iFrame */

/* coverage cache key: re-stamp only when one of these changes */
static int cov_phase = -1, cov_w = 0, cov_h = 0;
static uint32_t cov_rev = 0;

/* ---- terminal state (xterm precedent) ------------------------------------ */
static gterminal_t term;
static pthread_mutex_t term_lock;       /* guards term + _tty against dcntl */
static uint32_t term_rev = 0;           /* bumped on any content/view change */
static olddisp_cell *t_cells = NULL;    /* stamp staging, UI thread only */
static int t_cells_cap = 0;

static charbuf_t *_buffer;              /* terminal -> shell read buffer */
static vdevice_t *_dev = NULL;
static pthread_mutex_t _buffer_lock;
static pthread_mutex_t _output_lock;
static std::string *_output_pending = NULL;   /* shell -> terminal queue */
static int _shell_pid = -1;
static tty_state_t _tty;                /* shared terminal line discipline */
static volatile bool _win_opened = false;
static volatile bool _win_failed = false;

/* left-drag selection tracking */
static bool sel_pressed = false, sel_active = false;
static bool sel_click_eaten = false;    /* this press selected: swallow its CLICK */
static gpos_t sel_anchor = { 0, 0 };

static bool xim_shown = false;          /* soft keyboard toggle (xterm precedent) */

static inline void buffer_push_char(char c)
{
    pthread_mutex_lock(&_buffer_lock);
    charbuf_push(_buffer, c, false);
    pthread_mutex_unlock(&_buffer_lock);
}

static inline int buffer_pop_char(char *c)
{
    int ret;
    pthread_mutex_lock(&_buffer_lock);
    ret = charbuf_pop(_buffer, c);
    pthread_mutex_unlock(&_buffer_lock);
    return ret;
}

static inline bool buffer_is_empty(void)
{
    bool empty;
    pthread_mutex_lock(&_buffer_lock);
    empty = charbuf_is_empty(_buffer);
    pthread_mutex_unlock(&_buffer_lock);
    return empty;
}

static inline void output_queue_push(const char *buf, int size)
{
    if (buf == NULL || size <= 0) return;
    pthread_mutex_lock(&_output_lock);
    if (_output_pending != NULL)
        _output_pending->append(buf, size);
    pthread_mutex_unlock(&_output_lock);
}

static inline std::string output_queue_take(void)
{
    std::string out;
    pthread_mutex_lock(&_output_lock);
    if (_output_pending != NULL)
        out.swap(*_output_pending);
    pthread_mutex_unlock(&_output_lock);
    return out;
}

/* Line-discipline emit callbacks: queue bytes for read(), and echo typed
 * bytes back through the normal output path (a separate lock, so no
 * deadlock with the term_lock held by the input path). */
static void emit_read(void *arg, const char *buf, int size)
{
    (void)arg;
    for (int i = 0; i < size; i++)
        buffer_push_char(buf[i]);
}

static void emit_echo(void *arg, const char *buf, int size)
{
    (void)arg;
    output_queue_push(buf, size);
}

/* gterminal output_callback: CPR / DSR replies go to the shell's stdin. */
static void term_reply(void *arg, const char *buf, int size)
{
    (void)arg;
    for (int i = 0; i < size; i++)
        buffer_push_char(buf[i]);
    if (_dev != NULL)
        vfs_wakeup(_dev->mnt_info.node, VFS_EVT_RD);
}

/* Drain the shell output queue into the terminal engine (UI thread). */
static bool flush_output(void)
{
    std::string out = output_queue_take();
    if (out.empty()) return false;
    pthread_mutex_lock(&term_lock);
    gterminal_put(&term, out.c_str(), (int)out.size());
    term_rev++;
    pthread_mutex_unlock(&term_lock);
    return true;
}

/* Feed one byte through the line discipline (caller holds term_lock). */
static void term_input_char(char ch)
{
    tty_input(&_tty, &ch, 1, emit_read, NULL, emit_echo, NULL);
}

/* Derive the textgrid geometry from the window size.  Mirrors
 * gterminal_resize() without the font dependency (the cell size is fixed
 * by the bitmap font). */
static void resize_terminal(uint32_t w, uint32_t h)
{
    uint32_t cols = w / CELL_W;
    uint32_t rows = h / CELL_H;
    if (cols < 1) cols = 1;
    if (rows < 1) rows = 1;

    pthread_mutex_lock(&term_lock);
    term.char_w = CELL_W;
    term.char_h = CELL_H;
    if (cols != term.cols || rows != term.rows) {
        term.cols = cols;
        term.rows = rows;
        textgrid_reset(term.textgrid, cols);
        term.scroll_top = 0;
        term.scroll_bottom = UINT32_MAX;
        int32_t start = (int32_t)term.textgrid->rows - (int32_t)rows;
        term.textgrid_start_row = start < 0 ? 0 : start;
        if (term.scroll_offset > 0)
            term.scroll_offset = 0;
        else if (-term.scroll_offset > term.textgrid_start_row)
            term.scroll_offset = -term.textgrid_start_row;
        term.selection.visible = false;
        tty_set_winsize(&_tty, (unsigned short)rows, (unsigned short)cols);
        term_rev++;
    }
    pthread_mutex_unlock(&term_lock);
}

/* Feed the clipboard to the shell through the line discipline. */
static void paste_clipboard(void)
{
    char *text = clipboard_get_text();
    if (text == NULL) return;
    if (text[0] != 0) {
        pthread_mutex_lock(&term_lock);
        for (uint32_t i = 0; text[i] != 0; i++)
            term_input_char(text[i]);
        gterminal_scroll(&term, 0);
        term_rev++;
        pthread_mutex_unlock(&term_lock);
        if (_dev != NULL)
            vfs_wakeup(_dev->mnt_info.node, VFS_EVT_RD);
        flush_output();
    }
    free(text);
}

/* present callback: blit the rendered swapchain image into the window graph. */
static void VKAPI_CALL olddisp_present(void *user, const void *pixels,
                                       uint32_t width, uint32_t height,
                                       uint32_t stride_bytes, VkFormat format,
                                       int shm_id)
{
    graph_t *g = g_cur;
    const uint8_t *src = (const uint8_t *)pixels;
    uint32_t cw, ch, y;
    (void)user;
    if (!src) return;
    if (format != VK_FORMAT_B8G8R8A8_UNORM) return;
    if (!g || !g->buffer) return;
    if (shm_id > 0 && (stride_bytes & 3u) == 0) {
        graph_t sg;
        graph_init(&sg, (const uint32_t *)src, stride_bytes / 4u, height);
        sg.shm_id = shm_id;
        graph_blt(&sg, 0, 0, width, height, g, 0, 0, g->w, g->h);
        return;
    }
    cw = width  < (uint32_t)g->w ? width  : (uint32_t)g->w;
    ch = height < (uint32_t)g->h ? height : (uint32_t)g->h;
    for (y = 0; y < ch; y++) {
        uint32_t *dst = g->buffer + (size_t)y * g->w;
        memcpy(dst, src + (size_t)y * stride_bytes, (size_t)cw * 4);
    }
}

/* ---- host-visible buffer helper ------------------------------------------ */
static uint32_t find_memory_type(const VkPhysicalDeviceMemoryProperties *mem,
                                 uint32_t typeFilter, VkMemoryPropertyFlags want)
{
    uint32_t i;
    for (i = 0; i < mem->memoryTypeCount; i++) {
        if ((typeFilter & (1u << i)) &&
            (mem->memoryTypes[i].propertyFlags & want) == want)
            return i;
    }
    for (i = 0; i < mem->memoryTypeCount; i++) {
        if ((typeFilter & (1u << i)) &&
            (mem->memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT))
            return i;
    }
    return 0xffffffffu;
}

static int hbuf_create(VkDevice dev, VkPhysicalDevice pd, hbuf_t *hb,
                       VkDeviceSize size, VkBufferUsageFlags usage)
{
    VkBufferCreateInfo bci;
    VkMemoryRequirements req;
    VkMemoryAllocateInfo mai;
    VkPhysicalDeviceMemoryProperties mem;
    uint32_t mt;

    memset(hb, 0, sizeof(*hb));
    hb->size = size;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(dev, &bci, NULL, &hb->buf) != VK_SUCCESS) return -1;
    vkGetBufferMemoryRequirements(dev, hb->buf, &req);
    vkGetPhysicalDeviceMemoryProperties(pd, &mem);
    mt = find_memory_type(&mem, req.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == 0xffffffffu) return -1;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(dev, &mai, NULL, &hb->mem) != VK_SUCCESS) return -1;
    if (vkBindBufferMemory(dev, hb->buf, hb->mem, 0) != VK_SUCCESS) return -1;
    if (vkMapMemory(dev, hb->mem, 0, size, 0, &hb->map) != VK_SUCCESS) return -1;
    return 0;
}

static void hbuf_destroy(VkDevice dev, hbuf_t *hb)
{
    if (!hb) return;
    if (hb->map) vkUnmapMemory(dev, hb->mem);
    if (hb->buf) vkDestroyBuffer(dev, hb->buf, NULL);
    if (hb->mem) vkFreeMemory(dev, hb->mem, NULL);
    memset(hb, 0, sizeof(*hb));
}

/* ---- coverage texture (window-sized RGBA8, host-written on change) ------- */
static void destroy_coverage(void)
{
    if (T.cov_map)  { vkUnmapMemory(T.device, T.cov_mem); T.cov_map = NULL; }
    if (T.cov_view) { vkDestroyImageView(T.device, T.cov_view, NULL); T.cov_view = VK_NULL_HANDLE; }
    if (T.cov)      { vkDestroyImage(T.device, T.cov, NULL); T.cov = VK_NULL_HANDLE; }
    if (T.cov_mem)  { vkFreeMemory(T.device, T.cov_mem, NULL); T.cov_mem = VK_NULL_HANDLE; }
    free(T.cov_grid);
    T.cov_grid = NULL;
    cov_phase = -1;
    cov_w = cov_h = 0;
}

static int create_coverage(uint32_t width, uint32_t height)
{
    VkImageCreateInfo ici;
    VkMemoryRequirements req;
    VkMemoryAllocateInfo mai;
    VkPhysicalDeviceMemoryProperties mem;
    VkImageViewCreateInfo ivci;
    uint32_t mt;

    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent.width = width;
    ici.extent.height = height;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_LINEAR;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    if (vkCreateImage(T.device, &ici, NULL, &T.cov) != VK_SUCCESS) return -1;
    vkGetImageMemoryRequirements(T.device, T.cov, &req);
    vkGetPhysicalDeviceMemoryProperties(T.phys, &mem);
    mt = find_memory_type(&mem, req.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == 0xffffffffu) return -1;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(T.device, &mai, NULL, &T.cov_mem) != VK_SUCCESS) return -1;
    if (vkBindImageMemory(T.device, T.cov, T.cov_mem, 0) != VK_SUCCESS) return -1;
    if (vkMapMemory(T.device, T.cov_mem, 0, req.size, 0, &T.cov_map) != VK_SUCCESS) return -1;

    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = T.cov;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
    ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    ivci.subresourceRange.baseMipLevel = 0;
    ivci.subresourceRange.levelCount = 1;
    ivci.subresourceRange.baseArrayLayer = 0;
    ivci.subresourceRange.layerCount = 1;
    if (vkCreateImageView(T.device, &ivci, NULL, &T.cov_view) != VK_SUCCESS)
        return -1;

    T.cov_grid = (uint8_t *)malloc((size_t)olddisp_font_w((int)width) *
                                   olddisp_font_h((int)height));
    if (!T.cov_grid) return -1;
    return 0;
}

static void write_cov_descriptor(void)
{
    VkDescriptorImageInfo ii;
    VkWriteDescriptorSet wr;
    memset(&ii, 0, sizeof(ii));
    ii.sampler = T.sampler;
    ii.imageView = T.cov_view;
    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    memset(&wr, 0, sizeof(wr));
    wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr.dstSet = T.dset;
    wr.dstBinding = 1;
    wr.descriptorCount = 1;
    wr.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wr.pImageInfo = &ii;
    vkUpdateDescriptorSets(T.device, 1, &wr, 0, NULL);
}

/* Shadertoy iDate: (year, month-1, day, seconds since local midnight). */
static void fill_date(float date[4])
{
    time_t now = time(NULL);
    struct tm lt;
    localtime_r(&now, &lt);
    date[0] = (float)(lt.tm_year + 1900);
    date[1] = (float)lt.tm_mon;
    date[2] = (float)lt.tm_mday;
    date[3] = (float)(lt.tm_hour * 3600 + lt.tm_min * 60 + lt.tm_sec);
}

/* gterminal cell state bits (private to gterminal.c, mirrored here). */
#define GST_UNDERLINE 0x01
#define GST_REVERSE   0x02
#define GST_FLASH     0x04
#define GST_HIDE      0x08
#define GST_BOLD      0x10

/* Map a textgrid cell onto the phosphor text modes: the display is a
 * monochrome green CRT, so hue collapses to intensity - bright colours and
 * bold glow, reverse video / coloured backgrounds / selection invert. */
static uint8_t cell_mode(const textchar_t *tc)
{
    uint8_t m = OLDDISP_NORMAL;
    if (tc->state & GST_REVERSE)   m |= OLDDISP_INVERT;
    if (tc->state & GST_UNDERLINE) m |= OLDDISP_UNDERLINE;
    if (tc->state & GST_FLASH)     m |= OLDDISP_BLINK;
    if (tc->state & GST_BOLD)      m |= OLDDISP_GLOW;
    if (tc->bg_color != 0)         m |= OLDDISP_INVERT;
    if (tc->color != 0) {
        uint32_t rgb = tc->color & 0x00ffffffu;
        uint32_t luma = ((rgb >> 16) & 0xff) * 3 +
                        ((rgb >> 8) & 0xff) * 6 + (rgb & 0xff);
        if (luma > 0x80 * 10) m |= OLDDISP_GLOW;
    }
    return m;
}

/* The bitmap font covers ASCII 32..126 only. */
static uint16_t cell_char(UNICODE16 c, uint16_t state)
{
    if (state & GST_HIDE) return ' ';
    if (c >= 32 && c <= 126) return c;
    if (c > 126) return '?';
    return ' ';
}

static bool cell_in_selection(int32_t row, int32_t col)
{
    const gterm_selection_t *s = &term.selection;
    if (!s->visible) return false;
    int32_t r1 = s->anchor_row, c1 = s->anchor_col;
    int32_t r2 = s->cur_row,    c2 = s->cur_col;
    if (r1 > r2 || (r1 == r2 && c1 > c2)) {
        int32_t t = r1; r1 = r2; r2 = t;
        t = c1; c1 = c2; c2 = t;
    }
    if (row < r1 || row > r2) return false;
    if ((row == r1 && col < c1) || (row == r2 && col > c2)) return false;
    return true;
}

/* Re-stamp the glyphs only when the terminal content/view, the blink
 * phase (floor(iTime*BLINKRATE) mod 2) or the window size changed. */
static void update_coverage(void)
{
    olddisp_term_frame f;
    olddisp_frame ef;
    int phase;

    if (!T.cov_map || !T.cov_grid) return;
    phase = (int)floorf(effect_time * 2.0f) & 1;
    if (phase == cov_phase && cov_rev == term_rev &&
        cov_w == (int)T.width && cov_h == (int)T.height)
        return;

    f.width = (int)T.width;
    f.height = (int)T.height;
    f.itime = effect_time;

    pthread_mutex_lock(&term_lock);
    term.flash_show = (phase == 0);
    f.cols = (int)term.cols;
    f.rows = (int)term.rows;
    if (f.cols * f.rows > t_cells_cap) {
        free(t_cells);
        t_cells_cap = f.cols * f.rows;
        t_cells = (olddisp_cell *)malloc((size_t)t_cells_cap * sizeof(olddisp_cell));
    }
    f.cells = t_cells;
    f.cursor_col = f.cursor_row = -1;

    if (t_cells != NULL && term.textgrid != NULL) {
        textgrid_t *tg = term.textgrid;
        int32_t first = term.textgrid_start_row + term.scroll_offset;
        if (first < 0) first = 0;
        for (int r = 0; r < f.rows; r++) {
            int32_t gr = first + r;
            for (int c = 0; c < f.cols; c++) {
                olddisp_cell *cell = &t_cells[r * f.cols + c];
                if (gr < (int32_t)tg->rows && tg->grid != NULL) {
                    const textchar_t *tc = &tg->grid[(size_t)gr * tg->cols + c];
                    cell->ch = cell_char(tc->c, tc->state);
                    cell->mode = cell_in_selection(gr, c) ?
                                 OLDDISP_INVERT : cell_mode(tc);
                } else {
                    cell->ch = ' ';
                    cell->mode = cell_in_selection(gr, c) ?
                                 OLDDISP_INVERT : OLDDISP_NORMAL;
                }
            }
        }
        /* blinking block cursor, only on the live view (mirrors draw_curs) */
        if (term.show_curs && term.flash_show && term.scroll_offset == 0 &&
            tg->grid != NULL && tg->rows > 0) {
            int32_t cr = tg->curs_y - first;
            int32_t cc = tg->curs_x;
            uint32_t at = (uint32_t)tg->curs_x + (uint32_t)tg->curs_y * tg->cols;
            if (at < tg->total_rows * tg->cols && tg->grid[at].c == '\n') {
                cc = 0;
                cr++;
            }
            if (cc >= f.cols) cc = f.cols - 1;
            if (cr >= 0 && cr < f.rows) {
                f.cursor_col = cc;
                f.cursor_row = cr;
            }
        }
    }
    pthread_mutex_unlock(&term_lock);

    if (t_cells == NULL) return;
    olddisp_render_term(&f, T.cov_grid);
    /* rows bottom-up: v=0 addresses the screen's bottom row, matching the
     * Y flip in shaders/vkolddisp.frag (Shadertoy's bottom-left origin). */
    ef.width = f.width;
    ef.height = f.height;
    olddisp_encode(&ef, T.cov_grid, (uint8_t *)T.cov_map);
    /* The mapping stays live, so flush is the only signal that its pixels
     * changed: the GPU backend re-tiles a sampled image only when its backing's
     * content version moves, and would otherwise keep sampling the first stamp. */
    {
        VkMappedMemoryRange mr;
        memset(&mr, 0, sizeof(mr));
        mr.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
        mr.memory = T.cov_mem;
        mr.offset = 0;
        mr.size = VK_WHOLE_SIZE;
        vkFlushMappedMemoryRanges(T.device, 1, &mr);
    }
    cov_phase = phase;
    cov_rev = term_rev;
    cov_w = f.width;
    cov_h = f.height;
}

/* ---- swapchain / framebuffers -------------------------------------------- */
static int create_swapchain_views_fbs(void)
{
    uint32_t i;
    VkImageViewCreateInfo ivci;
    VkFramebufferCreateInfo fbci;

    if (vkGetSwapchainImagesKHR(T.device, T.swapchain, &T.sc_count, NULL) != VK_SUCCESS)
        return -1;
    if (T.sc_count > MAX_SC_IMAGES) T.sc_count = MAX_SC_IMAGES;
    if (vkGetSwapchainImagesKHR(T.device, T.swapchain, &T.sc_count, T.sc_images) != VK_SUCCESS)
        return -1;

    for (i = 0; i < T.sc_count; i++) {
        memset(&ivci, 0, sizeof(ivci));
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = T.sc_images[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = T.format;
        ivci.components.r = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.components.g = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.components.b = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.components.a = VK_COMPONENT_SWIZZLE_IDENTITY;
        ivci.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        ivci.subresourceRange.baseMipLevel = 0;
        ivci.subresourceRange.levelCount = 1;
        ivci.subresourceRange.baseArrayLayer = 0;
        ivci.subresourceRange.layerCount = 1;
        if (vkCreateImageView(T.device, &ivci, NULL, &T.sc_views[i]) != VK_SUCCESS)
            return -1;

        memset(&fbci, 0, sizeof(fbci));
        fbci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fbci.renderPass = T.rp;
        fbci.attachmentCount = 1;
        fbci.pAttachments = &T.sc_views[i];
        fbci.width = T.width;
        fbci.height = T.height;
        fbci.layers = 1;
        if (vkCreateFramebuffer(T.device, &fbci, NULL, &T.sc_fbs[i]) != VK_SUCCESS)
            return -1;
    }
    return 0;
}

static int create_swapchain(void)
{
    VkSwapchainCreateInfoKHR sci;
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = T.surface;
    sci.minImageCount = 1;
    sci.imageFormat = T.format;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent.width = T.width;
    sci.imageExtent.height = T.height;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    sci.clipped = VK_TRUE;
    if (vkCreateSwapchainKHR(T.device, &sci, NULL, &T.swapchain) != VK_SUCCESS)
        return -1;
    return 0;
}

static void destroy_sc_objects(void)
{
    uint32_t i;
    for (i = 0; i < T.sc_count; i++) {
        if (T.sc_fbs[i])   { vkDestroyFramebuffer(T.device, T.sc_fbs[i], NULL); T.sc_fbs[i] = VK_NULL_HANDLE; }
        if (T.sc_views[i]) { vkDestroyImageView(T.device, T.sc_views[i], NULL); T.sc_views[i] = VK_NULL_HANDLE; }
    }
    T.sc_count = 0;
    if (T.swapchain) { vkDestroySwapchainKHR(T.device, T.swapchain, NULL); T.swapchain = VK_NULL_HANDLE; }
}

static void recreate_swapchain(uint32_t w, uint32_t h)
{
    if (!T.ready || w == 0 || h == 0) return;
    if (w == T.width && h == T.height) return;

    vkDeviceWaitIdle(T.device);
    destroy_sc_objects();
    destroy_coverage();

    T.width = w; T.height = h;
    if (create_swapchain() != 0 || create_coverage(w, h) != 0 ||
        create_swapchain_views_fbs() != 0) {
        T.ready = 0;
        printf("vkolddisp: swapchain recreate failed at %ux%u\n", w, h);
        return;
    }
    write_cov_descriptor();
    resize_terminal(w, h);
}

/* ---- init ---------------------------------------------------------------- */
static int init_vulkan(uint32_t width, uint32_t height)
{
    PFN_vkCreateEwokOSSurfaceVK_t pfnCreateSurface;
    VkInstanceCreateInfo ici;
    VkApplicationInfo app;
    VkDeviceCreateInfo dci;
    VkDeviceQueueCreateInfo qci;
    VkQueueFamilyProperties qfam[16];
    uint32_t nphys = 0, nq = 16, i;
    float prio = 1.0f;
    VkSurfaceFormatKHR sfmt;
    VkAttachmentDescription att;
    VkAttachmentReference colorRef;
    VkSubpassDescription subpass;
    VkRenderPassCreateInfo rpci;
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci;
    VkPipelineShaderStageCreateInfo stages[2];
    VkPipelineVertexInputStateCreateInfo vi;
    VkVertexInputBindingDescription vbind;
    VkVertexInputAttributeDescription vattr;
    VkPipelineInputAssemblyStateCreateInfo ia;
    VkPipelineViewportStateCreateInfo vps;
    VkPipelineRasterizationStateCreateInfo rs;
    VkPipelineMultisampleStateCreateInfo ms;
    VkPipelineDepthStencilStateCreateInfo ds;
    VkPipelineColorBlendAttachmentState cba;
    VkPipelineColorBlendStateCreateInfo cb;
    VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
    VkPipelineDynamicStateCreateInfo dsci;
    VkGraphicsPipelineCreateInfo gpci;
    VkPipelineLayoutCreateInfo plci;
    VkDescriptorSetLayoutBinding binds[2];
    VkDescriptorSetLayoutCreateInfo dslci;
    VkDescriptorPoolSize psz[2];
    VkDescriptorPoolCreateInfo dpci;
    VkDescriptorSetAllocateInfo dsai;
    VkDescriptorBufferInfo bi;
    VkDescriptorImageInfo ii;
    VkWriteDescriptorSet wr[2];
    VkSamplerCreateInfo sci;
    VkCommandPoolCreateInfo cpci;
    VkCommandBufferAllocateInfo cbai;
    VkFenceCreateInfo fci;
    VkSemaphoreCreateInfo semci;

    memset(&T, 0, sizeof(T));
    T.width = width; T.height = height;

    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "vkolddisp";
    app.apiVersion = VK_API_VERSION_1_3;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &T.instance) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateInstance failed\n"); return -1;
    }

    pfnCreateSurface = (PFN_vkCreateEwokOSSurfaceVK_t)(void *)
        vkGetInstanceProcAddr(T.instance, "vkCreateEwokOSSurfaceVK");
    if (!pfnCreateSurface) { printf("vkolddisp: no EwokOS surface entry\n"); return -1; }
    if (pfnCreateSurface(T.instance, width, height, VK_FORMAT_B8G8R8A8_UNORM,
                         (void *)olddisp_present, NULL, &T.surface) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateEwokOSSurfaceVK failed\n"); return -1;
    }

    if (vkEnumeratePhysicalDevices(T.instance, &nphys, NULL) != VK_SUCCESS || nphys == 0) {
        printf("vkolddisp: no physical devices\n"); return -1;
    }
    nphys = 1;
    vkEnumeratePhysicalDevices(T.instance, &nphys, &T.phys);

    vkGetPhysicalDeviceQueueFamilyProperties(T.phys, &nq, qfam);
    for (i = 0; i < nq; i++)
        if (qfam[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { T.qfi = i; break; }

    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = T.qfi;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if (vkCreateDevice(T.phys, &dci, NULL, &T.device) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateDevice failed\n"); return -1;
    }
    vkGetDeviceQueue(T.device, T.qfi, 0, &T.queue);

    T.format = VK_FORMAT_B8G8R8A8_UNORM;
    {
        uint32_t nfmt = 1;
        if (vkGetPhysicalDeviceSurfaceFormatsKHR(T.phys, T.surface, &nfmt, &sfmt) == VK_SUCCESS
            && nfmt >= 1 && sfmt.format != VK_FORMAT_UNDEFINED)
            T.format = sfmt.format;
    }

    if (create_swapchain() != 0) return -1;
    if (create_coverage(width, height) != 0) return -1;

    /* render pass: colour only (the effect is a fullscreen image, no depth) */
    memset(&att, 0, sizeof(att));
    att.format = T.format;
    att.samples = VK_SAMPLE_COUNT_1_BIT;
    att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    att.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    att.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    colorRef.attachment = 0;
    colorRef.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    memset(&subpass, 0, sizeof(subpass));
    subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    subpass.colorAttachmentCount = 1;
    subpass.pColorAttachments = &colorRef;
    memset(&rpci, 0, sizeof(rpci));
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &att;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &subpass;
    if (vkCreateRenderPass(T.device, &rpci, NULL, &T.rp) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateRenderPass failed\n"); return -1;
    }

    if (create_swapchain_views_fbs() != 0) {
        printf("vkolddisp: swapchain views/framebuffers failed\n"); return -1;
    }

    /* Fullscreen coverage as a grid of small triangles (see OD_GRID_* above).
     * NDC [-1,1]^2 is partitioned into OD_GRID_X x OD_GRID_Y cells, each split
     * into two triangles; cull is NONE so winding is free.  Every pixel is still
     * covered and the FS reads only gl_FragCoord, so the image is unchanged. */
    {
        const int gx = OD_GRID_X, gy = OD_GRID_Y;
        size_t nbytes = (size_t)OD_VERTS * 2 * sizeof(float);
        float *mesh = (float *)malloc(nbytes);
        size_t o = 0;
        int cx, cy;
        if (!mesh) { printf("vkolddisp: mesh alloc failed\n"); return -1; }
        for (cy = 0; cy < gy; cy++) {
            float y0 = -1.0f + 2.0f * (float)cy / (float)gy;
            float y1 = -1.0f + 2.0f * (float)(cy + 1) / (float)gy;
            for (cx = 0; cx < gx; cx++) {
                float x0 = -1.0f + 2.0f * (float)cx / (float)gx;
                float x1 = -1.0f + 2.0f * (float)(cx + 1) / (float)gx;
                mesh[o++] = x0; mesh[o++] = y0;
                mesh[o++] = x1; mesh[o++] = y0;
                mesh[o++] = x1; mesh[o++] = y1;
                mesh[o++] = x0; mesh[o++] = y0;
                mesh[o++] = x1; mesh[o++] = y1;
                mesh[o++] = x0; mesh[o++] = y1;
            }
        }
        if (hbuf_create(T.device, T.phys, &T.pos, nbytes,
                        VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) != 0) {
            printf("vkolddisp: triangle buffer failed\n"); free(mesh); return -1;
        }
        memcpy(T.pos.map, mesh, nbytes);
        free(mesh);
    }
    if (hbuf_create(T.device, T.phys, &T.ubo, sizeof(olddisp_ubo_t),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) != 0) {
        printf("vkolddisp: UBO buffer failed\n"); return -1;
    }
    memset(T.ubo.map, 0, sizeof(olddisp_ubo_t));

    /* sampler: NEAREST + CLAMP is all the CPU device implements; the FS
     * wrapper fetches texel centers, which is exact under that contract. */
    memset(&sci, 0, sizeof(sci));
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_NEAREST;
    sci.minFilter = VK_FILTER_NEAREST;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1.0f;
    if (vkCreateSampler(T.device, &sci, NULL, &T.sampler) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateSampler failed\n"); return -1;
    }

    /* descriptor set layout: binding 0 = Params UBO, binding 1 = coverage */
    memset(binds, 0, sizeof(binds));
    binds[0].binding = 0;
    binds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binds[0].descriptorCount = 1;
    binds[0].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    binds[1].binding = 1;
    binds[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    binds[1].descriptorCount = 1;
    binds[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = binds;
    if (vkCreateDescriptorSetLayout(T.device, &dslci, NULL, &T.dsl) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateDescriptorSetLayout failed\n"); return -1;
    }

    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &T.dsl;
    if (vkCreatePipelineLayout(T.device, &plci, NULL, &T.pl) != VK_SUCCESS) {
        printf("vkolddisp: vkCreatePipelineLayout failed\n"); return -1;
    }

    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(kOlddispVs); smci.pCode = kOlddispVs;
    if (vkCreateShaderModule(T.device, &smci, NULL, &vs) != VK_SUCCESS) {
        printf("vkolddisp: VS module failed\n"); return -1;
    }
    smci.codeSize = sizeof(kOlddispFs); smci.pCode = kOlddispFs;
    if (vkCreateShaderModule(T.device, &smci, NULL, &fs) != VK_SUCCESS) {
        printf("vkolddisp: FS module failed\n"); return -1;
    }
    memset(stages, 0, sizeof(stages));
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs; stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs; stages[1].pName = "main";

    memset(&vbind, 0, sizeof(vbind));
    vbind.binding = 0; vbind.stride = 2 * sizeof(float);
    vbind.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    memset(&vattr, 0, sizeof(vattr));
    vattr.location = 0; vattr.binding = 0; vattr.offset = 0;
    vattr.format = VK_FORMAT_R32G32_SFLOAT;
    memset(&vi, 0, sizeof(vi));
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = 1; vi.pVertexBindingDescriptions = &vbind;
    vi.vertexAttributeDescriptionCount = 1; vi.pVertexAttributeDescriptions = &vattr;

    memset(&ia, 0, sizeof(ia));
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    memset(&vps, 0, sizeof(vps));
    vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vps.viewportCount = 1; vps.scissorCount = 1;
    memset(&rs, 0, sizeof(rs));
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    memset(&ms, 0, sizeof(ms));
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    memset(&ds, 0, sizeof(ds));
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    ds.depthTestEnable = VK_FALSE;
    ds.depthWriteEnable = VK_FALSE;
    memset(&cba, 0, sizeof(cba));
    cba.blendEnable = VK_FALSE;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    memset(&cb, 0, sizeof(cb));
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1; cb.pAttachments = &cba;
    memset(&dsci, 0, sizeof(dsci));
    dsci.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dsci.dynamicStateCount = 2; dsci.pDynamicStates = dyn;

    memset(&gpci, 0, sizeof(gpci));
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.stageCount = 2; gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vps;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dsci;
    gpci.layout = T.pl;
    gpci.renderPass = T.rp;
    gpci.subpass = 0;
    if (vkCreateGraphicsPipelines(T.device, VK_NULL_HANDLE, 1, &gpci, NULL, &T.pipeline)
            != VK_SUCCESS) {
        printf("vkolddisp: vkCreateGraphicsPipelines failed\n"); return -1;
    }
    vkDestroyShaderModule(T.device, vs, NULL);
    vkDestroyShaderModule(T.device, fs, NULL);

    psz[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    psz[0].descriptorCount = 1;
    psz[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    psz[1].descriptorCount = 1;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 2;
    dpci.pPoolSizes = psz;
    if (vkCreateDescriptorPool(T.device, &dpci, NULL, &T.dpool) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateDescriptorPool failed\n"); return -1;
    }
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = T.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &T.dsl;
    if (vkAllocateDescriptorSets(T.device, &dsai, &T.dset) != VK_SUCCESS) {
        printf("vkolddisp: vkAllocateDescriptorSets failed\n"); return -1;
    }

    memset(&bi, 0, sizeof(bi));
    bi.buffer = T.ubo.buf;
    bi.offset = 0;
    bi.range = sizeof(olddisp_ubo_t);
    memset(&ii, 0, sizeof(ii));
    ii.sampler = T.sampler;
    ii.imageView = T.cov_view;
    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    memset(wr, 0, sizeof(wr));
    wr[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[0].dstSet = T.dset;
    wr[0].dstBinding = 0;
    wr[0].descriptorCount = 1;
    wr[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    wr[0].pBufferInfo = &bi;
    wr[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    wr[1].dstSet = T.dset;
    wr[1].dstBinding = 1;
    wr[1].descriptorCount = 1;
    wr[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wr[1].pImageInfo = &ii;
    vkUpdateDescriptorSets(T.device, 2, wr, 0, NULL);

    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = T.qfi;
    if (vkCreateCommandPool(T.device, &cpci, NULL, &T.cpool) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateCommandPool failed\n"); return -1;
    }
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = T.cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(T.device, &cbai, &T.cmd) != VK_SUCCESS) {
        printf("vkolddisp: vkAllocateCommandBuffers failed\n"); return -1;
    }
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(T.device, &fci, NULL, &T.fence) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateFence failed\n"); return -1;
    }
    memset(&semci, 0, sizeof(semci));
    semci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (vkCreateSemaphore(T.device, &semci, NULL, &T.acquired) != VK_SUCCESS) {
        printf("vkolddisp: vkCreateSemaphore failed\n"); return -1;
    }

    T.ready = 1;
    return 0;
}

/* ---- frame --------------------------------------------------------------- */
static void render_frame(uint32_t idx, float dt)
{
    VkCommandBufferBeginInfo bi;
    VkRenderPassBeginInfo rpi;
    VkClearValue clear;
    VkViewport vp;
    VkRect2D sc;
    VkDeviceSize offset = 0;
    VkSubmitInfo si;
    VkPresentInfoKHR pi;
    VkResult res;
    olddisp_ubo_t *u = (olddisp_ubo_t *)T.ubo.map;

    effect_time += dt;
    u->resolution[0] = (float)T.width;
    u->resolution[1] = (float)T.height;
    u->time = effect_time;
    u->frame = effect_frame;
    u->time_delta = dt;
    fill_date(u->date);
    effect_frame++;
    update_coverage();

    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(T.cmd, &bi) != VK_SUCCESS) return;

    clear.color.float32[0] = 0.0f;
    clear.color.float32[1] = 0.0f;
    clear.color.float32[2] = 0.0f;
    clear.color.float32[3] = 1.0f;
    memset(&rpi, 0, sizeof(rpi));
    rpi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rpi.renderPass = T.rp;
    rpi.framebuffer = T.sc_fbs[idx];
    rpi.renderArea.offset.x = 0;
    rpi.renderArea.offset.y = 0;
    rpi.renderArea.extent.width = T.width;
    rpi.renderArea.extent.height = T.height;
    rpi.clearValueCount = 1;
    rpi.pClearValues = &clear;
    vkCmdBeginRenderPass(T.cmd, &rpi, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(T.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, T.pipeline);
    vkCmdBindDescriptorSets(T.cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, T.pl,
                            0, 1, &T.dset, 0, NULL);

    vp.x = 0; vp.y = 0;
    vp.width = (float)T.width; vp.height = (float)T.height;
    vp.minDepth = 0.0f; vp.maxDepth = 1.0f;
    vkCmdSetViewport(T.cmd, 0, 1, &vp);
    sc.offset.x = 0; sc.offset.y = 0;
    sc.extent.width = T.width; sc.extent.height = T.height;
    vkCmdSetScissor(T.cmd, 0, 1, &sc);

    vkCmdBindVertexBuffers(T.cmd, 0, 1, &T.pos.buf, &offset);
    vkCmdDraw(T.cmd, OD_VERTS, 1, 0, 0);

    vkCmdEndRenderPass(T.cmd);
    if (vkEndCommandBuffer(T.cmd) != VK_SUCCESS) return;

    vkResetFences(T.device, 1, &T.fence);
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &T.cmd;
    if (vkQueueSubmit(T.queue, 1, &si, T.fence) != VK_SUCCESS) return;
    vkWaitForFences(T.device, 1, &T.fence, VK_TRUE, 2000000000ull);

    memset(&pi, 0, sizeof(pi));
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.swapchainCount = 1;
    pi.pSwapchains = &T.swapchain;
    pi.pImageIndices = &idx;
    pi.pResults = &res;
    vkQueuePresentKHR(T.queue, &pi);
}

/* ---- input --------------------------------------------------------------- */
static void on_event(xwin_t *xwin, xevent_t *ev)
{
    (void)xwin;
    if (ev->type == XEVT_IM) {
        if (ev->state == XIM_STATE_PRESS) {
            int c = ev->value.im.value;
            /* Every key goes to the shell (ESC included: vi needs it);
             * modifier-only presses are swallowed as in xterm. */
            if (c > 0 && c < 128 &&
                c != KEY_LSHIFT && c != KEY_RSHIFT && c != KEY_CTRL) {
                pthread_mutex_lock(&term_lock);
                term_input_char((char)c);
                gterminal_scroll(&term, 0);
                term_rev++;
                pthread_mutex_unlock(&term_lock);
                if (_dev != NULL)
                    vfs_wakeup(_dev->mnt_info.node, VFS_EVT_RD);
                flush_output();
            }
        }
    }
    else if (ev->type == XEVT_MOUSE) {
        gpos_t pos = xwin_get_inside_pos(xwin, ev->value.mouse.x, ev->value.mouse.y);
        int32_t state  = ev->state;
        int32_t button = ev->value.mouse.button;

        if (state == MOUSE_STATE_MOVE) {
            if (button == MOUSE_BUTTON_SCROLL_UP ||
                button == MOUSE_BUTTON_SCROLL_DOWN) {
                pthread_mutex_lock(&term_lock);
                if (gterminal_scroll(&term,
                        button == MOUSE_BUTTON_SCROLL_UP ? 1 : -1))
                    term_rev++;
                pthread_mutex_unlock(&term_lock);
            }
            return;
        }

        if (button == MOUSE_BUTTON_RIGHT) {
            if (state == MOUSE_STATE_DOWN)
                paste_clipboard();
            return;
        }

        if (button == MOUSE_BUTTON_LEFT) {
            if (state == MOUSE_STATE_DOWN) {
                sel_pressed = true;
                sel_active = false;
                sel_click_eaten = false;
                sel_anchor = pos;
            }
            else if (state == MOUSE_STATE_DRAG && sel_pressed) {
                /* classic terminal drag-select; the grid paints from the
                 * window's top-left corner */
                pthread_mutex_lock(&term_lock);
                if (!sel_active) {
                    gterminal_select_begin_at(&term, sel_anchor.x,
                                              sel_anchor.y);
                    sel_active = true;
                }
                gterminal_select_extend_at(&term, pos.x, pos.y);
                term_rev++;
                pthread_mutex_unlock(&term_lock);
            }
            else if (state == MOUSE_STATE_UP && sel_pressed) {
                pthread_mutex_lock(&term_lock);
                if (sel_active) {
                    /* release copies the selection, X11-style */
                    gterminal_select_end(&term);
                    char *text = gterminal_select_copy(&term);
                    if (text != NULL) {
                        if (text[0] != 0)
                            clipboard_set_text(text);
                        free(text);
                    }
                    sel_click_eaten = true;
                } else {
                    gterminal_select_clear(&term);
                }
                term_rev++;
                pthread_mutex_unlock(&term_lock);
                sel_pressed = false;
                sel_active = false;
            }
            else if (state == MOUSE_STATE_CLICK) {
                if (sel_click_eaten) {
                    /* release of a short selection drag: keep the copied
                     * selection, don't toggle the soft keyboard */
                    sel_click_eaten = false;
                }
                else {
                    /* plain tap: toggle the soft keyboard */
                    xim_shown = !xim_shown;
                    xwin_call_xim(xwin, xim_shown);
                }
            }
        }
    }
}

/* ---- frame timing -------------------------------------------------------- */
static uint32_t last_frame_tic = 0;

static float frame_dt(void)
{
    uint32_t cur = 0;
    float dt;
    kernel_tic32(NULL, NULL, &cur);
    if (last_frame_tic == 0) last_frame_tic = cur;
    dt = (float)(cur - last_frame_tic) / 1000000.0f;
    last_frame_tic = cur;
    if (dt > 0.1f) dt = 0.1f;
    return dt;
}

static void on_repaint(xwin_t *xwin, graph_t *g)
{
    uint32_t idx = 0;
    float dt;
    (void)xwin;
    if (!T.ready) return;
    if (g && g->w > 0 && g->h > 0 &&
        ((uint32_t)g->w != T.width || (uint32_t)g->h != T.height))
        recreate_swapchain((uint32_t)g->w, (uint32_t)g->h);
    if (!T.ready) return;
    g_cur = g;
    if (vkAcquireNextImageKHR(T.device, T.swapchain, UINT64_MAX, T.acquired,
                              VK_NULL_HANDLE, &idx) != VK_SUCCESS)
        return;
    if (idx >= T.sc_count) idx = 0;
    dt = frame_dt();
    render_frame(idx, dt);
}

static void loop(void *p)
{
    flush_output();
    xwin_repaint((xwin_t *)p);
    usleep(1000);
}

static void cleanup_vulkan(void)
{
    uint32_t i;
    if (!T.device) return;
    for (i = 0; i < T.sc_count; i++) {
        if (T.sc_fbs[i])   vkDestroyFramebuffer(T.device, T.sc_fbs[i], NULL);
        if (T.sc_views[i]) vkDestroyImageView(T.device, T.sc_views[i], NULL);
    }
    hbuf_destroy(T.device, &T.pos);
    hbuf_destroy(T.device, &T.ubo);
    destroy_coverage();
    if (T.sampler)  vkDestroySampler(T.device, T.sampler, NULL);
    if (T.acquired) vkDestroySemaphore(T.device, T.acquired, NULL);
    if (T.fence)    vkDestroyFence(T.device, T.fence, NULL);
    if (T.cpool)    vkDestroyCommandPool(T.device, T.cpool, NULL);
    if (T.dpool)    vkDestroyDescriptorPool(T.device, T.dpool, NULL);
    if (T.pipeline) vkDestroyPipeline(T.device, T.pipeline, NULL);
    if (T.pl)       vkDestroyPipelineLayout(T.device, T.pl, NULL);
    if (T.dsl)      vkDestroyDescriptorSetLayout(T.device, T.dsl, NULL);
    if (T.rp)       vkDestroyRenderPass(T.device, T.rp, NULL);
    if (T.swapchain) vkDestroySwapchainKHR(T.device, T.swapchain, NULL);
    vkDestroyDevice(T.device, NULL);
    if (T.surface)  vkDestroySurfaceKHR(T.instance, T.surface, NULL);
    if (T.instance) vkDestroyInstance(T.instance, NULL);
}

/* ---- shell session lifecycle (xterm precedent) --------------------------- */
static volatile bool _console_live = false;

static void terminate_shell_session(void)
{
    if (_shell_pid <= 0)
        return;
    uint32_t live_uuid = proc_get_uuid(_shell_pid);
    if (live_uuid == 0)
        return;
    kill(_shell_pid, SIGKILL);
    for (int i = 0; i < 100; i++) {
        if (proc_get_uuid(_shell_pid) == 0)
            break;
        usleep(10000);
    }
}

/* GUI thread: owns the window, the Vulkan device and the terminal engine.
 * The main thread stays parked in device_run() serving the shell. */
static void *thread_loop(void *p)
{
    x_t x;
    xwin_t *xwin;
    (void)p;

    if (init_vulkan(OLDDISP_W, OLDDISP_H) != 0) {
        cleanup_vulkan();
        _win_failed = true;
        _win_opened = true;
        return NULL;
    }

    x_init(&x, NULL);
    x.on_loop = loop;
    xwin = xwin_open(&x, -1, 32, 32, OLDDISP_W, OLDDISP_H, "vkolddisp",
                     XWIN_STYLE_NORMAL);
    if (xwin == NULL) {
        cleanup_vulkan();
        _win_failed = true;
        _win_opened = true;
        return NULL;
    }
    xwin->on_event = on_event;
    xwin->on_repaint = on_repaint;
    xwin_fullscreen(xwin);
    xwin_set_visible(xwin, true);
    _console_live = true;
    _win_opened = true;

    x_run(&x, xwin);

    /* window closed: tear down the UI, then release the device and shell */
    _console_live = false;
    xwin_destroy(xwin);
    cleanup_vulkan();
    pthread_mutex_lock(&term_lock);
    gterminal_close(&term);
    pthread_mutex_unlock(&term_lock);
    free(t_cells);
    t_cells = NULL;
    t_cells_cap = 0;
    vfs_wakeup(_dev->mnt_info.node, VFS_EVT_RD | VFS_EVT_CLOSE);
    terminate_shell_session();
    device_stop(_dev);
    return NULL;
}

static int console_write(vdevice_t *dev, int fd, int from_pid, fsinfo_t *info,
                         const void *buf, int size, off_t offset, void *p)
{
    (void)dev; (void)fd; (void)from_pid; (void)info; (void)offset; (void)p;
    if (size <= 0 || !_console_live)
        return 0;

    if ((_tty.tio.c_oflag & OPOST) == 0) {
        output_queue_push((const char *)buf, size);
    }
    else {
        /* OPOST may expand NL->CRLF, so give tty_output room to grow. */
        char *tmp = (char *)malloc((size_t)size * 2);
        if (tmp != NULL) {
            int m = tty_output(&_tty, (const char *)buf, size, tmp, size * 2);
            output_queue_push(tmp, m);
            free(tmp);
        }
        else {
            output_queue_push((const char *)buf, size);
        }
    }
    return size;
}

static int console_read(vdevice_t *dev, int fd, int from_pid, fsinfo_t *info,
                        void *buf, int size, off_t offset, void *p)
{
    (void)dev; (void)fd; (void)info; (void)offset; (void)p;

    pthread_mutex_lock(&term_lock);
    tty_set_foreground(&_tty, from_pid);
    pthread_mutex_unlock(&term_lock);

    if (!_console_live)
        return 0;   /* closed */
    if (size <= 0)
        return VFS_ERR_RETRY;

    int i;
    for (i = 0; i < size; i++) {
        char c;
        if (buffer_pop_char(&c) != 0)
            break;
        ((char *)buf)[i] = c;
    }
    return (i == 0) ? VFS_ERR_RETRY : i;
}

static uint32_t console_check_poll_events(vdevice_t *dev, int fd, int from_pid,
                                          fsinfo_t *info, void *p)
{
    (void)dev; (void)fd; (void)from_pid; (void)info; (void)p;
    if (!_console_live)
        return VFS_EVT_CLOSE;
    if (!buffer_is_empty())
        return VFS_EVT_RD;
    return 0;
}

static int console_loop(vdevice_t *dev, void *p)
{
    (void)dev; (void)p;
    usleep(20000);
    return 0;
}

static int console_dcntl(vdevice_t *dev, int from_pid, int cmd,
                         proto_t *in, proto_t *ret, void *p)
{
    (void)dev; (void)from_pid; (void)p;
    int rc;
    /* Report the live textgrid geometry so TIOCGWINSZ answers without a
     * probe; term_lock serialises _tty against the GUI input path. */
    pthread_mutex_lock(&term_lock);
    if (term.textgrid != NULL)
        tty_set_winsize(&_tty, (unsigned short)term.rows,
                        (unsigned short)term.cols);
    rc = tty_dev_cntl(&_tty, cmd, in, ret);
    pthread_mutex_unlock(&term_lock);
    return rc;
}

static void do_signal(int sig, void *p)
{
    (void)sig; (void)p;
    _dev->terminated = true;
}

static int run(const char *mnt_point)
{
    sys_signal_init();
    sys_signal(SYS_SIG_STOP, do_signal, NULL);
    _buffer = charbuf_new(4096);
    pthread_mutex_init(&_buffer_lock, NULL);
    pthread_mutex_init(&_output_lock, NULL);
    pthread_mutex_init(&term_lock, NULL);
    _output_pending = new std::string();
    tty_init(&_tty);

    gterminal_init(&term);
    gterminal_set_max_rows(&term, 1024);
    term.output_callback = term_reply;   /* CPR/DSR replies reach the shell */
    resize_terminal(OLDDISP_W, OLDDISP_H);

    vdevice_t dev;
    memset(&dev, 0, sizeof(vdevice_t));
    strcpy(dev.desc, "vkconsole");
    dev.write = console_write;
    dev.read = console_read;
    dev.loop_step = console_loop;
    dev.check_poll_events = console_check_poll_events;
    dev.dev_cntl = console_dcntl;
    _dev = &dev;

    pthread_t tid;
    pthread_create(&tid, NULL, thread_loop, NULL);

    while (!_win_opened)
        usleep(100000);

    /* Without a window there is nothing to attach a shell to; bail out
     * instead of publishing a console device that can never show anything. */
    if (_win_failed)
        return -1;

    /* multi_task: the shell blocks on read() for long stretches; worker
     * threads must serve it while the GUI thread renders (nxterm lesson). */
    device_run(&dev, mnt_point, FS_TYPE_CHAR, 0600, true);
    /* Serving ended (a refused mount, or a stop signal).  The shell already
     * holds this console on its stdio, and a live holder keeps the mount slot
     * allocated after we die - so leaving it behind leaks one of the 32 vfsd
     * mount slots per failed run until no console can mount at all. */
    terminate_shell_session();
    syscall1(SYS_EXIT, (ewokos_addr_t)0);
    __builtin_unreachable();
}

static int set_stdio(const char *dev)
{
    int fd = open(dev, O_RDWR);
    if (fd > 0) {
        dup2(fd, 0);
        dup2(fd, 1);
        dup2(fd, VFS_BACKUP_FD0);
        dup2(fd, VFS_BACKUP_FD1);
        close(fd);
        setenv("CONSOLE_ID", dev);
        return 0;
    }
    return -1;
}

int main(int argc, char *argv[])
{
    char dev[128];
    uint32_t tic = 0;
    (void)argc; (void)argv;
    /* pid alone is not unique: pids are recycled, and a node left behind by an
     * earlier instance makes vfs_mount refuse the name (0600, foreign owner).
     * The boot tick keeps every run's console node distinct. */
    kernel_tic32(NULL, NULL, &tic);
    snprintf(dev, 127, "/dev/vkconsole%d_%u", getpid(), tic);

    int pid = fork();
    if (pid == 0) {
        _shell_pid = getppid();
        if (run(dev) != 0)
            exit(-1);
    }

    /* Wait for the child to publish the console device, but give up as soon
     * as the child is gone, otherwise a failed window open hangs us forever. */
    uint32_t child_uuid = proc_get_uuid(pid);
    while (set_stdio(dev) != 0) {
        if (child_uuid == 0 || proc_get_uuid(pid) != child_uuid)
            exit(-1);
        usleep(10000);
    }
    proc_exec("/bin/shell");
    ewok_waitpid(pid);
    return 0;
}