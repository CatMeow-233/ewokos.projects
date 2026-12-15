/*
 * vktuner.cpp - the Vulkan twin of projects/3dapps/opengl/tuner.
 *
 * Shadertoy cs2GWD, "20221105_inercia intended one" by 0b5vr.  The Image pass
 * (res/image.glsl) is byte-for-byte the OpenGL tuner's copy -- shaders/gen_spirv.sh
 * verifies its SHA-256 against the same digest the OpenGL app's tools/shader.py
 * asserts -- and it runs here as the SPIR-V fragment shader of an EwokOS Vulkan
 * graphics pipeline.  The point of the app is a head-to-head Vulkan-vs-OpenGL
 * measurement, so everything the two apps can share IS shared:
 *
 *   - the shader each route runs.  The OpenGL tuner hands its GPU route
 *     tools/shader.py optimize(res/image.glsl) (tuner_gpu_fs_glsl) and keeps
 *     the unmodified source for the CPU interpreter (tuner_reference_fs_glsl).
 *     gen_spirv.sh imports that same optimize() to build kTunerFs, the default
 *     module here, and keeps the unmodified source as kTunerFsRef, which argv
 *     "cpuraster" selects together with the CPU back-end.  Running the
 *     reference on the GPU costs about 1.5x the shader code of the optimized
 *     form on Adreno, so comparing across the two would measure the rewrite,
 *     not the API.
 *   - iResolution / iTime semantics: `time = freeze_time >= 0 ? freeze_time :
 *     (now - start_time) / 1000.0f` with now = kernel_tic_ms(0), NOT an
 *     accumulated per-frame dt, so both apps sample the same wall clock.
 *   - iChannel0: the unavailable musicstream, approved as the silent 512x2
 *     all-zero RGBA8 texture (Shadertoy samples it LINEAR/REPEAT; the EwokOS CPU
 *     device only fetches NEAREST+CLAMP, which is indistinguishable on zeros).
 *   - the raymarch budget: the OpenGL app rewrites the loop-bound literals with
 *     apply_march_budget() (defaults 32 / 30, argv stepsN / shstepsN, clamped
 *     8..256 / 1..64).  SPIR-V is compiled ahead of time, so gen_spirv.sh bakes
 *     the same defaults into kTunerFs and vktuner patches the two OpConstant
 *     literals in a private copy of the module for argv overrides.
 *   - the HUD: the OpenGL tuner's draw_stats() verbatim -- same window title,
 *     position, background alpha, flags, text lines, colours, font file, font
 *     size and access() guard, and the same io.DeltaTime derivation.
 *   - the frame pacing and FPS accounting, and the argv surface.
 *
 * Bit-exactness of the two renderers is not asserted here, it was MEASURED: a
 * host harness ran the OpenGL tuner's real CPU route (the GLES tree-walking
 * interpreter over tuner_reference_fs_glsl) against this app's CPU route (the
 * SPIR-V interpreter over the unmodified source, now kTunerFsRef) pixel by
 * pixel, and reported
 * mismatches=0 max_delta=0 MAE=0.000000/255 across sizes, times and both march
 * budgets.  Two things had to be reconciled to get there: glslang's
 * double-precision constant folding (still corrected by shaders/fold_f32.py, which
 * gen_spirv.sh applies to every regenerated module) and the host libm's
 * acosf(-1.0f) being one ulp below openlibm's.
 *
 * Two things deliberately differ, both outside the rendered image:
 *   - the X window title is "vktuner" (the OpenGL app uses "Tuner") so the two
 *     windows are tellable apart in a side-by-side run; the ImGui HUD window
 *     inside the framebuffer is titled "Tuner" in both, because that IS pixels.
 *   - argv "reference" runs the unmodified source (kTunerFsRef) on whichever
 *     back-end the device picked.  The OpenGL app gates the same knob behind a
 *     TUNER_VALIDATE build.
 *
 * On a HiDPI display the two ImGui backends scale text through different
 * mechanisms -- the GLES2 backend bakes ImFont::LegacySize, the Vulkan backend
 * re-bakes dynamically through style.FontScaleMain -- so glyph rasterisation can
 * differ there even though both target the same pixel size.  At hidpi ratio 1.0
 * both paths are no-ops and the HUD is identical.  That is a property of the two
 * backends, not of this app.
 */
#include <vulkan/vulkan.h>
#include <x/x.h>
#include <x/xwin.h>
#include <x/xcntl.h>
#include <graph/graph.h>
#include <ewoksys/kernel_tic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <unistd.h>

#include "imgui/imgui.h"
#include "imgui/backends/imgui_impl_vulkan.h"

#include "vktuner_spirv.h"

/* the EwokOS surface entry (a WSI extension: resolve via proc addr) */
typedef VkResult (VKAPI_PTR *PFN_vkCreateEwokOSSurfaceVK_t)(
    VkInstance instance, uint32_t width, uint32_t height, VkFormat format,
    void *present_fn, void *user, VkSurfaceKHR *pSurface);

/* EwokOS route query: 1 when this pipeline's draws really execute on the GPU
 * back-end, 0 when they run on the CPU interpreter.  The Vulkan twin of
 * glGpuActiveEWOK(); VkPhysicalDeviceProperties::deviceType cannot answer it,
 * because the GPU back-end declines PER PIPELINE and falls back to the CPU
 * interpreter.  The GPU state is built lazily on a pipeline's first launch, so
 * this must be queried after the first frame has been submitted. */
typedef int32_t (VKAPI_PTR *PFN_vkGetPipelineGpuActiveEWOK_t)(
    VkDevice device, VkPipeline pipeline);

#define AUDIO_W 512          /* the silent iChannel0 stand-in: 512x2 RGBA8 */
#define AUDIO_H 2
#define MAX_SC_IMAGES 4

/* ---- app state ----------------------------------------------------------- */

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    void          *map;
    VkDeviceSize   size;
} hbuf_t;

/* std140 Params UBO (binding 0): vec3 @ 0, float @ 12 -- 16 bytes, no padding */
typedef struct {
    float    resolution[3];
    float    time;
} tuner_ubo_t;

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
    hbuf_t           pos;      /* vec2 cell-grid corners */
    hbuf_t           ubo;      /* tuner_ubo_t, rewritten each frame */
    VkImage          audio;    /* AUDIO_W x AUDIO_H all-zero RGBA8 (static) */
    VkDeviceMemory   audio_mem;
    VkImageView      audio_view;
    VkSampler        sampler;
    VkCommandPool    cpool;
    VkCommandBuffer  cmd;
    VkFence          fence;
    VkSemaphore      acquired;
    int              ready;
} vk_tuner;

static vk_tuner T;
static int g_gpu = 0;
/* The swapchain image the last vkQueuePresentKHR handed over.  on_repaint blits
 * from it, exactly as egl_on_repaint blits the EGL back buffer, so a repaint
 * nobody asked for costs a blit rather than another raymarch. */
static const uint8_t *g_last_px;
static uint32_t g_last_w, g_last_h, g_last_stride;
static int g_last_shm;
static uint32_t pos_nverts;       /* vertices staged in T.pos */
static PFN_vkGetPipelineGpuActiveEWOK_t pfn_pipeline_gpu_active;

/* argv / frame state -- mirrors projects/3dapps/opengl/tuner/tuner.cpp */
static int width = 800, height = 450;
static bool windowed, fpslog, cpu_raster, reference_shader;
static int dump_at, frames, result;
static float freeze_time = -1.0f;
/* Raymarch step budgets (see budget_module).  argv "stepsN"/"shstepsN" override
 * the primary/shadow march fidelity; the defaults are the OpenGL tuner's. */
static int g_steps = 32;     /* primary march iterations (domarch(ro,rd,N)) */
static int g_shsteps = 30;   /* per-light shadow march iterations           */
static uint32_t start_time, fps_time;
static int fps_frames;
static float fps;
static bool imgui_initialized;
static uint32_t imgui_time;

/* frame capture for argv "dumpN" */
static uint8_t *g_dump;      /* RGB8, width*height*3 */
static int g_dump_w, g_dump_h;
static int g_capture;        /* armed: copy the presented pixels into g_dump */
static int g_captured;       /* the present callback actually delivered them */
static int g_closed;         /* loop() closed the window; stop rendering */

/* ---- present ------------------------------------------------------------- */
/* Remember which swapchain image the frame landed in, and -- when this is the
 * dump frame -- copy its raw pixels out for /tmp/vktuner.ppm.  The OpenGL
 * tuner reads its frame back with glReadPixels and writes rows from height-1
 * down to 0, which -- because glReadPixels itself flips -- is a top-down PPM;
 * the swapchain image is already top-down in window coordinates, so rows are
 * written in order here.  Publishing into the window graph is on_repaint's job,
 * exactly as egl_on_repaint does it for the EGL back buffer. */
static void VKAPI_CALL tuner_present(void *user, const void *pixels,
                                     uint32_t width, uint32_t height,
                                     uint32_t stride_bytes, VkFormat format,
                                     int shm_id)
{
    const uint8_t *src = (const uint8_t *)pixels;
    uint32_t x, y;
    (void)user;
    if (!src) return;
    if (format != VK_FORMAT_B8G8R8A8_UNORM) return;

    if (g_capture && g_dump) {
        for (y = 0; y < height && y < (uint32_t)g_dump_h; y++) {
            const uint8_t *row = src + (size_t)y * stride_bytes;
            uint8_t *dst = g_dump + (size_t)y * (size_t)g_dump_w * 3;
            for (x = 0; x < width && x < (uint32_t)g_dump_w; x++) {
                dst[x * 3 + 0] = row[x * 4 + 2];   /* B8G8R8A8 -> RGB */
                dst[x * 3 + 1] = row[x * 4 + 1];
                dst[x * 3 + 2] = row[x * 4 + 0];
            }
        }
        g_captured = 1;
    }

    g_last_px = src;
    g_last_w = width;
    g_last_h = height;
    g_last_stride = stride_bytes;
    g_last_shm = shm_id;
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

/* ---- iChannel0: the silent 512x2 all-zero RGBA8 stand-in ------------------ */
static void destroy_audio(void)
{
    if (T.audio_view) { vkDestroyImageView(T.device, T.audio_view, NULL); T.audio_view = VK_NULL_HANDLE; }
    if (T.audio)      { vkDestroyImage(T.device, T.audio, NULL); T.audio = VK_NULL_HANDLE; }
    if (T.audio_mem)  { vkFreeMemory(T.device, T.audio_mem, NULL); T.audio_mem = VK_NULL_HANDLE; }
}

static int create_audio(void)
{
    VkImageCreateInfo ici;
    VkMemoryRequirements req;
    VkMemoryAllocateInfo mai;
    VkPhysicalDeviceMemoryProperties mem;
    VkImageViewCreateInfo ivci;
    uint32_t mt;
    void *map = NULL;

    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent.width = AUDIO_W;
    ici.extent.height = AUDIO_H;
    ici.extent.depth = 1;
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_LINEAR;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_GENERAL;
    if (vkCreateImage(T.device, &ici, NULL, &T.audio) != VK_SUCCESS) return -1;
    vkGetImageMemoryRequirements(T.device, T.audio, &req);
    vkGetPhysicalDeviceMemoryProperties(T.phys, &mem);
    mt = find_memory_type(&mem, req.memoryTypeBits,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                          VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mt == 0xffffffffu) return -1;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mt;
    if (vkAllocateMemory(T.device, &mai, NULL, &T.audio_mem) != VK_SUCCESS) return -1;
    if (vkBindImageMemory(T.device, T.audio, T.audio_mem, 0) != VK_SUCCESS) return -1;
    if (vkMapMemory(T.device, T.audio_mem, 0, req.size, 0, &map) != VK_SUCCESS) return -1;
    /* Zero the WHOLE allocation, not just AUDIO_W*AUDIO_H*4: a linear-tiling
     * image may be row-padded, and the CPU sampler reads whatever is there. */
    memset(map, 0, (size_t)req.size);
    vkUnmapMemory(T.device, T.audio_mem);

    memset(&ivci, 0, sizeof(ivci));
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = T.audio;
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
    if (vkCreateImageView(T.device, &ivci, NULL, &T.audio_view) != VK_SUCCESS)
        return -1;
    return 0;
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

/* ---- coverage mesh --------------------------------------------------------
 * The GPU geom rasterizer runs ONE 64-lane workgroup per triangle (the
 * cooperative textured shape), so a single fullscreen triangle serialises
 * every pixel of a 2560x1600 panel onto 64 lanes.  Tile the viewport with
 * ~64px cells instead: each cell's two triangles get their own workgroup,
 * restoring GPU-wide parallelism.  The FS reads only gl_FragCoord, so the
 * tessellation is pixel-identical; shared edges are inclusive on both sides
 * (opaque colour, no depth), which can double-shade a boundary pixel but
 * never leaves a seam. */
static int build_pos(uint32_t w, uint32_t h)
{
    uint32_t cx, cy, cs = 64, i, j, n;
    float *v;

    hbuf_destroy(T.device, &T.pos);
    /* ~64px cells; coarsen if the stream would exceed VKCLIENT_MAX_VERTS */
    for (;;) {
        cx = (w + cs - 1) / cs;
        cy = (h + cs - 1) / cs;
        if (cx * cy * 6 <= 20480 || cs >= 4096) break;
        cs *= 2;
    }
    n = cx * cy * 6;
    if (hbuf_create(T.device, T.phys, &T.pos, (VkDeviceSize)n * 2 * sizeof(float),
                    VK_BUFFER_USAGE_VERTEX_BUFFER_BIT) != 0)
        return -1;
    v = (float *)T.pos.map;
    for (j = 0; j < cy; j++) {
        float y0 = -1.0f + 2.0f * (float)j / (float)cy;
        float y1 = -1.0f + 2.0f * (float)(j + 1) / (float)cy;
        for (i = 0; i < cx; i++) {
            float x0 = -1.0f + 2.0f * (float)i / (float)cx;
            float x1 = -1.0f + 2.0f * (float)(i + 1) / (float)cx;
            *v++ = x0; *v++ = y0;  *v++ = x1; *v++ = y0;  *v++ = x0; *v++ = y1;
            *v++ = x1; *v++ = y0;  *v++ = x1; *v++ = y1;  *v++ = x0; *v++ = y1;
        }
    }
    pos_nverts = n;
    return 0;
}

static void recreate_swapchain(uint32_t w, uint32_t h)
{
    if (!T.ready || w == 0 || h == 0) return;
    if (w == T.width && h == T.height) return;

    vkDeviceWaitIdle(T.device);
    destroy_sc_objects();

    T.width = w; T.height = h;
    if (create_swapchain() != 0 || create_swapchain_views_fbs() != 0 ||
        build_pos(w, h) != 0) {
        T.ready = 0;
        printf("vktuner: swapchain recreate failed at %ux%u\n", w, h);
        return;
    }
    /* the audio texture and both descriptor bindings survive a resize untouched */
}

/* ---- raymarch budget ------------------------------------------------------ */
/* The OpenGL tuner patches the two loop-bound literals in the shader source
 * (apply_march_budget).  SPIR-V is compiled ahead of time, so vktuner patches
 * the corresponding OpConstant literals in a private copy of the embedded
 * module instead.  shaders/gen_spirv.sh resolved those ids through the
 * domarch()/shadowmarch() call sites and recorded both the ids and the values
 * glslang compiled, so this never guesses: a literal that no longer matches the
 * recorded value aborts startup rather than silently rendering a wrong budget. */
#define SPIRV_MAGIC       0x07230203u
#define SPIRV_OP_CONSTANT 43u

static uint32_t *budget_module(const uint32_t *src, size_t nwords,
                               uint32_t steps_id, uint32_t steps_from, uint32_t steps_to,
                               uint32_t shsteps_id, uint32_t shsteps_from, uint32_t shsteps_to)
{
    uint32_t *w;
    size_t i;
    int steps_done = 0, shsteps_done = 0;

    if (nwords < 5 || src[0] != SPIRV_MAGIC) return NULL;
    w = (uint32_t *)malloc(nwords * sizeof(uint32_t));
    if (!w) return NULL;
    memcpy(w, src, nwords * sizeof(uint32_t));

    for (i = 5; i < nwords; ) {
        uint32_t op = w[i] & 0xffffu, cnt = w[i] >> 16;
        if (cnt == 0 || i + cnt > nwords) { free(w); return NULL; }
        if (op == SPIRV_OP_CONSTANT && cnt >= 4) {
            uint32_t id = w[i + 2], literal = w[i + 3];
            if (id == steps_id) {
                if (literal != steps_from) { free(w); return NULL; }
                w[i + 3] = steps_to;
                steps_done = 1;
            } else if (id == shsteps_id) {
                if (literal != shsteps_from) { free(w); return NULL; }
                w[i + 3] = shsteps_to;
                shsteps_done = 1;
            }
        }
        i += cnt;
    }
    if (!steps_done || !shsteps_done) { free(w); return NULL; }
    return w;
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
    size_t fs_words;
    uint32_t *patched = NULL;

    memset(&T, 0, sizeof(T));
    T.width = width; T.height = height;

    memset(&app, 0, sizeof(app));
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "vktuner";
    app.apiVersion = VK_API_VERSION_1_3;
    memset(&ici, 0, sizeof(ici));
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if (vkCreateInstance(&ici, NULL, &T.instance) != VK_SUCCESS) {
        printf("vktuner: vkCreateInstance failed\n"); return -1;
    }

    pfnCreateSurface = (PFN_vkCreateEwokOSSurfaceVK_t)(void *)
        vkGetInstanceProcAddr(T.instance, "vkCreateEwokOSSurfaceVK");
    if (!pfnCreateSurface) { printf("vktuner: no EwokOS surface entry\n"); return -1; }
    if (pfnCreateSurface(T.instance, width, height, VK_FORMAT_B8G8R8A8_UNORM,
                         (void *)tuner_present, NULL, &T.surface) != VK_SUCCESS) {
        printf("vktuner: vkCreateEwokOSSurfaceVK failed\n"); return -1;
    }

    if (vkEnumeratePhysicalDevices(T.instance, &nphys, NULL) != VK_SUCCESS || nphys == 0) {
        printf("vktuner: no physical devices\n"); return -1;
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
        printf("vktuner: vkCreateDevice failed\n"); return -1;
    }
    vkGetDeviceQueue(T.device, T.qfi, 0, &T.queue);

    pfn_pipeline_gpu_active = (PFN_vkGetPipelineGpuActiveEWOK_t)(void *)
        vkGetDeviceProcAddr(T.device, "vkGetPipelineGpuActiveEWOK");

    T.format = VK_FORMAT_B8G8R8A8_UNORM;
    {
        uint32_t nfmt = 1;
        if (vkGetPhysicalDeviceSurfaceFormatsKHR(T.phys, T.surface, &nfmt, &sfmt) == VK_SUCCESS
            && nfmt >= 1 && sfmt.format != VK_FORMAT_UNDEFINED)
            T.format = sfmt.format;
    }

    if (create_swapchain() != 0) return -1;
    if (create_audio() != 0) return -1;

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
        printf("vktuner: vkCreateRenderPass failed\n"); return -1;
    }

    if (create_swapchain_views_fbs() != 0) {
        printf("vktuner: swapchain views/framebuffers failed\n"); return -1;
    }

    /* viewport coverage: a ~64px cell grid (one raster workgroup per cell
     * triangle on the GPU path). */
    if (build_pos(width, height) != 0) {
        printf("vktuner: coverage buffer failed\n"); return -1;
    }
    if (hbuf_create(T.device, T.phys, &T.ubo, sizeof(tuner_ubo_t),
                    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT) != 0) {
        printf("vktuner: UBO buffer failed\n"); return -1;
    }
    memset(T.ubo.map, 0, sizeof(tuner_ubo_t));

    /* sampler: NEAREST + CLAMP is all the CPU device implements.  The reference
     * input is the approved all-zero stand-in, so LINEAR/REPEAT and NEAREST/CLAMP
     * both return 0.0 and no emulation is needed (unlike vkfonts' font atlas). */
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
        printf("vktuner: vkCreateSampler failed\n"); return -1;
    }

    /* descriptor set layout: binding 0 = Params UBO, binding 1 = iChannel0 */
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
        printf("vktuner: vkCreateDescriptorSetLayout failed\n"); return -1;
    }

    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &T.dsl;
    if (vkCreatePipelineLayout(T.device, &plci, NULL, &T.pl) != VK_SUCCESS) {
        printf("vktuner: vkCreatePipelineLayout failed\n"); return -1;
    }

    /* fragment shader: the budget-patched copy of the embedded module.  The CPU
     * back-end interprets the unmodified source, exactly as the OpenGL tuner's
     * CPU route does; the GPU back-end gets the optimize()d form. */
    if (reference_shader || cpu_raster) {
        fs_words = sizeof(kTunerFsRef) / sizeof(uint32_t);
        patched = budget_module(kTunerFsRef, fs_words,
                                VKTUNER_REF_STEPS_ID, VKTUNER_REF_STEPS_VAL,
                                (uint32_t)g_steps,
                                VKTUNER_REF_SHSTEPS_ID, VKTUNER_REF_SHSTEPS_VAL,
                                (uint32_t)g_shsteps);
    } else {
        fs_words = sizeof(kTunerFs) / sizeof(uint32_t);
        patched = budget_module(kTunerFs, fs_words,
                                VKTUNER_BUDGET_STEPS_ID, VKTUNER_BUDGET_STEPS_VAL,
                                (uint32_t)g_steps,
                                VKTUNER_BUDGET_SHSTEPS_ID, VKTUNER_BUDGET_SHSTEPS_VAL,
                                (uint32_t)g_shsteps);
    }
    if (!patched) {
        printf("vktuner: raymarch budget patch failed "
               "(steps=%d shsteps=%d; regenerate vktuner_spirv.h)\n",
               g_steps, g_shsteps);
        return -1;
    }

    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sizeof(kTunerVs); smci.pCode = kTunerVs;
    if (vkCreateShaderModule(T.device, &smci, NULL, &vs) != VK_SUCCESS) {
        free(patched);
        printf("vktuner: VS module failed\n"); return -1;
    }
    smci.codeSize = fs_words * sizeof(uint32_t); smci.pCode = patched;
    if (vkCreateShaderModule(T.device, &smci, NULL, &fs) != VK_SUCCESS) {
        free(patched);
        vkDestroyShaderModule(T.device, vs, NULL);
        printf("vktuner: FS module failed\n"); return -1;
    }
    /* the module owns its own copy of the words, so the patch buffer is free */
    free(patched);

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
        vkDestroyShaderModule(T.device, vs, NULL);
        vkDestroyShaderModule(T.device, fs, NULL);
        printf("vktuner: vkCreateGraphicsPipelines failed\n"); return -1;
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
        printf("vktuner: vkCreateDescriptorPool failed\n"); return -1;
    }
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = T.dpool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &T.dsl;
    if (vkAllocateDescriptorSets(T.device, &dsai, &T.dset) != VK_SUCCESS) {
        printf("vktuner: vkAllocateDescriptorSets failed\n"); return -1;
    }

    memset(&bi, 0, sizeof(bi));
    bi.buffer = T.ubo.buf;
    bi.offset = 0;
    bi.range = sizeof(tuner_ubo_t);
    memset(&ii, 0, sizeof(ii));
    ii.sampler = T.sampler;
    ii.imageView = T.audio_view;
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
        printf("vktuner: vkCreateCommandPool failed\n"); return -1;
    }
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = T.cpool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(T.device, &cbai, &T.cmd) != VK_SUCCESS) {
        printf("vktuner: vkAllocateCommandBuffers failed\n"); return -1;
    }
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (vkCreateFence(T.device, &fci, NULL, &T.fence) != VK_SUCCESS) {
        printf("vktuner: vkCreateFence failed\n"); return -1;
    }
    memset(&semci, 0, sizeof(semci));
    semci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    if (vkCreateSemaphore(T.device, &semci, NULL, &T.acquired) != VK_SUCCESS) {
        printf("vktuner: vkCreateSemaphore failed\n"); return -1;
    }

    T.ready = 1;
    return 0;
}

/* ---- frame --------------------------------------------------------------- */
static int render_frame(uint32_t idx, float time, int hud)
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
    tuner_ubo_t *u = (tuner_ubo_t *)T.ubo.map;

    u->resolution[0] = (float)T.width;
    u->resolution[1] = (float)T.height;
    u->resolution[2] = 1.0f;
    u->time = time;

    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if (vkBeginCommandBuffer(T.cmd, &bi) != VK_SUCCESS) return -1;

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
    vkCmdDraw(T.cmd, pos_nverts, 1, 0, 0);

    /* argv "dumpN" keeps reference-validation captures free of the stats
     * overlay, exactly like the OpenGL tuner. */
    if (hud) ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), T.cmd);

    vkCmdEndRenderPass(T.cmd);
    if (vkEndCommandBuffer(T.cmd) != VK_SUCCESS) return -1;

    vkResetFences(T.device, 1, &T.fence);
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &T.cmd;
    if (vkQueueSubmit(T.queue, 1, &si, T.fence) != VK_SUCCESS) return -1;
    vkWaitForFences(T.device, 1, &T.fence, VK_TRUE, 2000000000ull);

    memset(&pi, 0, sizeof(pi));
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.swapchainCount = 1;
    pi.pSwapchains = &T.swapchain;
    pi.pImageIndices = &idx;
    pi.pResults = &res;
    vkQueuePresentKHR(T.queue, &pi);
    return 0;
}

/* ---- input --------------------------------------------------------------- */
/* Dear ImGui input state, latched by on_event */
static int  mouse_x = 0, mouse_y = 0;
static bool mouse_buttons[3] = { false, false, false };
/* overlay visibility: a clean tap outside the HUD window toggles it */
static bool g_show_ui = true;
/* deferred quit: the Exit button sets this flag; loop() performs the close
 * in main-loop context, never inside the HUD draw. */
static bool g_quit = false;

/* Interaction mirrors vkmatrix: ESC quits immediately, a clean tap outside
 * the HUD toggles it, and the HUD's Exit button quits via g_quit. */
static void on_event(xwin_t *xwin, xevent_t *ev)
{
    ImGuiIO& io = ImGui::GetIO();

    if (ev->type == XEVT_IM) {
        if (ev->value.im.value == 27 && ev->state == XIM_STATE_PRESS) {
            xwin_close(xwin);
            return;
        }
    }
    else if (ev->type == XEVT_MOUSE) {
        gpos_t pos = xwin_get_inside_pos(xwin, ev->value.mouse.x, ev->value.mouse.y);
        int32_t state  = ev->state;
        int32_t button = ev->value.mouse.button;
        bool down = (state == MOUSE_STATE_DOWN || state == MOUSE_STATE_DRAG);

        mouse_x = pos.x;
        mouse_y = pos.y;
        if (button == MOUSE_BUTTON_LEFT) {
            mouse_buttons[0] = down;
            /* a clean tap (CLICK, not a drag) outside the HUD toggles the
             * overlay; when hidden, WantCaptureMouse is false everywhere so
             * the next tap brings it back */
            if (state == MOUSE_STATE_CLICK && !io.WantCaptureMouse)
                g_show_ui = !g_show_ui;
        }
        else if (button == MOUSE_BUTTON_RIGHT)
            mouse_buttons[1] = down;
        else if (button == MOUSE_BUTTON_MID)
            mouse_buttons[2] = down;
    }
}

/* ---- Dear ImGui overlay -------------------------------------------------- */
static void imgui_check_vk(VkResult err)
{
    if (err != VK_SUCCESS)
        printf("vktuner: imgui vulkan error %d\n", (int)err);
}

static bool init_imgui()
{
    ImGui_ImplVulkan_InitInfo init_info;
    IMGUI_CHECKVERSION();
    if (!ImGui::CreateContext()) return false;
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = NULL;
    io.DisplaySize = ImVec2((float)T.width, (float)T.height);
    ImGui::StyleColorsDark();

    memset(&init_info, 0, sizeof(init_info));
    init_info.ApiVersion         = VK_API_VERSION_1_3;
    init_info.Instance           = T.instance;
    init_info.PhysicalDevice     = T.phys;
    init_info.Device             = T.device;
    init_info.QueueFamily        = T.qfi;
    init_info.Queue              = T.queue;
    init_info.DescriptorPoolSize = IMGUI_IMPL_VULKAN_MINIMUM_IMAGE_SAMPLER_POOL_SIZE;
    init_info.MinImageCount      = 2;
    init_info.ImageCount         = (T.sc_count >= 2) ? T.sc_count : 2;
    init_info.CheckVkResultFn    = imgui_check_vk;
    init_info.PipelineInfoMain.RenderPass = T.rp;
    init_info.PipelineInfoMain.Subpass    = 0;
    if (!ImGui_ImplVulkan_Init(&init_info)) {
        ImGui::DestroyContext();
        return false;
    }
    imgui_initialized = true;
    /* Same font, same size, same access() guard as the OpenGL tuner.  The
     * Vulkan backend honours a dynamic font atlas, so registering the font
     * after Init (the OpenGL tuner's order) still bakes it. */
    const char *font = "/usr/system/fonts/system.ttf";
    if (access(font, R_OK) == 0) io.Fonts->AddFontFromFileTTF(font, 16.0f);
    imgui_time = kernel_tic_ms(0);
    return true;
}

/* The OpenGL tuner's draw_stats(), verbatim: the ImGui frame is built here and
 * recorded into the command buffer by render_frame(). */
static void draw_stats(int gpu)
{
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2((float)T.width, (float)T.height);
    uint32_t now = kernel_tic_ms(0);
    uint32_t elapsed = now - imgui_time;
    io.DeltaTime = elapsed ? elapsed / 1000.0f : 0.001f;
    imgui_time = now;
    /* ImGui >= 1.87 ignores the legacy io.MousePos / io.MouseDown[] fields;
     * the backend must queue events, otherwise no widget is ever clickable
     * and io.WantCaptureMouse stays false. */
    io.AddMousePosEvent((float)mouse_x, (float)mouse_y);
    io.AddMouseButtonEvent(0, mouse_buttons[0]);
    io.AddMouseButtonEvent(1, mouse_buttons[1]);
    io.AddMouseButtonEvent(2, mouse_buttons[2]);
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    if (g_show_ui) {
        ImGui::SetNextWindowPos(ImVec2(8.0f, 8.0f), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowBgAlpha(0.55f);
        ImGui::Begin("Tuner", NULL,
                     ImGuiWindowFlags_NoCollapse | ImGuiWindowFlags_AlwaysAutoResize);
        ImGui::Text("FPS: %.2f", fps);
        ImGui::TextColored(gpu ? ImVec4(0.40f, 1.00f, 0.55f, 1.0f)
                               : ImVec4(1.00f, 0.70f, 0.30f, 1.0f),
                           "Renderer: %s", gpu ? "GPU" : "CPU");
        if (ImGui::Button("Exit"))
            g_quit = true;   /* closed by loop(), not here */
        ImGui::SameLine();
        ImGui::TextUnformatted("(click outside to hide)");
        ImGui::End();
    }
    ImGui::Render();
}

/* ---- frame dump ---------------------------------------------------------- */
static bool dump_frame()
{
    FILE *file;
    bool ok;

    if (!g_dump || !g_captured) {
        fprintf(stderr, "vktuner: frame dump failed\n");
        return false;
    }
    file = fopen("/tmp/vktuner.ppm", "wb");
    if (!file) {
        fprintf(stderr, "vktuner: frame dump failed\n");
        return false;
    }
    ok = fprintf(file, "P6\n%d %d\n255\n", g_dump_w, g_dump_h) > 0;
    if (ok) ok = fwrite(g_dump, 3, (size_t)g_dump_w * (size_t)g_dump_h, file)
                 == (size_t)g_dump_w * (size_t)g_dump_h;
    if (fclose(file) != 0) ok = false;
    if (ok) printf("vktuner: dumped %dx%d to /tmp/vktuner.ppm\n", g_dump_w, g_dump_h);
    else fprintf(stderr, "vktuner: frame dump failed\n");
    return ok;
}

/* ---- repaint ------------------------------------------------------------- */
/* One HUD-less frame before the window becomes visible.  The OpenGL tuner can
 * query glGpuActiveEWOK() BETWEEN its scene draw and its HUD, so its overlay
 * always names the route that drew the frame it is drawn on top of.  Vulkan
 * records the scene and the HUD into ONE command buffer, so the route has to be
 * read before recording -- which would leave a GPU build's very first HUD frame
 * claiming "CPU", because the GPU back-end builds a pipeline's state lazily on
 * its first launch.  Warming up here makes the first visible frame's HUD
 * truthful. */
static void warmup_frame(void)
{
    uint32_t idx = 0;
    if (!T.ready) return;
    if (vkAcquireNextImageKHR(T.device, T.swapchain, UINT64_MAX, T.acquired,
                              VK_NULL_HANDLE, &idx) != VK_SUCCESS)
        return;
    if (idx >= T.sc_count) idx = 0;
    if (render_frame(idx, 0.0f, 0) != 0) return;
    g_gpu = (pfn_pipeline_gpu_active &&
             pfn_pipeline_gpu_active(T.device, T.pipeline)) ? 1 : 0;
}

/* Present gate, mirroring egl_surface_t::frame_ready.  xwin_event_handle turns
 * every server-pushed XEVT_WIN_REPAINT into an xwin_repaint, and egl_on_repaint
 * answers one of those by returning immediately while frame_ready is 0 -- so the
 * OpenGL tuner pays nothing for a repaint nobody asked for.  Without the same
 * gate vktuner would raymarch a whole scene per server repaint and so draw more
 * frames per second than its twin, rigging the very comparison it exists for. */
static volatile int g_frame_ready;

/* on_repaint only publishes; the scene is rendered once per loop() iteration, the
 * same split the OpenGL twin gets from eglSwapBuffers/egl_on_repaint.  The
 * swapchain image is the back buffer, so this is a plain blit: B8G8R8A8 bytes read
 * back as 0xAARRGGBB little-endian, which is exactly graph_t's layout, so no
 * channel fix-up happens here (tuner_present reorders only for the PPM dump). */
static void on_repaint(xwin_t *xwin, graph_t *g)
{
    graph_t src;

    if (!T.ready) return;

    /* The paint destination is the authoritative drawable size, so the swapchain
     * is rebuilt here rather than from an on_resize hook.  Ahead of the gate on
     * purpose: a rebuild costs no scene render, so a server repaint that carries a
     * new size still resizes without publishing a stale picture. */
    if (g != NULL && g->w > 0 && g->h > 0 &&
        ((uint32_t)g->w != T.width || (uint32_t)g->h != T.height)) {
        recreate_swapchain((uint32_t)g->w, (uint32_t)g->h);
        g_last_px = NULL;      /* the image that pointer named has been destroyed */
        return;
    }

    if (!g_frame_ready) return;
    if (g == NULL || g->buffer == NULL || g_last_px == NULL) return;

    /* graph_blt walks the source in src->w-sized rows, so it is only usable when
     * the image pitch is exactly width*4.  A shm-backed image then lets it take
     * the g2d copy, the route egl_on_repaint picks for its own back buffer. */
    if (g_last_stride == g_last_w * 4u) {
        graph_init(&src, (const uint32_t *)g_last_px,
                   (int32_t)g_last_w, (int32_t)g_last_h);
        src.shm_id = g_last_shm;
        /* Mirror egl_on_repaint: a 1:1 frame is already complete, so publish it
         * straight into the fps_async handoff buffer (ws_g2) and skip the second
         * full-window ws_g->ws_g2 flip copy that otherwise stacks another GPU blit
         * on the ring each frame. xwin_present_direct returns 0 (falls back to the
         * ws_g blit below) when fps_async is off or the compositor owns ws_g2. */
        if (g_last_w == (uint32_t)g->w && g_last_h == (uint32_t)g->h &&
            xwin_present_direct(xwin, &src))
            return;
        graph_blt(&src, 0, 0, (int32_t)g_last_w, (int32_t)g_last_h,
                  g, 0, 0, g->w, g->h);
        return;
    }
    {
        uint32_t cw = g_last_w < (uint32_t)g->w ? g_last_w : (uint32_t)g->w;
        uint32_t ch = g_last_h < (uint32_t)g->h ? g_last_h : (uint32_t)g->h;
        uint32_t y;
        for (y = 0; y < ch; y++) {
            uint32_t *dst = g->buffer + (size_t)y * (size_t)g->w;
            memcpy(dst, g_last_px + (size_t)y * g_last_stride, (size_t)cw * 4u);
        }
    }
}

static void loop(void *p)
{
    xwin_t *xwin = (xwin_t *)p;
    uint32_t idx = 0;
    uint32_t now;
    float time;
    bool dump_frame_now;

    if (g_closed || !T.ready) return;
    /* deferred Exit-button close: safe here (main-loop context, no paint lock) */
    if (g_quit) {
        xwin_close(xwin);
        return;
    }
    if (vkAcquireNextImageKHR(T.device, T.swapchain, UINT64_MAX, T.acquired,
                              VK_NULL_HANDLE, &idx) != VK_SUCCESS)
        return;
    if (idx >= T.sc_count) idx = 0;

    /* The OpenGL tuner advances `frames` between the scene draw and the HUD, so
     * the frame that reaches dump_at is the one WITHOUT the overlay. */
    dump_frame_now = (dump_at != 0 && frames + 1 == dump_at);
    if (dump_frame_now) {
        g_dump_w = (int)T.width;
        g_dump_h = (int)T.height;
        g_dump = (uint8_t *)calloc((size_t)g_dump_w * (size_t)g_dump_h, 3);
        g_captured = 0;
        g_capture = 1;
    }

    now = kernel_tic_ms(0);
    time = freeze_time >= 0 ? freeze_time : (now - start_time) / 1000.0f;

    /* The dump frame never reaches the overlay in the OpenGL tuner (it returns
     * before draw_stats), so do not build an ImGui frame for it either. */
    if (!dump_frame_now) draw_stats(g_gpu);
    if (render_frame(idx, time, !dump_frame_now) != 0) {
        fprintf(stderr, "vktuner: draw failed\n");
        result = 1;
        g_capture = 0;
        free(g_dump);
        g_dump = NULL;
        g_closed = 1;
        xwin_close(xwin);
        return;
    }
    g_capture = 0;

    /* Query the route while this frame's pipeline state is live: the GPU
     * back-end builds its state lazily on a pipeline's first launch. */
    g_gpu = (pfn_pipeline_gpu_active &&
             pfn_pipeline_gpu_active(T.device, T.pipeline)) ? 1 : 0;
    if (!frames) printf("vktuner: %dx%d native, renderer=%s, audio=silent reference\n",
                        (int)T.width, (int)T.height, g_gpu ? "GPU" : "CPU");
    ++frames;
    if (dump_frame_now) {
        /* The OpenGL twin returns before eglSwapBuffers here, so the dump frame
         * is never published either. */
        result = dump_frame() ? 0 : 1;
        free(g_dump);
        g_dump = NULL;
        g_closed = 1;
        xwin_close(xwin);
        return;
    }

    ++fps_frames;
    now = kernel_tic_ms(0);
    {
        uint32_t elapsed = now - fps_time;
        if (elapsed >= 1000) {
            fps = fps_frames * 1000.0f / elapsed;
            if (fpslog) printf("vktuner: fps=%.2f renderer=%s\n", fps, g_gpu ? "GPU" : "CPU");
            fps_time = now; fps_frames = 0;
        }
    }

    /* Publish, exactly as eglSwapBuffers does: raise the gate around the repaint
     * so only this iteration's frame reaches the window. */
    g_frame_ready = 1;
    xwin_repaint(xwin);
    g_frame_ready = 0;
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
    destroy_audio();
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

static bool positive_option(const char *arg, const char *prefix, int *value)
{
    size_t length = strlen(prefix);
    if (strncmp(arg, prefix, length)) return false;
    char *end;
    long n = strtol(arg + length, &end, 10);
    if (end == arg + length || *end || n <= 0 || n > 1000000) return false;
    *value = (int)n;
    return true;
}

int main(int argc, char **argv)
{
    x_t x;
    xwin_t *window;

    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "fpslog")) fpslog = true;
        else if (!strcmp(argv[i], "reference")) reference_shader = true;
        else if (positive_option(argv[i], "shsteps", &g_shsteps)) {}
        else if (positive_option(argv[i], "steps", &g_steps)) {}
        else if (!strcmp(argv[i], "cpuraster")) cpu_raster = true;
        else if (positive_option(argv[i], "dump", &dump_at)) {}
        else if (!strncmp(argv[i], "window", 6)) {
            char *middle, *end;
            long w = strtol(argv[i] + 6, &middle, 10);
            if (middle == argv[i] + 6 || *middle != 'x') return 1;
            long h = strtol(middle + 1, &end, 10);
            if (end == middle + 1 || *end || w <= 0 || h <= 0 || w > 8192 || h > 8192) return 1;
            windowed = true; width = (int)w; height = (int)h;
        } else if (!strncmp(argv[i], "freeze", 6)) {
            char *end;
            double time = strtod(argv[i] + 6, &end);
            if (end == argv[i] + 6 || *end || !isfinite(time) || time < 0 || time > 1e9) return 1;
            freeze_time = (float)time;
        } else {
            fprintf(stderr, "Usage: vktuner [window320x180] [freeze0] [dump1] [fpslog] "
                            "[steps32] [shsteps30] [cpuraster] [reference]\n");
            return 1;
        }
    }
    if (g_steps < 8) g_steps = 8; else if (g_steps > 256) g_steps = 256;
    if (g_shsteps < 1) g_shsteps = 1; else if (g_shsteps > 64) g_shsteps = 64;

    /* Optional CPU-overhead A/B lever (argv "cpuraster", OFF by default).  The
     * OpenGL tuner's version declines only the ImGui mesh/texcol raster
     * dispatches while gpu_try_fullscreen keeps the raymarch on the GPU; the
     * Vulkan device fixes its back-end per DEVICE at vkCreateDevice, so the only
     * faithful equivalent here is forcing the whole device onto the CPU
     * interpreter.  Must be set before init_vulkan(). */
    if (cpu_raster) setenv("EWOK_VULKAN_CPU", "1", 1);

    x_init(&x, NULL);
    x.on_loop = loop;
    window = xwin_open(&x, -1, 32, 32, width, height, "vktuner", XWIN_STYLE_NORMAL);
    if (!window) return 1;
    window->on_event = on_event;
    window->on_repaint = on_repaint;
    xwin_set_alpha(window, false);
    if (!windowed) xwin_fullscreen(window);
    if (init_vulkan((uint32_t)width, (uint32_t)height) != 0 || !init_imgui()) {
        fprintf(stderr, "vktuner: initialization failed\n");
        if (imgui_initialized) {
            ImGui_ImplVulkan_Shutdown();
            ImGui::DestroyContext();
            imgui_initialized = false;
        }
        cleanup_vulkan();
        xwin_destroy(window);
        return 1;
    }
    start_time = fps_time = kernel_tic_ms(0);
    warmup_frame();
    xwin_set_visible(window, true);
    x_run(&x, window);
    /* loop() closes the window itself (xwin_close takes painting_lock, which
     * xwin_repaint holds across on_repaint -- on_loop runs outside it).  This
     * second call is a no-op: xwin_close returns early once fd <= 0. */
    xwin_close(window);

    ImGui_ImplVulkan_Shutdown();
    ImGui::DestroyContext();
    imgui_initialized = false;

    xwin_destroy(window);
    cleanup_vulkan();
    return result;
}
