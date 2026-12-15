/*
 * cl_image.c - 2D/3D image objects (CPU raster layout) and clGetImageInfo.
 * Images share struct _cl_mem with buffers; this file owns creation (the
 * deprecated clCreateImage2D/3D plus the 1.2 clCreateImage) and the pixel
 * geometry (element size, row/slice pitch) that the enqueue image paths and the
 * CPU image builtins rely on.
 */
#include "internal.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Keep the original storage widths for the legacy RGB and x orders. */
static const struct image_order {
    cl_channel_order order;
    unsigned char count;
    unsigned char rgba[4];
} image_orders[] = {
    { CL_R,         1, { 0 } },
    { CL_A,         1, { 3 } },
    { CL_RG,        2, { 0, 1 } },
    { CL_RA,        2, { 0, 3 } },
    { CL_RGBA,      4, { 0, 1, 2, 3 } },
    { CL_BGRA,      4, { 2, 1, 0, 3 } },
    { CL_INTENSITY, 1, { 0 } },
    { CL_LUMINANCE, 1, { 0 } },
    { CL_ARGB,      4, { 3, 0, 1, 2 } },
    { CL_Rx,        1, { 0 } },
    { CL_RGx,       2, { 0, 1 } },
    { CL_RGB,       3, { 0, 1, 2 } },
    { CL_RGBx,      3, { 0, 1, 2 } },
};

enum channel_encoding {
    CHANNEL_UNORM, CHANNEL_SNORM, CHANNEL_SIGNED, CHANNEL_UNSIGNED,
    CHANNEL_HALF, CHANNEL_FLOAT
};

static const struct image_channel_type {
    cl_channel_type type;
    unsigned char bytes;
    enum channel_encoding encoding;
} image_types[] = {
    { CL_SNORM_INT8,    1, CHANNEL_SNORM },
    { CL_UNORM_INT8,    1, CHANNEL_UNORM },
    { CL_SIGNED_INT8,   1, CHANNEL_SIGNED },
    { CL_UNSIGNED_INT8, 1, CHANNEL_UNSIGNED },
    { CL_SIGNED_INT16,   2, CHANNEL_SIGNED },
    { CL_UNSIGNED_INT16, 2, CHANNEL_UNSIGNED },
    { CL_SIGNED_INT32,   4, CHANNEL_SIGNED },
    { CL_UNSIGNED_INT32, 4, CHANNEL_UNSIGNED },
    { CL_HALF_FLOAT,     2, CHANNEL_HALF },
    { CL_FLOAT,          4, CHANNEL_FLOAT },
    { CL_SNORM_INT16,    2, CHANNEL_SNORM },
    { CL_UNORM_INT16,    2, CHANNEL_UNORM },
    { CL_UNORM_INT24,    3, CHANNEL_UNORM },
};

static const struct image_order *find_order(cl_channel_order order)
{
    size_t i;
    for (i = 0; i < sizeof(image_orders) / sizeof(image_orders[0]); i++)
        if (image_orders[i].order == order)
            return &image_orders[i];
    return NULL;
}

static const struct image_channel_type *find_type(cl_channel_type type)
{
    size_t i;
    for (i = 0; i < sizeof(image_types) / sizeof(image_types[0]); i++)
        if (image_types[i].type == type)
            return &image_types[i];
    return NULL;
}

/* Advertise OpenCL 1.2 formats with a standard layout. Creation also accepts
 * legacy combinations so existing images keep their pixel size and pitch. */
static int advertised_format(cl_channel_order order, const struct image_channel_type *type)
{
    if (type->type == CL_UNORM_INT24)
        return 0;
    switch (order) {
    case CL_R: case CL_A: case CL_RG: case CL_RA: case CL_RGBA:
        return 1;
    case CL_BGRA: case CL_ARGB:
        return type->bytes == 1;
    case CL_INTENSITY: case CL_LUMINANCE:
        return type->encoding != CHANNEL_SIGNED && type->encoding != CHANNEL_UNSIGNED;
    default:
        return 0;
    }
}

cl_int clGetSupportedImageFormats(cl_context context, cl_mem_flags flags,
                                  cl_mem_object_type image_type, cl_uint num_entries,
                                  cl_image_format *image_formats, cl_uint *num_image_formats)
{
    cl_uint count = 0;
    size_t o, t;
    (void)flags;
    if (!context)
        return CL_INVALID_CONTEXT;
    /* clCreateImage supports standalone 1D, 2D and 3D images. */
    if (image_type == CL_MEM_OBJECT_IMAGE1D_BUFFER ||
        image_type == CL_MEM_OBJECT_IMAGE1D_ARRAY ||
        image_type == CL_MEM_OBJECT_IMAGE2D_ARRAY) {
        if (num_image_formats)
            *num_image_formats = 0;
        return CL_SUCCESS;
    }
    for (o = 0; o < sizeof(image_orders) / sizeof(image_orders[0]); o++) {
        for (t = 0; t < sizeof(image_types) / sizeof(image_types[0]); t++) {
            if (!advertised_format(image_orders[o].order, &image_types[t]))
                continue;
            if (image_formats && count < num_entries) {
                image_formats[count].image_channel_order = image_orders[o].order;
                image_formats[count].image_channel_data_type = image_types[t].type;
            }
            count++;
        }
    }
    if (num_image_formats)
        *num_image_formats = count;
    return CL_SUCCESS;
}

static cl_int round_to_even(double value)
{
    cl_int whole = (cl_int)value;
    double fraction = value - whole;
    if (fraction > 0.5 || (fraction == 0.5 && whole % 2 != 0))
        whole++;
    return whole;
}

static cl_int quantize_normalized(cl_float value, cl_float minimum, cl_int max)
{
    double scaled;
    cl_int rounded;
    if (value != value) /* NaN converts to zero in saturated conversion. */
        return 0;
    if (value <= minimum)
        return minimum < 0.0f ? -max : 0;
    if (value >= 1.0f)
        return max;

    scaled = (double)(value < 0.0f ? -value : value) * max;
    /* Round the standard 8/16-bit scale to binary32 precision before
     * quantizing. Keep the exact product for the legacy 24-bit layout. */
    if (max <= UINT16_MAX) {
        int exponent;
        double significand = frexp(scaled, &exponent);
        scaled = ldexp(round_to_even(significand * 0x1p24), exponent - 24);
    }
    rounded = round_to_even(scaled);
    return value < 0.0f ? -rounded : rounded;
}

/* Encode IEEE binary16 with round-to-nearest-even, including subnormals. */
static cl_half encode_half(cl_float value)
{
    cl_uint bits, sign, mantissa, base, shift, bias;
    int exponent;
    memcpy(&bits, &value, sizeof(bits));
    sign = (bits >> 16) & 0x8000u;
    exponent = (int)((bits >> 23) & 0xffu) - 127;
    mantissa = bits & 0x7fffffu;
    if (exponent == 128)
        return (cl_half)(sign | (mantissa ? 0x7e00u : 0x7c00u));
    if (exponent > 15)
        return (cl_half)(sign | 0x7c00u);
    if (exponent < -25)
        return (cl_half)sign;

    if (exponent < -14) {
        base = 0;
        mantissa |= 0x800000u; /* Move the implicit leading one into the fraction. */
        shift = (cl_uint)(-exponent - 1);
    } else {
        base = (cl_uint)(exponent + 15) << 10;
        shift = 13;
    }
    bias = (1u << (shift - 1)) - 1 + ((mantissa >> shift) & 1u);
    return (cl_half)(sign | (base + ((mantissa + bias) >> shift)));
}

union fill_color {
    cl_float f[4];
    cl_int i[4];
    cl_uint u[4];
};

static cl_uint encode_channel(const struct image_channel_type *type,
                              const union fill_color *color, unsigned int channel)
{
    unsigned int width = 8u * type->bytes;
    switch (type->encoding) {
    case CHANNEL_UNORM:
        return (cl_uint)quantize_normalized(color->f[channel], 0.0f, (1u << width) - 1);
    case CHANNEL_SNORM:
        return (cl_uint)quantize_normalized(color->f[channel], -1.0f, (1u << (width - 1)) - 1);
    case CHANNEL_SIGNED: {
        cl_int max = (cl_int)((1u << (width - 1)) - 1);
        cl_int min = -max - 1;
        cl_int value = color->i[channel];
        if (value < min) return (cl_uint)min;
        if (value > max) return (cl_uint)max;
        return (cl_uint)value;
    }
    case CHANNEL_UNSIGNED: {
        cl_uint max = UINT32_MAX >> (32 - width);
        return color->u[channel] > max ? max : color->u[channel];
    }
    case CHANNEL_HALF:
        return encode_half(color->f[channel]);
    case CHANNEL_FLOAT:
        /* Keep the representation intact, including the sign bit of zero. */
        return color->u[channel];
    }
    return 0;
}

static void store_channel(unsigned char *out, unsigned int bytes, cl_uint bits)
{
    switch (bytes) {
    case 1:
        out[0] = (unsigned char)bits;
        break;
    case 2: {
        cl_ushort value = (cl_ushort)bits;
        memcpy(out, &value, sizeof(value));
        break;
    }
    case 3: /* Legacy UNORM24 has three little-endian bytes per channel. */
        out[0] = (unsigned char)bits;
        out[1] = (unsigned char)(bits >> 8);
        out[2] = (unsigned char)(bits >> 16);
        break;
    case 4:
        memcpy(out, &bits, sizeof(bits));
        break;
    }
}

void cl_image_encode_pixel(const cl_image_format *format, const void *fill_color,
                           unsigned char *pixel)
{
    const struct image_order *order = find_order(format->image_channel_order);
    const struct image_channel_type *type = find_type(format->image_channel_data_type);
    union fill_color color;
    unsigned int c;

    /* Read the four components once. The caller need not provide vector alignment. */
    memcpy(&color, fill_color, sizeof(color));
    for (c = 0; c < order->count; c++)
        store_channel(pixel + c * type->bytes, type->bytes,
                      encode_channel(type, &color, order->rgba[c]));
}

static cl_mem image_create(cl_context context, cl_mem_flags flags,
                           const cl_image_format *fmt, cl_mem_object_type type,
                           size_t width, size_t height, size_t depth,
                           size_t row_pitch, size_t slice_pitch,
                           void *host_ptr, cl_int *errcode_ret)
{
    struct _cl_mem *m;
    const struct image_order *order;
    const struct image_channel_type *channel;
    size_t elem;
    cl_int err = CL_SUCCESS;
    size_t rp, sp, size;

    if (!context) { err = CL_INVALID_CONTEXT; goto done; }
    if (!fmt) { err = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR; goto done; }
    order = find_order(fmt->image_channel_order);
    channel = find_type(fmt->image_channel_data_type);
    if (!order || !channel) { err = CL_INVALID_IMAGE_FORMAT_DESCRIPTOR; goto done; }
    if (width == 0) { err = CL_INVALID_IMAGE_SIZE; goto done; }
    if (type != CL_MEM_OBJECT_IMAGE1D && height == 0) { err = CL_INVALID_IMAGE_SIZE; goto done; }
    if (type == CL_MEM_OBJECT_IMAGE3D && depth == 0) { err = CL_INVALID_IMAGE_SIZE; goto done; }

    elem = order->count * channel->bytes;

    rp = row_pitch ? row_pitch : width * elem;
    if (row_pitch && rp < width * elem) { err = CL_INVALID_VALUE; goto done; }
    if (height <= 1)
        sp = slice_pitch ? slice_pitch : rp;
    else
        sp = slice_pitch ? slice_pitch : rp * height;

    if (height <= 1) size = rp;
    else if (depth <= 1) size = rp * height;
    else size = sp * depth;

    m = (struct _cl_mem *)calloc(1, sizeof(*m));
    if (!m) { err = CL_OUT_OF_HOST_MEMORY; goto done; }
    m->refcount = 1;
    m->type = type;
    m->flags = flags ? (flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY)) : CL_MEM_READ_WRITE;
    if ((m->flags & (CL_MEM_READ_WRITE | CL_MEM_WRITE_ONLY | CL_MEM_READ_ONLY)) == 0)
        m->flags = CL_MEM_READ_WRITE;
    m->context = context;
    m->size = size;
    m->format = *fmt;
    m->width = width;
    m->height = height ? height : 1;
    m->depth = depth ? depth : 1;
    m->row_pitch = rp;
    m->slice_pitch = sp;
    m->elem_size = elem;

    if (flags & CL_MEM_USE_HOST_PTR) {
        m->host_ptr = host_ptr;
        m->owns_ptr = 0;
    } else {
        m->host_ptr = calloc(1, size);
        if (!m->host_ptr) { free(m); err = CL_MEM_OBJECT_ALLOCATION_FAILURE; goto done; }
        m->owns_ptr = 1;
        if ((flags & CL_MEM_COPY_HOST_PTR) && host_ptr)
            memcpy(m->host_ptr, host_ptr, size);
    }
    clRetainContext(context);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return (cl_mem)m;

done:
    if (errcode_ret) *errcode_ret = err;
    return NULL;
}

cl_mem clCreateImage(cl_context context, cl_mem_flags flags,
                     const cl_image_format *image_format, const cl_image_desc *image_desc,
                     void *host_ptr, cl_int *errcode_ret)
{
    if (!image_desc) { if (errcode_ret) *errcode_ret = CL_INVALID_VALUE; return NULL; }
    switch (image_desc->image_type) {
    case CL_MEM_OBJECT_IMAGE1D:
    case CL_MEM_OBJECT_IMAGE1D_BUFFER:
        return image_create(context, flags, image_format, image_desc->image_type,
                            image_desc->image_width, 0, 0,
                            image_desc->image_row_pitch, 0, host_ptr, errcode_ret);
    case CL_MEM_OBJECT_IMAGE2D:
        return image_create(context, flags, image_format, CL_MEM_OBJECT_IMAGE2D,
                            image_desc->image_width, image_desc->image_height, 0,
                            image_desc->image_row_pitch, 0, host_ptr, errcode_ret);
    case CL_MEM_OBJECT_IMAGE3D:
        return image_create(context, flags, image_format, CL_MEM_OBJECT_IMAGE3D,
                            image_desc->image_width, image_desc->image_height,
                            image_desc->image_depth, image_desc->image_row_pitch,
                            image_desc->image_slice_pitch, host_ptr, errcode_ret);
    default:
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
}

cl_mem clCreateImage2D(cl_context context, cl_mem_flags flags,
                       const cl_image_format *image_format, size_t image_width,
                       size_t image_height, size_t image_row_pitch, void *host_ptr,
                       cl_int *errcode_ret)
{
    return image_create(context, flags, image_format, CL_MEM_OBJECT_IMAGE2D,
                        image_width, image_height, 0, image_row_pitch, 0,
                        host_ptr, errcode_ret);
}

cl_mem clCreateImage3D(cl_context context, cl_mem_flags flags,
                       const cl_image_format *image_format, size_t image_width,
                       size_t image_height, size_t image_depth, size_t image_row_pitch,
                       size_t image_slice_pitch, void *host_ptr, cl_int *errcode_ret)
{
    return image_create(context, flags, image_format, CL_MEM_OBJECT_IMAGE3D,
                        image_width, image_height, image_depth, image_row_pitch,
                        image_slice_pitch, host_ptr, errcode_ret);
}

#define INFO_I_SCALAR(ctype, expr) do { \
    ctype _v = (ctype)(expr); \
    return cl_get_info(&_v, sizeof(_v), param_value_size, param_value, param_value_size_ret); \
} while (0)

cl_int clGetImageInfo(cl_mem image, cl_image_info param_name,
                      size_t param_value_size, void *param_value,
                      size_t *param_value_size_ret)
{
    struct _cl_mem *m = (struct _cl_mem *)image;
    if (!m) return CL_INVALID_MEM_OBJECT;
    switch (param_name) {
    case CL_IMAGE_FORMAT:
        return cl_get_info(&m->format, sizeof(m->format), param_value_size, param_value, param_value_size_ret);
    case CL_IMAGE_ELEMENT_SIZE:
        INFO_I_SCALAR(size_t, m->elem_size);
    case CL_IMAGE_ROW_PITCH:
        INFO_I_SCALAR(size_t, m->row_pitch);
    case CL_IMAGE_SLICE_PITCH:
        INFO_I_SCALAR(size_t, (m->type == CL_MEM_OBJECT_IMAGE3D) ? m->slice_pitch : 0);
    case CL_IMAGE_WIDTH:
        INFO_I_SCALAR(size_t, m->width);
    case CL_IMAGE_HEIGHT:
        INFO_I_SCALAR(size_t, (m->type == CL_MEM_OBJECT_IMAGE1D) ? 0 : m->height);
    case CL_IMAGE_DEPTH:
        INFO_I_SCALAR(size_t, (m->type == CL_MEM_OBJECT_IMAGE3D) ? m->depth : 0);
    case CL_IMAGE_ARRAY_SIZE:
        INFO_I_SCALAR(size_t, 0);
    case CL_IMAGE_BUFFER: {
        cl_mem b = NULL;
        return cl_get_info(&b, sizeof(b), param_value_size, param_value, param_value_size_ret);
    }
    case CL_IMAGE_NUM_MIP_LEVELS:
        INFO_I_SCALAR(cl_uint, 0);
    case CL_IMAGE_NUM_SAMPLES:
        INFO_I_SCALAR(cl_uint, 0);
    default:
        return CL_INVALID_VALUE;
    }
}
