#include <CL/cl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifndef __ewokos__
#include <fenv.h>
#endif

#define COUNT(array) (sizeof(array) / sizeof((array)[0]))

/* OpenCL 1.2's allowed combinations among EwokOS's original pixel layouts. */
enum { SCALAR_TYPES = 1, BYTE_TYPES = 2, NORMALIZED_OR_FLOAT = 4 };

static const struct order_case {
    cl_channel_order order;
    const char *stored_components;
    unsigned int advertised_types;
} orders[] = {
    { CL_R,         "r",    SCALAR_TYPES },
    { CL_A,         "a",    SCALAR_TYPES },
    { CL_RG,        "rg",   SCALAR_TYPES },
    { CL_RA,        "ra",   SCALAR_TYPES },
    { CL_RGBA,      "rgba", SCALAR_TYPES },
    { CL_BGRA,      "bgra", BYTE_TYPES },
    { CL_ARGB,      "argb", BYTE_TYPES },
    { CL_INTENSITY, "r",    NORMALIZED_OR_FLOAT },
    { CL_LUMINANCE, "r",    NORMALIZED_OR_FLOAT },
    { CL_Rx,        "r",    0 },
    { CL_RGx,       "rg",   0 },
    { CL_RGB,       "rgb",  0 },
    { CL_RGBx,      "rgb",  0 },
};

static const cl_float unorm[] = { .25f, .5f, .75f, 1.0f };
static const cl_float snorm[] = { -2.0f, -.5f, .25f, 2.0f };
static const cl_int signed_rgba[] = { INT32_MIN, -7, 101, INT32_MAX };
static const cl_uint unsigned_rgba[] = { 17, 300, 1, 0xfedcba98u };
static const cl_float float_rgba[] = { -3.25f, .5f, 0x1p-24f, 4.5f };

/* Literal expected RGBA channel representations. The order table arranges
 * these bytes for the image under test. No conversion code is used here. */
static const cl_uchar unorm8[] = { 64, 128, 191, 255 };
static const cl_ushort unorm16[] = { 16384, 32768, 49151, 65535 };
static const cl_uchar unorm24[][3] = {
    { 0x00, 0x00, 0x40 }, { 0x00, 0x00, 0x80 }, { 0xff, 0xff, 0xbf }, { 0xff, 0xff, 0xff }
};
static const cl_char snorm8[] = { -127, -64, 32, 127 };
static const cl_short snorm16[] = { -32767, -16384, 8192, 32767 };
static const cl_char sint8[] = { -128, -7, 101, 127 };
static const cl_short sint16[] = { -32768, -7, 101, 32767 };
static const cl_int sint32[] = { INT32_MIN, -7, 101, INT32_MAX };
static const cl_uchar uint8[] = { 17, 255, 1, 255 };
static const cl_ushort uint16[] = { 17, 300, 1, 65535 };
static const cl_uint uint32[] = { 17, 300, 1, 0xfedcba98u };
static const cl_half half_bits[] = { 0xc280, 0x3800, 0x0001, 0x4480 };
static const cl_uint float_bits[] = { 0xc0500000u, 0x3f000000u, 0x33800000u, 0x40900000u };

static const struct type_case {
    cl_channel_type type;
    const void *color;
    const void *expected;
    size_t channel_size;
    unsigned int groups;
} types[] = {
    { CL_UNORM_INT8,    unorm, unorm8,  1, SCALAR_TYPES | BYTE_TYPES | NORMALIZED_OR_FLOAT },
    { CL_UNORM_INT16,   unorm, unorm16, 2, SCALAR_TYPES | NORMALIZED_OR_FLOAT },
    { CL_UNORM_INT24,   unorm, unorm24, 3, 0 },
    { CL_SNORM_INT8,    snorm, snorm8,  1, SCALAR_TYPES | BYTE_TYPES | NORMALIZED_OR_FLOAT },
    { CL_SNORM_INT16,   snorm, snorm16, 2, SCALAR_TYPES | NORMALIZED_OR_FLOAT },
    { CL_SIGNED_INT8,   signed_rgba, sint8,  1, SCALAR_TYPES | BYTE_TYPES },
    { CL_SIGNED_INT16,  signed_rgba, sint16, 2, SCALAR_TYPES },
    { CL_SIGNED_INT32,  signed_rgba, sint32, 4, SCALAR_TYPES },
    { CL_UNSIGNED_INT8,  unsigned_rgba, uint8,  1, SCALAR_TYPES | BYTE_TYPES },
    { CL_UNSIGNED_INT16, unsigned_rgba, uint16, 2, SCALAR_TYPES },
    { CL_UNSIGNED_INT32, unsigned_rgba, uint32, 4, SCALAR_TYPES },
    { CL_HALF_FLOAT, float_rgba, half_bits,  2, SCALAR_TYPES | NORMALIZED_OR_FLOAT },
    { CL_FLOAT,      float_rgba, float_bits, 4, SCALAR_TYPES | NORMALIZED_OR_FLOAT },
};

static void require_ok(cl_int status, const char *call)
{
    if (status != CL_SUCCESS) {
        fprintf(stderr, "%s failed (%d)\n", call, status);
        exit(EXIT_FAILURE);
    }
}

#define CHECK(call) require_ok((call), #call)

static void fill_two_pixels(cl_context ctx, cl_command_queue queue, cl_image_format format,
                            const void *color, size_t expected_size, void *back)
{
    const cl_image_desc desc = {
        .image_type = CL_MEM_OBJECT_IMAGE2D, .image_width = 2, .image_height = 1,
    };
    const size_t origin[] = { 0, 0, 0 }, region[] = { 2, 1, 1 };
    size_t elem = 0;
    cl_int status;
    cl_mem image = clCreateImage(ctx, CL_MEM_READ_WRITE, &format, &desc, NULL, &status);
    require_ok(status, "clCreateImage (2x1)");
    CHECK(clGetImageInfo(image, CL_IMAGE_ELEMENT_SIZE, sizeof(elem), &elem, NULL));
    if (elem != expected_size) {
        fprintf(stderr, "Incorrect element size for format 0x%x/0x%x: %zu, expected %zu\n",
                format.image_channel_order, format.image_channel_data_type, elem, expected_size);
        exit(EXIT_FAILURE);
    }
    CHECK(clEnqueueFillImage(queue, image, color, origin, region, 0, NULL, NULL));
    CHECK(clEnqueueReadImage(queue, image, CL_TRUE, origin, region, 0, 0, back, 0, NULL, NULL));
    CHECK(clReleaseMemObject(image));
}

static void expect_pixel(cl_context ctx, cl_command_queue queue, cl_image_format format,
                         const void *color, size_t size, const void *expected)
{
    unsigned char back[32] = { 0 };
    fill_two_pixels(ctx, queue, format, color, size, back);
    for (size_t x = 0; x < 2; x++) {
        if (memcmp(back + x * size, expected, size) != 0) {
            fprintf(stderr, "Pixel %zu of format 0x%x/0x%x was", x,
                    format.image_channel_order, format.image_channel_data_type);
            for (size_t i = 0; i < size; i++)
                fprintf(stderr, " %02x", back[x * size + i]);
            fprintf(stderr, ", expected");
            for (size_t i = 0; i < size; i++)
                fprintf(stderr, " %02x", ((const unsigned char *)expected)[i]);
            fputc('\n', stderr);
            exit(EXIT_FAILURE);
        }
    }
}

static void check_formats(cl_context ctx, cl_command_queue queue)
{
    const char rgba[] = "rgba";
    const cl_mem_object_type unsupported_types[] = {
        CL_MEM_OBJECT_IMAGE1D_ARRAY, CL_MEM_OBJECT_IMAGE2D_ARRAY, CL_MEM_OBJECT_IMAGE1D_BUFFER,
    };
    cl_uint num_formats = 0, returned = 0, expected_formats = 0;

    for (size_t i = 0; i < COUNT(unsupported_types); i++) {
        cl_uint count = 1, written = 1;
        cl_image_format format = { 0, 0 };
        CHECK(clGetSupportedImageFormats(ctx, CL_MEM_READ_WRITE, unsupported_types[i], 0, NULL, &count));
        CHECK(clGetSupportedImageFormats(ctx, CL_MEM_READ_WRITE, unsupported_types[i], 1, &format, &written));
        if (count || written || format.image_channel_order || format.image_channel_data_type) {
            fprintf(stderr, "Unsupported image type 0x%x advertised %u formats (%u returned)\n",
                    (unsigned int)unsupported_types[i], count, written);
            exit(EXIT_FAILURE);
        }
    }

    CHECK(clGetSupportedImageFormats(ctx, CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D,
                                     0, NULL, &num_formats));
    cl_image_format *listed = calloc(num_formats, sizeof(*listed));
    if (!num_formats || !listed) {
        fputs("No image formats available\n", stderr);
        exit(EXIT_FAILURE);
    }
    CHECK(clGetSupportedImageFormats(ctx, CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D,
                                     num_formats, listed, &returned));
    if (returned != num_formats) {
        fprintf(stderr, "Reported %u formats and returned %u\n", num_formats, returned);
        exit(EXIT_FAILURE);
    }

    cl_image_format single[2] = { { 0, 0 }, { 0, 0 } };
    cl_uint short_total = 0;
    CHECK(clGetSupportedImageFormats(ctx, CL_MEM_READ_WRITE, CL_MEM_OBJECT_IMAGE2D,
                                     1, single, &short_total));
    if (short_total != num_formats ||
        single[0].image_channel_order != listed[0].image_channel_order ||
        single[0].image_channel_data_type != listed[0].image_channel_data_type ||
        single[1].image_channel_order || single[1].image_channel_data_type) {
        fprintf(stderr, "Single-slot query reported %u formats (expected %u) or wrote the wrong entries\n",
                short_total, num_formats);
        exit(EXIT_FAILURE);
    }

    for (size_t o = 0; o < COUNT(orders); o++) {
        const struct order_case *order = &orders[o];
        size_t components = strlen(order->stored_components);
        for (size_t t = 0; t < COUNT(types); t++) {
            const struct type_case *type = &types[t];
            const cl_image_format format = { order->order, type->type };
            unsigned int should_list = (order->advertised_types & type->groups) != 0;
            unsigned int matches = 0;
            unsigned char pixel[16];
            for (cl_uint i = 0; i < returned; i++)
                if (listed[i].image_channel_order == format.image_channel_order &&
                    listed[i].image_channel_data_type == format.image_channel_data_type)
                    matches++;
            if (matches != should_list) {
                fprintf(stderr, "Listed format 0x%x/0x%x %u times, expected %u\n",
                        format.image_channel_order, format.image_channel_data_type, matches, should_list);
                exit(EXIT_FAILURE);
            }
            expected_formats += should_list;

            for (size_t i = 0; i < components; i++) {
                size_t lane = strchr(rgba, order->stored_components[i]) - rgba;
                const unsigned char *channel = (const unsigned char *)type->expected + lane * type->channel_size;
                memcpy(pixel + i * type->channel_size, channel, type->channel_size);
            }
            expect_pixel(ctx, queue, format, type->color, components * type->channel_size, pixel);
        }
    }
    free(listed);
    if (num_formats != expected_formats) {
        fprintf(stderr, "Reported %u formats, expected %u\n", num_formats, expected_formats);
        exit(EXIT_FAILURE);
    }
    printf("%zu creatable image formats filled, %u standard layouts advertised\n",
           COUNT(orders) * COUNT(types), returned);
}

static void check_float_edges(cl_context ctx, cl_command_queue queue)
{
    const cl_image_format rgba8 = { CL_RGBA, CL_UNORM_INT8 };
    const cl_image_format rgba_half = { CL_RGBA, CL_HALF_FLOAT };
    const cl_image_format r24 = { CL_R, CL_UNORM_INT24 };
    const cl_float unorm24_edge[] = { 0x1.000004p-2f, 0.0f, 0.0f, 1.0f };
    const cl_uchar unorm24_expected[] = { 0x01, 0x00, 0x40 };
    const cl_float unorm_edges[] = { NAN, -INFINITY, INFINITY, 1.0f / 6.0f };
    const cl_uchar unorm_expected[] = { 0, 0, 255, 42 };
    const cl_float half_edges[] = { 1.00048828125f, 1.00146484375f, 65520.0f, -0.0f };
    const cl_half half_expected[] = { 0x3c00, 0x3c02, 0x7c00, 0x8000 };
    const cl_float half_special[] = { INFINITY, -INFINITY, NAN, 0x1p-25f };
    cl_half back[2][4] = { { 0 } };

    expect_pixel(ctx, queue, rgba8, unorm_edges, sizeof(unorm_expected), unorm_expected);
#ifndef __ewokos__
    int rounding = fegetround();
    if (rounding < 0 || fesetround(FE_UPWARD) != 0) {
        fputs("Could not set the host rounding mode\n", stderr);
        exit(EXIT_FAILURE);
    }
    expect_pixel(ctx, queue, rgba8, unorm_edges, sizeof(unorm_expected), unorm_expected);
    if (fegetround() != FE_UPWARD || fesetround(rounding) != 0) {
        fputs("Fill did not preserve the host rounding mode\n", stderr);
        exit(EXIT_FAILURE);
    }
#endif
    expect_pixel(ctx, queue, r24, unorm24_edge, sizeof(unorm24_expected), unorm24_expected);
    expect_pixel(ctx, queue, rgba_half, half_edges, sizeof(half_expected), half_expected);
    fill_two_pixels(ctx, queue, rgba_half, half_special, sizeof(back[0]), back);
    for (size_t x = 0; x < COUNT(back); x++) {
        if (back[x][0] != 0x7c00 || back[x][1] != 0xfc00 ||
            (back[x][2] & 0x7c00) != 0x7c00 || (back[x][2] & 0x03ff) == 0 ||
            back[x][3] != 0) {
            fputs("Incorrect infinity, NaN or underflow in half fill\n", stderr);
            exit(EXIT_FAILURE);
        }
    }
}

static void check_pitched_region(cl_context ctx, cl_command_queue queue)
{
    enum { WIDTH = 4, HEIGHT = 4, DEPTH = 3, ROW_PITCH = 24, SLICE_PITCH = 120 };
    const cl_image_format format = { CL_BGRA, CL_UNORM_INT8 };
    const cl_image_desc desc = {
        .image_type = CL_MEM_OBJECT_IMAGE3D,
        .image_width = WIDTH, .image_height = HEIGHT, .image_depth = DEPTH,
        .image_row_pitch = ROW_PITCH, .image_slice_pitch = SLICE_PITCH,
    };
    const size_t origin[] = { 0, 0, 0 }, region[] = { WIDTH, HEIGHT, DEPTH };
    const size_t sub_origin[] = { 1, 1, 1 }, sub_region[] = { 2, 2, 2 };
    const cl_uchar filled[] = { 191, 128, 64, 255 };
    const cl_uchar untouched[] = { 0xa5, 0xa5, 0xa5, 0xa5 };
    cl_uchar initial[DEPTH * SLICE_PITCH];
    cl_uchar back[DEPTH][HEIGHT][WIDTH][4] = { 0 };
    size_t row_pitch, slice_pitch;
    cl_int status;

    memset(initial, 0xa5, sizeof(initial));
    cl_mem image = clCreateImage(ctx, CL_MEM_COPY_HOST_PTR, &format, &desc, initial, &status);
    require_ok(status, "clCreateImage (pitched 3D)");
    CHECK(clEnqueueFillImage(queue, image, unorm, sub_origin, sub_region, 0, NULL, NULL));
    CHECK(clEnqueueReadImage(queue, image, CL_TRUE, origin, region, 0, 0, back, 0, NULL, NULL));
    const cl_uchar *mapped = clEnqueueMapImage(queue, image, CL_TRUE, CL_MAP_READ, origin, region,
                                              &row_pitch, &slice_pitch, 0, NULL, NULL, &status);
    require_ok(status, "clEnqueueMapImage (pitched 3D)");
    if (!mapped || row_pitch != ROW_PITCH || slice_pitch != SLICE_PITCH) {
        fputs("The 3D image did not retain its padded pitches\n", stderr);
        exit(EXIT_FAILURE);
    }

    for (size_t z = 0; z < DEPTH; z++)
        for (size_t y = 0; y < HEIGHT; y++)
            for (size_t x = 0; x < WIDTH; x++) {
                const cl_uchar *expected = z >= 1 && y >= 1 && y <= 2 && x >= 1 && x <= 2
                                           ? filled : untouched;
                if (memcmp(back[z][y][x], expected, sizeof(filled)) != 0) {
                    fprintf(stderr, "Wrong pitched pixel at (%zu,%zu,%zu)\n", x, y, z);
                    exit(EXIT_FAILURE);
                }
            }

    /* Check the gaps between visible rows and slices in the mapped image. */
    for (size_t z = 0; z < DEPTH; z++) {
        for (size_t y = 0; y < HEIGHT; y++) {
            if (z == DEPTH - 1 && y == HEIGHT - 1)
                break;
            const size_t row_bytes = sizeof(back[0][0]);
            size_t gap = row_pitch - row_bytes;
            if (y == HEIGHT - 1)
                gap += slice_pitch - HEIGHT * row_pitch;
            if (memcmp(mapped + z * slice_pitch + y * row_pitch + row_bytes, initial, gap) != 0) {
                fprintf(stderr, "Fill changed padding after row (%zu,%zu)\n", y, z);
                exit(EXIT_FAILURE);
            }
        }
    }
    CHECK(clEnqueueUnmapMemObject(queue, image, (void *)mapped, 0, NULL, NULL));
    CHECK(clReleaseMemObject(image));
}

int main(void)
{
    cl_platform_id platform;
    cl_device_id device;
    cl_int status;

    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_CPU, 1, &device, NULL));
    cl_context ctx = clCreateContext(NULL, 1, &device, NULL, NULL, &status);
    require_ok(status, "clCreateContext (CPU)");
    cl_command_queue queue = clCreateCommandQueue(ctx, device, 0, &status);
    require_ok(status, "clCreateCommandQueue (CPU)");

    check_formats(ctx, queue);
    check_float_edges(ctx, queue);
    check_pitched_region(ctx, queue);

    CHECK(clReleaseCommandQueue(queue));
    CHECK(clReleaseContext(ctx));
    puts("clEnqueueFillImage CPU regression passed");
    return EXIT_SUCCESS;
}
