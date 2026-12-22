/*
 * stream.c - stream and event object management dispatch.
 */
#include "internal.h"
#include <stdlib.h>

static int stream_ok(CUstream s, CUcontext ctx)
{
    return kuda_stream_live(s) && s->ctx == ctx;
}

static int event_ok(CUevent ev, CUcontext ctx)
{
    return kuda_event_live(ev) && ev->ctx == ctx;
}

void kuda_stream_destroy(CUstream s)
{
    /* A capturing stream dies with its capture graph (NVIDIA invalidates
     * the whole capture, including streams forked into it). */
    kuda_capture_stream_destroy(s);
    CUstream *pp = &s->ctx->streams;
    while (*pp && *pp != s)
        pp = &(*pp)->next;
    if (*pp)
        *pp = s->next;
    s->ctx->be->stream_destroy(s);
    free(s);
}

void kuda_event_destroy(CUevent ev)
{
    CUevent *pp = &ev->ctx->events;
    while (*pp && *pp != ev)
        pp = &(*pp)->next;
    if (*pp)
        *pp = ev->next;
    ev->ctx->be->event_destroy(ev);
    free(ev);
}

CUresult kuStreamCreate(CUstream *phStream, unsigned int Flags)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phStream)
        return KUDA_ERROR_INVALID_VALUE;
    if (Flags & ~(KU_STREAM_DEFAULT | KU_STREAM_NON_BLOCKING))
        return KUDA_ERROR_INVALID_VALUE;
    CUstream s = (CUstream)calloc(1, sizeof(*s));
    if (!s)
        return KUDA_ERROR_OUT_OF_MEMORY;
    s->ctx = ctx;
    s->flags = Flags;
    r = ctx->be->stream_create(s);
    if (r) {
        free(s);
        return r;
    }
    s->next = ctx->streams;
    ctx->streams = s;
    *phStream = s;
    return KUDA_SUCCESS;
}

CUresult kuStreamDestroy_v2(CUstream hStream)
{
    if (!kuda_stream_live(hStream))
        return KUDA_ERROR_INVALID_HANDLE;
    kuda_stream_destroy(hStream);
    return KUDA_SUCCESS;
}

/* A capturing stream has no submitted work to observe, and an invalidated
 * one refuses every operation until destroyed (NVIDIA). */
static CUresult stream_capture_guard(CUstream s)
{
    if (!s)
        return KUDA_SUCCESS;
    if (s->capture_id == 1)
        return KUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (s->capture_graph)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    return KUDA_SUCCESS;
}

CUresult kuStreamSynchronize(CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (hStream && !stream_ok(hStream, ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    r = stream_capture_guard(hStream);
    if (r)
        return r;
    return ctx->be->stream_sync(ctx, hStream);
}

CUresult kuStreamQuery(CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (hStream && !stream_ok(hStream, ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    r = stream_capture_guard(hStream);
    if (r)
        return r;
    return ctx->be->stream_query(ctx, hStream);
}

CUresult kuStreamWaitEvent(CUstream hStream, CUevent hEvent, unsigned int Flags)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (Flags != 0)
        return KUDA_ERROR_INVALID_VALUE;
    if (!event_ok(hEvent, ctx) || (hStream && !stream_ok(hStream, ctx)))
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream && hStream->capture_id == 1)
        return KUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (kuda_stream_capturing(hStream))
        return kuda_capture_wait_event(ctx, hStream, hEvent);
    if (hEvent->capture_node) {
        /* Fork: waiting on an event recorded inside a capture pulls this
         * stream into the same capture graph (NVIDIA semantics; no
         * kuStreamBeginCapture needed on the joining stream).  The legacy
         * default stream cannot capture. */
        if (!hStream)
            return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
        CUgraph g = hEvent->capture_node->graph;
        hStream->capture_graph = g;
        hStream->capture_tail = NULL;
        hStream->capture_id = g->capture_id;
        return kuda_capture_wait_event(ctx, hStream, hEvent);
    }
    return ctx->be->stream_wait_event(ctx, hStream, hEvent, Flags);
}

CUresult kuEventCreate(CUevent *phEvent, unsigned int Flags)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phEvent)
        return KUDA_ERROR_INVALID_VALUE;
    if (Flags & ~(KU_EVENT_BLOCKING_SYNC | KU_EVENT_DISABLE_TIMING |
                  KU_EVENT_INTERPROCESS))
        return KUDA_ERROR_INVALID_VALUE;
    if ((Flags & KU_EVENT_INTERPROCESS) && !(Flags & KU_EVENT_DISABLE_TIMING))
        return KUDA_ERROR_INVALID_VALUE;
    CUevent ev = (CUevent)calloc(1, sizeof(*ev));
    if (!ev)
        return KUDA_ERROR_OUT_OF_MEMORY;
    ev->ctx = ctx;
    ev->flags = Flags;
    r = ctx->be->event_create(ev);
    if (r) {
        free(ev);
        return r;
    }
    ev->next = ctx->events;
    ctx->events = ev;
    *phEvent = ev;
    return KUDA_SUCCESS;
}

CUresult kuEventDestroy_v2(CUevent hEvent)
{
    if (!kuda_event_live(hEvent))
        return KUDA_ERROR_INVALID_HANDLE;
    kuda_event_destroy(hEvent);
    return KUDA_SUCCESS;
}

CUresult kuEventRecord(CUevent hEvent, CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!event_ok(hEvent, ctx) || (hStream && !stream_ok(hStream, ctx)))
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream && hStream->capture_id == 1)
        return KUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (kuda_stream_capturing(hStream)) {
        /* Record the stream's capture point instead of touching the
         * backend; a waiting stream joins the graph through it. */
        kuda_capture_event_record(hStream, hEvent);
        return KUDA_SUCCESS;
    }
    hEvent->capture_node = NULL; /* a normal record leaves no capture point */
    return ctx->be->event_record(hEvent, hStream);
}

CUresult kuEventSynchronize(CUevent hEvent)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!event_ok(hEvent, ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    return ctx->be->event_sync(hEvent);
}

CUresult kuEventQuery(CUevent hEvent)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!event_ok(hEvent, ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    return ctx->be->event_query(hEvent);
}

CUresult kuEventElapsedTime(float *pMilliseconds, CUevent hStart, CUevent hEnd)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!pMilliseconds)
        return KUDA_ERROR_INVALID_VALUE;
    if (!event_ok(hStart, ctx) || !event_ok(hEnd, ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    /* NVIDIA: timing is unavailable for events created without timestamps. */
    if ((hStart->flags | hEnd->flags) & KU_EVENT_DISABLE_TIMING)
        return KUDA_ERROR_INVALID_HANDLE;
    return ctx->be->event_elapsed(hStart, hEnd, pMilliseconds);
}
