/*
 * graph.c - CUDA-compatible graphs: object model, explicit build, stream
 * capture, instantiation and launch.
 *
 * The compiler is not involved: every kernel is already launchable on its
 * own, so a graph is pure launch orchestration.  All launches funnel through
 * kuLaunchKernel, which makes capture a flag check at that one entry (no
 * driver-side stream capture machinery).  Kernel-node arguments are
 * snapshotted into the kmeta parameter window at node creation ("offset plus
 * value"), so instantiation can hand the BSP a fully packed launch array and
 * the BSP pre-fills its hardware descriptors (QMDs) once, leaving only the
 * parameter slots to patch per launch.
 *
 * Semantics follow NVIDIA where the M0 subset allows: nodes are kernel or
 * empty, dependencies are explicit edges (cycles refused), instantiation
 * topologically orders the nodes, and a graph exec replays that order as one
 * batch.  Cross-stream capture joins graphs through event record/wait, the
 * same fork/join contract CUDA uses.  Not implemented: memcpy/memset/host/
 * child-graph nodes, graph clone/update, exec update.
 *
 * Ownership: the context owns graphs and execs; a graph owns its nodes and
 * their parameter snapshots; an exec owns its order array and BSP state but
 * only borrows the graph's nodes (it re-validates function liveness at every
 * launch, so unloading a module between instantiate and launch is rejected,
 * not dereferenced).  Destroying a graph leaves its execs launchable only
 * while the functions stay live; destroying a capturing stream invalidates
 * the capture (NVIDIA behavior).
 */
#include "internal.h"
#include <stdlib.h>
#include <string.h>

/* capture_id encoding on a stream: 0 = not capturing, 1 = invalidated,
 * >= 2 = active capture id (also stored on the graph being built). */
static unsigned long long next_capture_id = 2;

int kuda_stream_capturing(CUstream s)
{
    return s && s->capture_graph != NULL;
}

/* Any stream of this context is capturing: memcpy/memset have no graph node
 * counterpart in M0, so mem.c refuses them while a capture is open. */
int kuda_ctx_capturing(CUcontext ctx)
{
    for (CUstream s = ctx->streams; s; s = s->next)
        if (s->capture_graph)
            return 1;
    return 0;
}

/* ---- node array helpers ---- */

static int node_index(CUgraph g, CUgraphNode n)
{
    for (size_t i = 0; i < g->nnodes; i++)
        if (g->nodes[i] == n)
            return (int)i;
    return -1;
}

static CUresult graph_reserve(CUgraph g, size_t need)
{
    if (need <= g->cap_nodes)
        return KUDA_SUCCESS;
    size_t cap = g->cap_nodes ? g->cap_nodes : 8;
    while (cap < need)
        cap *= 2;
    CUgraphNode *nodes = (CUgraphNode *)realloc(g->nodes, cap * sizeof(*nodes));
    if (!nodes)
        return KUDA_ERROR_OUT_OF_MEMORY;
    g->nodes = nodes;
    g->cap_nodes = cap;
    return KUDA_SUCCESS;
}

static void node_free(CUgraphNode n)
{
    free(n->params);
    free(n->deps);
    free(n);
}

/* Append a node; *idx receives its index.  The node is fully built first so
 * a failed append leaves the graph unchanged. */
static CUresult graph_append(CUgraph g, CUgraphNode n, size_t *idx)
{
    CUresult r = graph_reserve(g, g->nnodes + 1);
    if (r) {
        node_free(n);
        return r;
    }
    n->graph = g;
    *idx = g->nnodes;
    g->nodes[g->nnodes++] = n;
    return KUDA_SUCCESS;
}

static CUresult deps_reserve(CUgraphNode n, size_t need)
{
    if (need <= n->cap_deps)
        return KUDA_SUCCESS;
    size_t cap = n->cap_deps ? n->cap_deps : 4;
    while (cap < need)
        cap *= 2;
    size_t *deps = (size_t *)realloc(n->deps, cap * sizeof(*deps));
    if (!deps)
        return KUDA_ERROR_OUT_OF_MEMORY;
    n->deps = deps;
    n->cap_deps = cap;
    return KUDA_SUCCESS;
}

/* Would from->to close a cycle?  The edge orders `from` before `to`, so it
 * cycles iff `from` already runs after `to`: walk forward from `to` (n->m
 * when m lists n as a dependency) and look for `from`.  Iterative DFS, no
 * recursion limit. */
static int closes_cycle(CUgraph g, size_t from, size_t to)
{
    if (from == to)
        return 1;
    size_t n = g->nnodes;
    uint8_t *seen = (uint8_t *)calloc(n, 1);
    size_t *stack = (size_t *)malloc(n * sizeof(*stack));
    if (!seen || !stack) {
        free(seen);
        free(stack);
        return 1; /* cannot prove acyclic: refuse the edge */
    }
    size_t sp = 0, hit = 0;
    stack[sp++] = to;
    seen[to] = 1;
    while (sp && !hit) {
        size_t at = stack[--sp];
        for (size_t i = 0; i < n && !hit; i++) {
            CUgraphNode m = g->nodes[i];
            for (size_t j = 0; j < m->ndeps; j++) {
                if (m->deps[j] != at)
                    continue;
                if (i == from) {
                    hit = 1;
                    break;
                }
                if (!seen[i]) {
                    seen[i] = 1;
                    stack[sp++] = i;
                }
                break; /* one forward edge per (at, i) pair */
            }
        }
    }
    free(seen);
    free(stack);
    return hit;
}

/* Add one edge dep->n (both indices in g); refuses duplicates and cycles. */
static CUresult graph_link(CUgraph g, size_t dep, size_t n)
{
    CUgraphNode dst = g->nodes[n];
    for (size_t i = 0; i < dst->ndeps; i++)
        if (dst->deps[i] == dep)
            return KUDA_SUCCESS; /* duplicate edge: NVIDIA dedups */
    if (closes_cycle(g, dep, n))
        return KUDA_ERROR_INVALID_VALUE;
    CUresult r = deps_reserve(dst, dst->ndeps + 1);
    if (r)
        return r;
    dst->deps[dst->ndeps++] = dep;
    return KUDA_SUCCESS;
}

/* Validate a dependency handle list against one graph; fills indices. */
static CUresult deps_resolve(CUgraph g, const CUgraphNode *deps, size_t ndeps,
                             size_t *idx)
{
    for (size_t i = 0; i < ndeps; i++) {
        if (!kuda_graph_node_live(deps[i]) || deps[i]->graph != g)
            return KUDA_ERROR_INVALID_HANDLE;
        int at = node_index(g, deps[i]);
        if (at < 0)
            return KUDA_ERROR_INVALID_HANDLE;
        idx[i] = (size_t)at;
    }
    return KUDA_SUCCESS;
}

/* ---- kernel node construction (shared by explicit add and capture) ---- */

/* Build a kernel node from a validated launch cfg whose params point at a
 * packed window; the node takes a private copy of the window. */
static CUresult kernel_node_new(CUcontext ctx, CUfunction f,
                                const struct kuda_launch_cfg *cfg,
                                CUgraphNode *out)
{
    CUgraphNode n = (CUgraphNode)calloc(1, sizeof(*n));
    if (!n)
        return KUDA_ERROR_OUT_OF_MEMORY;
    n->type = KU_GRAPH_NODE_TYPE_KERNEL;
    n->func = f;
    n->cfg = *cfg;
    n->cfg.func = f;
    n->cfg.stream = NULL;
    if (cfg->params_size) {
        n->params = (uint8_t *)malloc(cfg->params_size);
        if (!n->params) {
            free(n);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        memcpy(n->params, cfg->params, cfg->params_size);
    }
    n->cfg.params = n->params;
    (void)ctx;
    *out = n;
    return KUDA_SUCCESS;
}

/* Validate + snapshot a KUDA_KERNEL_NODE_PARAMS block into a launch cfg. */
static CUresult node_params_check(CUcontext ctx,
                                  const KUDA_KERNEL_NODE_PARAMS *p,
                                  struct kuda_launch_cfg *cfg,
                                  uint8_t **window)
{
    if (!p || !kuda_func_live(p->func) || p->func->mod->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (p->extra)
        return KUDA_ERROR_NOT_SUPPORTED;
    cfg->grid[0] = p->gridDimX; cfg->grid[1] = p->gridDimY; cfg->grid[2] = p->gridDimZ;
    cfg->block[0] = p->blockDimX; cfg->block[1] = p->blockDimY; cfg->block[2] = p->blockDimZ;
    unsigned smem_total;
    CUresult r = kuda_check_launch(ctx, p->func, cfg->grid, cfg->block,
                                   p->sharedMemBytes, &smem_total);
    if (r)
        return r;
    const struct kuda_kernel_info *k = p->func->kernel;
    cfg->func = p->func;
    cfg->smem = smem_total;
    cfg->stream = NULL;
    cfg->params = NULL;
    cfg->params_size = k->param_total;
    *window = NULL;
    if (k->param_total) {
        *window = (uint8_t *)calloc(1, k->param_total);
        if (!*window)
            return KUDA_ERROR_OUT_OF_MEMORY;
        if (k->nparams > 0) {
            r = kuda_pack_params(k, p->kernelParams, *window, k->param_total);
            if (r) {
                free(*window);
                *window = NULL;
                return r;
            }
        }
    }
    cfg->params = *window;
    return KUDA_SUCCESS;
}

/* ---- graph object API ---- */

CUresult kuGraphCreate(CUgraph *phGraph, unsigned int flags)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phGraph || flags != 0)
        return KUDA_ERROR_INVALID_VALUE;
    CUgraph g = (CUgraph)calloc(1, sizeof(*g));
    if (!g)
        return KUDA_ERROR_OUT_OF_MEMORY;
    g->ctx = ctx;
    g->next = ctx->graphs;
    ctx->graphs = g;
    *phGraph = g;
    return KUDA_SUCCESS;
}

void kuda_graph_destroy(CUgraph g)
{
    CUcontext ctx = g->ctx;
    /* A live capture referencing this graph dies with it: detach every
     * capturing stream and mark it invalidated (its capture_id stays 1). */
    for (CUstream s = ctx->streams; s; s = s->next) {
        if (s->capture_graph == g) {
            s->capture_graph = NULL;
            s->capture_tail = NULL;
            s->capture_id = 1;
        }
    }
    CUgraph *pp = &ctx->graphs;
    while (*pp && *pp != g)
        pp = &(*pp)->next;
    if (*pp)
        *pp = g->next;
    /* Events recorded inside this capture lose their point: a later wait
     * must not fork into freed nodes.  Runs before node_free: the scan
     * dereferences ev->capture_node. */
    for (CUevent ev = ctx->events; ev; ev = ev->next)
        if (ev->capture_node && ev->capture_node->graph == g)
            ev->capture_node = NULL;
    for (size_t i = 0; i < g->nnodes; i++)
        node_free(g->nodes[i]);
    free(g->nodes);
    free(g);
}

CUresult kuGraphDestroy(CUgraph hGraph)
{
    if (!kuda_graph_live(hGraph))
        return KUDA_ERROR_INVALID_HANDLE;
    kuda_graph_destroy(hGraph);
    return KUDA_SUCCESS;
}

CUresult kuGraphAddKernelNode(CUgraphNode *phNode, CUgraph hGraph,
                              const CUgraphNode *dependencies, size_t numDependencies,
                              const KUDA_KERNEL_NODE_PARAMS *nodeParams)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phNode || !kuda_graph_live(hGraph) || hGraph->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hGraph->capture_id)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    if (numDependencies && !dependencies)
        return KUDA_ERROR_INVALID_VALUE;

    struct kuda_launch_cfg cfg;
    uint8_t *window = NULL;
    r = node_params_check(ctx, nodeParams, &cfg, &window);
    if (r)
        return r;
    CUgraphNode n;
    r = kernel_node_new(ctx, nodeParams->func, &cfg, &n);
    free(window); /* kernel_node_new copied it */
    if (r)
        return r;
    size_t idx;
    r = graph_append(hGraph, n, &idx);
    if (r)
        return r;
    for (size_t i = 0; i < numDependencies; i++) {
        if (!kuda_graph_node_live(dependencies[i]) ||
            dependencies[i]->graph != hGraph) {
            r = KUDA_ERROR_INVALID_HANDLE;
            break;
        }
        r = graph_link(hGraph, (size_t)node_index(hGraph, dependencies[i]), idx);
        if (r)
            break;
    }
    if (r) {
        hGraph->nnodes--; /* roll back the append */
        node_free(n);
        return r;
    }
    *phNode = n;
    return KUDA_SUCCESS;
}

CUresult kuGraphAddEmptyNode(CUgraphNode *phNode, CUgraph hGraph,
                             const CUgraphNode *dependencies, size_t numDependencies)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phNode || !kuda_graph_live(hGraph) || hGraph->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hGraph->capture_id)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    if (numDependencies && !dependencies)
        return KUDA_ERROR_INVALID_VALUE;
    CUgraphNode n = (CUgraphNode)calloc(1, sizeof(*n));
    if (!n)
        return KUDA_ERROR_OUT_OF_MEMORY;
    n->type = KU_GRAPH_NODE_TYPE_EMPTY;
    size_t idx;
    r = graph_append(hGraph, n, &idx);
    if (r)
        return r;
    for (size_t i = 0; i < numDependencies; i++) {
        if (!kuda_graph_node_live(dependencies[i]) ||
            dependencies[i]->graph != hGraph) {
            r = KUDA_ERROR_INVALID_HANDLE;
            break;
        }
        r = graph_link(hGraph, (size_t)node_index(hGraph, dependencies[i]), idx);
        if (r)
            break;
    }
    if (r) {
        hGraph->nnodes--;
        node_free(n);
        return r;
    }
    *phNode = n;
    return KUDA_SUCCESS;
}

CUresult kuGraphAddDependencies(CUgraph hGraph, const CUgraphNode *from,
                                const CUgraphNode *to, size_t numDependencies)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_graph_live(hGraph) || hGraph->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hGraph->capture_id)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    if (numDependencies && (!from || !to))
        return KUDA_ERROR_INVALID_VALUE;
    /* Resolve every handle before touching the graph: a bad handle late in
     * the list must not leave half the edges applied. */
    size_t *fi = NULL, *ti = NULL;
    if (numDependencies) {
        fi = (size_t *)malloc(numDependencies * sizeof(*fi));
        ti = (size_t *)malloc(numDependencies * sizeof(*ti));
        if (!fi || !ti) {
            free(fi);
            free(ti);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        r = deps_resolve(hGraph, from, numDependencies, fi);
        if (!r)
            r = deps_resolve(hGraph, to, numDependencies, ti);
        if (r) {
            free(fi);
            free(ti);
            return r;
        }
    }
    for (size_t i = 0; i < numDependencies; i++) {
        r = graph_link(hGraph, fi[i], ti[i]);
        if (r)
            break;
    }
    free(fi);
    free(ti);
    return r;
}

CUresult kuGraphGetNodes(CUgraph hGraph, CUgraphNode *nodes, size_t *numNodes)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!numNodes || !kuda_graph_live(hGraph) || hGraph->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (!nodes) {
        *numNodes = hGraph->nnodes;
        return KUDA_SUCCESS;
    }
    size_t n = *numNodes < hGraph->nnodes ? *numNodes : hGraph->nnodes;
    memcpy(nodes, hGraph->nodes, n * sizeof(*nodes));
    *numNodes = n;
    return KUDA_SUCCESS;
}

CUresult kuGraphKernelNodeSetParams(CUgraphNode hNode,
                                    const KUDA_KERNEL_NODE_PARAMS *nodeParams)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_graph_node_live(hNode) || hNode->graph->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hNode->type != KU_GRAPH_NODE_TYPE_KERNEL)
        return KUDA_ERROR_INVALID_VALUE;
    if (hNode->graph->capture_id)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    struct kuda_launch_cfg cfg;
    uint8_t *window = NULL;
    r = node_params_check(ctx, nodeParams, &cfg, &window);
    if (r)
        return r;
    free(hNode->params);
    hNode->func = nodeParams->func;
    hNode->cfg = cfg;
    hNode->params = window;
    hNode->cfg.params = window;
    /* Execs derived from this graph borrow the node's window: the new
     * snapshot takes effect on their next launch (NVIDIA requires an explicit
     * exec update for this; here the exec holds no private param copy). */
    return KUDA_SUCCESS;
}

/* ---- instantiation ---- */

/* Kahn topological order of the graph; NULL on cycle or OOM. */
static size_t *graph_topo_order(CUgraph g)
{
    size_t n = g->nnodes;
    size_t *order = (size_t *)malloc((n ? n : 1) * sizeof(*order));
    size_t *indeg = (size_t *)calloc(n ? n : 1, sizeof(*indeg));
    size_t *queue = (size_t *)malloc((n ? n : 1) * sizeof(*queue));
    if (!order || !indeg || !queue) {
        free(order);
        free(indeg);
        free(queue);
        return NULL;
    }
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < g->nodes[i]->ndeps; j++)
            indeg[i]++;
    size_t head = 0, tail = 0;
    for (size_t i = 0; i < n; i++)
        if (indeg[i] == 0)
            queue[tail++] = i;
    size_t done = 0;
    while (head < tail) {
        size_t at = queue[head++];
        order[done++] = at;
        /* every node that lists `at` as a dependency loses one */
        for (size_t i = 0; i < n; i++) {
            CUgraphNode m = g->nodes[i];
            for (size_t j = 0; j < m->ndeps; j++)
                if (m->deps[j] == at && --indeg[i] == 0)
                    queue[tail++] = i;
        }
    }
    free(indeg);
    free(queue);
    if (done != n) {
        free(order);
        return NULL; /* cycle: edges are checked on add, but be sure */
    }
    return order;
}

/* Fill the launch array an exec replays, in its stored order.  The cfgs
 * borrow the graph nodes' parameter windows (stable until graph destroy). */
static void exec_fill_launches(CUgraphExec e, struct kuda_launch_cfg *out)
{
    CUgraph g = e->graph;
    for (size_t i = 0; i < e->nnodes; i++) {
        CUgraphNode n = g->nodes[e->order[i]];
        out[i] = n->cfg;
        out[i].params = n->params;
        out[i].stream = NULL;
    }
}

CUresult kuGraphInstantiate(CUgraphExec *phGraphExec, CUgraph hGraph,
                            unsigned long long flags)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phGraphExec || flags != 0)
        return KUDA_ERROR_INVALID_VALUE;
    if (!kuda_graph_live(hGraph) || hGraph->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hGraph->capture_id)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    if (!ctx->be->graph_instantiate || !ctx->be->graph_exec)
        return KUDA_ERROR_NOT_SUPPORTED;
    /* Functions must still be live at instantiation; a module unloaded
     * afterwards is caught again at every kuGraphLaunch. */
    for (size_t i = 0; i < hGraph->nnodes; i++) {
        CUgraphNode n = hGraph->nodes[i];
        if (n->type == KU_GRAPH_NODE_TYPE_KERNEL &&
            (!kuda_func_live(n->func) || n->func->mod->ctx != ctx))
            return KUDA_ERROR_INVALID_HANDLE;
    }
    size_t *order = graph_topo_order(hGraph);
    if (!order)
        return KUDA_ERROR_INVALID_VALUE;
    CUgraphExec e = (CUgraphExec)calloc(1, sizeof(*e));
    if (!e) {
        free(order);
        return KUDA_ERROR_OUT_OF_MEMORY;
    }
    e->ctx = ctx;
    e->graph = hGraph;
    e->order = order;
    e->nnodes = hGraph->nnodes;
    struct kuda_launch_cfg *launches = NULL;
    if (e->nnodes) {
        launches = (struct kuda_launch_cfg *)malloc(
            e->nnodes * sizeof(*launches));
        if (!launches) {
            free(order);
            free(e);
            return KUDA_ERROR_OUT_OF_MEMORY;
        }
        exec_fill_launches(e, launches);
    }
    r = ctx->be->graph_instantiate(ctx, e, launches, e->nnodes);
    free(launches);
    if (r) {
        free(order);
        free(e);
        return r;
    }
    e->next = ctx->execs;
    ctx->execs = e;
    *phGraphExec = e;
    return KUDA_SUCCESS;
}

void kuda_graph_exec_destroy(CUgraphExec e)
{
    CUcontext ctx = e->ctx;
    CUgraphExec *pp = &ctx->execs;
    while (*pp && *pp != e)
        pp = &(*pp)->next;
    if (*pp)
        *pp = e->next;
    if (ctx->be->graph_exec_destroy)
        ctx->be->graph_exec_destroy(ctx, e);
    free(e->order);
    free(e);
}

CUresult kuGraphExecDestroy(CUgraphExec hGraphExec)
{
    if (!kuda_graph_exec_live(hGraphExec))
        return KUDA_ERROR_INVALID_HANDLE;
    kuda_graph_exec_destroy(hGraphExec);
    return KUDA_SUCCESS;
}

CUresult kuGraphLaunch(CUgraphExec hGraphExec, CUstream hStream)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_graph_exec_live(hGraphExec) || hGraphExec->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream && (!kuda_stream_live(hStream) || hStream->ctx != ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream && kuda_stream_capturing(hStream))
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    CUgraph g = hGraphExec->graph;
    if (!kuda_graph_live(g))
        return KUDA_ERROR_INVALID_HANDLE; /* graph destroyed: exec is stale */
    struct kuda_launch_cfg *launches = NULL;
    if (hGraphExec->nnodes) {
        /* Re-validate liveness: a module may have been unloaded since
         * instantiation; never dereference a dead function. */
        for (size_t i = 0; i < g->nnodes; i++) {
            CUgraphNode n = g->nodes[i];
            if (n->type == KU_GRAPH_NODE_TYPE_KERNEL &&
                (!kuda_func_live(n->func) || n->func->mod->ctx != ctx))
                return KUDA_ERROR_INVALID_HANDLE;
        }
        launches = (struct kuda_launch_cfg *)malloc(
            hGraphExec->nnodes * sizeof(*launches));
        if (!launches)
            return KUDA_ERROR_OUT_OF_MEMORY;
        exec_fill_launches(hGraphExec, launches);
        for (size_t i = 0; i < hGraphExec->nnodes; i++)
            launches[i].stream = hStream;
    }
    r = ctx->be->graph_exec(ctx, hGraphExec, launches, hGraphExec->nnodes);
    free(launches);
    return r;
}

/* ---- stream capture ---- */

CUresult kuStreamBeginCapture(CUstream hStream, CUstreamCaptureMode mode)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!kuda_stream_live(hStream) || hStream->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (mode != KU_STREAM_CAPTURE_MODE_GLOBAL &&
        mode != KU_STREAM_CAPTURE_MODE_THREAD_LOCAL &&
        mode != KU_STREAM_CAPTURE_MODE_RELAXED)
        return KUDA_ERROR_INVALID_VALUE;
    if (hStream->capture_id == 1)
        return KUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    if (hStream->capture_graph)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    /* The legacy default stream cannot be captured (NVIDIA). */
    CUgraph g = (CUgraph)calloc(1, sizeof(*g));
    if (!g)
        return KUDA_ERROR_OUT_OF_MEMORY;
    g->ctx = ctx;
    g->capture_id = next_capture_id++;
    g->next = ctx->graphs;
    ctx->graphs = g;
    hStream->capture_graph = g;
    hStream->capture_tail = NULL;
    hStream->capture_id = g->capture_id;
    return KUDA_SUCCESS;
}

CUresult kuStreamEndCapture(CUstream hStream, CUgraph *phGraph)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (!phGraph || !kuda_stream_live(hStream) || hStream->ctx != ctx)
        return KUDA_ERROR_INVALID_HANDLE;
    if (hStream->capture_id == 1)
        return KUDA_ERROR_STREAM_CAPTURE_INVALIDATED;
    CUgraph g = hStream->capture_graph;
    if (!g)
        return KUDA_ERROR_INVALID_VALUE; /* not capturing */
    hStream->capture_graph = NULL;
    hStream->capture_tail = NULL;
    hStream->capture_id = 0;
    /* Fork/join: other streams may still capture into the same graph; the
     * graph is handed out only when the last one ends (NVIDIA returns NULL
     * until then). */
    for (CUstream s = ctx->streams; s; s = s->next) {
        if (s->capture_graph == g) {
            *phGraph = NULL;
            return KUDA_SUCCESS;
        }
    }
    g->capture_id = 0;
    *phGraph = g;
    return KUDA_SUCCESS;
}

static CUresult capture_status(CUstream s, CUstreamCaptureStatus *status)
{
    if (!status)
        return KUDA_ERROR_INVALID_VALUE;
    if (s && s->capture_id == 1)
        *status = KU_STREAM_CAPTURE_STATUS_INVALIDATED;
    else if (kuda_stream_capturing(s))
        *status = KU_STREAM_CAPTURE_STATUS_ACTIVE;
    else
        *status = KU_STREAM_CAPTURE_STATUS_NONE;
    return KUDA_SUCCESS;
}

CUresult kuStreamIsCapturing(CUstream hStream, CUstreamCaptureStatus *captureStatus)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (hStream && (!kuda_stream_live(hStream) || hStream->ctx != ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    return capture_status(hStream, captureStatus);
}

CUresult kuStreamGetCaptureInfo(CUstream hStream,
                                CUstreamCaptureStatus *captureStatus,
                                unsigned long long *id)
{
    CUcontext ctx;
    CUresult r = kuda_current_ctx(&ctx);
    if (r)
        return r;
    if (hStream && (!kuda_stream_live(hStream) || hStream->ctx != ctx))
        return KUDA_ERROR_INVALID_HANDLE;
    r = capture_status(hStream, captureStatus);
    if (r)
        return r;
    if (id)
        *id = kuda_stream_capturing(hStream) ? hStream->capture_id : 0;
    return KUDA_SUCCESS;
}

/* Record one validated launch into the capturing stream's graph.  The cfg
 * params window is borrowed; kernel_node_new copies it. */
CUresult kuda_capture_launch(CUcontext ctx, CUfunction f, CUstream s,
                             const struct kuda_launch_cfg *cfg)
{
    CUgraph g = s->capture_graph;
    CUgraphNode n;
    CUresult r = kernel_node_new(ctx, f, cfg, &n);
    if (r)
        return r;
    size_t idx;
    r = graph_append(g, n, &idx);
    if (r)
        return r;
    if (s->capture_tail) {
        r = graph_link(g, (size_t)node_index(g, s->capture_tail), idx);
        if (r) {
            g->nnodes--;
            node_free(n);
            return r;
        }
    }
    s->capture_tail = n;
    return KUDA_SUCCESS;
}

/* A capturing stream waits on an event: join the event's recorded node into
 * this stream's chain.  The event must have been recorded inside the same
 * capture (cross-capture or non-captured events cannot be expressed).
 * The join is an empty node depending on both the stream's current point
 * and the event's point; later launches chain behind it.  Linking the
 * event straight into the old tail would cycle on fork/join, where the
 * event's node already descends from that tail. */
CUresult kuda_capture_wait_event(CUcontext ctx, CUstream s, CUevent ev)
{
    (void)ctx;
    CUgraph g = s->capture_graph;
    CUgraphNode src = ev->capture_node;
    if (!src || src->graph != g)
        return KUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED;
    CUgraphNode n = (CUgraphNode)calloc(1, sizeof(*n));
    if (!n)
        return KUDA_ERROR_OUT_OF_MEMORY;
    n->type = KU_GRAPH_NODE_TYPE_EMPTY;
    size_t idx;
    CUresult r = graph_append(g, n, &idx);
    if (r)
        return r;
    if (s->capture_tail)
        r = graph_link(g, (size_t)node_index(g, s->capture_tail), idx);
    if (!r)
        r = graph_link(g, (size_t)node_index(g, src), idx);
    if (r) {
        g->nnodes--;
        node_free(n);
        return r;
    }
    s->capture_tail = n;
    return KUDA_SUCCESS;
}

/* Event record while capturing: remember the stream's current point instead
 * of touching the backend (stream.c calls this before be->event_record). */
void kuda_capture_event_record(CUstream s, CUevent ev)
{
    ev->capture_node = s->capture_tail;
}

/* A capturing stream is being destroyed: invalidate the whole capture graph
 * (NVIDIA semantics) -- every stream sharing it is marked invalidated and
 * the graph is released.  Called from kuda_stream_destroy. */
void kuda_capture_stream_destroy(CUstream s)
{
    CUgraph g = s->capture_graph;
    if (!g)
        return;
    s->capture_graph = NULL;
    s->capture_tail = NULL;
    s->capture_id = 1;
    kuda_graph_destroy(g); /* detaches + invalidates the other streams */
}