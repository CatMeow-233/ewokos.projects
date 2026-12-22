/*
 * llm_ext_unit.c - EXPERIMENTAL "unity" translation unit: the unmodified
 * stable engine plus the extension accessors of llm_ext.h.
 *
 * Experimental binaries compile this file INSTEAD of
 * libs/engine/src/llm.c (never both: every engine symbol would be defined
 * twice).  The host programs llm and llm_server compile it only when built
 * with LLM_ENGINE=ext (llm/scripts/host/build.sh, build_linux_5090.sh); the
 * default stable builds and the board builds never do, so the stable engine
 * object is not influenced by anything here.
 *
 * Do not put bin/llm/llm.c (or anything else that includes <unistd.h>) in
 * this translation unit: <unistd.h>'s dup() clashes with the engine's
 * file-scope `dup` buffer.
 *
 * Launch and lookup hook (llm_hook.inc, interface in llm_ext.h).  Before the
 * engine is included, the driver calls it makes that take a CUfunction, plus
 * the module load, the context teardown and llm_load itself, are renamed to
 * the hook functions below.  kuda.h (first included by llm.c, never before
 * this point) then declares each hook with exactly the driver's signature,
 * so the engine's calls are type-checked against it.  After the include the
 * names are #undef'd: llm_hook.inc and llm_ext.inc call the real driver
 * functions through the hand-written prototypes below, and the
 * _Static_asserts check that every hook still has the driver's type.  The
 * hook calls only driver functions of the B1 set (kuLaunchKernel,
 * kuModuleGetFunction, kuModuleLoad, kuModuleUnload, kuFuncGetAttribute,
 * kuOccupancyMaxActiveBlocksPerMultiprocessor, kuCtxDestroy_v2, kuMemAlloc_v2,
 * kuMemFree_v2, kuMemsetD32_v2, kuStreamSynchronize, kuDeviceGet,
 * kuDeviceGetAttribute, kuGetErrorString) and kuModuleLoadData under KUDA_SIM
 * only.
 *
 * The other driver functions taking a CUfunction are renamed to names that
 * have no definition: the engine does not call them today, and if a later
 * upstream engine does, the experimental build fails to link instead of
 * passing a substituted handle the driver does not know.
 */
/*
 * Sampler routing (llm_x5090.inc).  The engine's sample_token() is kept as
 * it is but renamed to llmx_stable_sample_token, and every call of it is
 * sent to llmx_sample_route() (end of this file), which runs the exact
 * x5090_sample_token() unless LLM_EXT_SAMPLER=stable.  One function-like
 * macro does both: it pastes LLMX_SAMPLE_ in front of the first token of
 * its first argument.  In the definition that token is `float` (from
 * "float *logits"), in the calls it is `logits`; each has its own expansion
 * below.  Any other first token (upstream renamed the parameter or the
 * argument, or changed the parameter type) leaves an undefined
 * LLMX_SAMPLE_<token> behind and the unit does not compile.  Every routed
 * call takes a __COUNTER__ value; the _Static_assert after the include
 * requires at least one, and the one on llmx_stable_sample_token requires
 * the definition with its expected type.  The body itself is compared with
 * the verbatim copy of sampler/tests/test_sampler_exact.c by
 * llm/scripts/host/build.sh (LLM_ENGINE=ext) and by that test.
 */
#include <llm.h>
static int llmx_sample_route(int site, float *logits, int n, const llm_params *p);
enum { LLMX_SAMPLE_SITE0 = __COUNTER__ };
#define sample_token(a, b, c) LLMX_SAMPLE_##a, b, c)
#define LLMX_SAMPLE_float llmx_stable_sample_token(float
#define LLMX_SAMPLE_logits llmx_sample_route(__COUNTER__, logits

#define kuLaunchKernel llmx_launch_hook
#define kuModuleGetFunction llmx_getfn_hook
#define kuModuleLoad llmx_modload_hook
#define kuFuncGetAttribute llmx_fattr_hook
#define kuOccupancyMaxActiveBlocksPerMultiprocessor llmx_occ_hook
#define kuCtxDestroy_v2 llmx_ctxdestroy_hook
#define llm_load llmx_engine_load
#define kuFuncSetAttribute llmx_unhooked_kuFuncSetAttribute
#define kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags \
    llmx_unhooked_kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
#define kuOccupancyMaxPotentialBlockSize llmx_unhooked_kuOccupancyMaxPotentialBlockSize
#define kuOccupancyMaxPotentialBlockSizeWithFlags \
    llmx_unhooked_kuOccupancyMaxPotentialBlockSizeWithFlags
#define kuGraphAddKernelNode llmx_unhooked_kuGraphAddKernelNode
#define kuGraphKernelNodeSetParams llmx_unhooked_kuGraphKernelNodeSetParams

#include "../../libs/engine/src/llm.c"

#undef kuLaunchKernel
#undef kuModuleGetFunction
#undef kuModuleLoad
#undef kuFuncGetAttribute
#undef kuOccupancyMaxActiveBlocksPerMultiprocessor
#undef kuCtxDestroy_v2
#undef llm_load
#undef kuFuncSetAttribute
#undef kuOccupancyMaxActiveBlocksPerMultiprocessorWithFlags
#undef kuOccupancyMaxPotentialBlockSize
#undef kuOccupancyMaxPotentialBlockSizeWithFlags
#undef kuGraphAddKernelNode
#undef kuGraphKernelNodeSetParams
#undef sample_token
#undef LLMX_SAMPLE_float
#undef LLMX_SAMPLE_logits

/* Sampler routing: at least one call was routed, and the stable definition
 * exists with the type the x5090 sampler is exact against. */
enum { LLMX_SAMPLE_SITE1 = __COUNTER__ };
_Static_assert(LLMX_SAMPLE_SITE1 - LLMX_SAMPLE_SITE0 - 1 >= 1,
               "no call of sample_token() was routed: upstream changed the sampler");
_Static_assert(_Generic(&llmx_stable_sample_token,
                        int (*)(float *, int, const llm_params *): 1, default: 0),
               "sample_token() changed its signature in llm.c");
_Static_assert(_Generic(&rng_next, double (*)(void): 1, default: 0),
               "rng_next() changed in llm.c");
_Static_assert(_Generic(&argmax, int (*)(const float *, int): 1, default: 0),
               "argmax() changed in llm.c");
_Static_assert(_Generic(&sort_logit_indices, void (*)(int *, int, const float *): 1, default: 0),
               "sort_logit_indices() changed in llm.c");
_Static_assert(_Generic(&rng_state, uint64_t *: 1, default: 0), "rng_state changed in llm.c");

/* The real driver functions (kuda.h's prototypes were renamed above). */
CUresult kuLaunchKernel(CUfunction f,
                        unsigned int gridDimX, unsigned int gridDimY, unsigned int gridDimZ,
                        unsigned int blockDimX, unsigned int blockDimY, unsigned int blockDimZ,
                        unsigned int sharedMemBytes, CUstream hStream,
                        void **kernelParams, void **extra);
CUresult kuModuleGetFunction(CUfunction *hfunc, CUmodule hmod, const char *name);
CUresult kuModuleLoad(CUmodule *module, const char *fname);
CUresult kuFuncGetAttribute(int *pi, CUfunction_attribute attrib, CUfunction hfunc);
CUresult kuOccupancyMaxActiveBlocksPerMultiprocessor(int *numBlocks, CUfunction func,
                                                     int blockSize, size_t dynamicSMemSize);
CUresult kuCtxDestroy_v2(CUcontext ctx);
llm_engine *llm_load(const char *gguf_path, const char *cubin_path, int ctx);

/* Every hook must keep the type of the function it stands for. */
#define LLMX_SAME_TYPE(hook, real) \
    _Static_assert(_Generic(&(hook), __typeof__(&(real)): 1, default: 0), \
                   #hook " no longer has the type of " #real)
LLMX_SAME_TYPE(llmx_launch_hook, kuLaunchKernel);
LLMX_SAME_TYPE(llmx_getfn_hook, kuModuleGetFunction);
LLMX_SAME_TYPE(llmx_modload_hook, kuModuleLoad);
LLMX_SAME_TYPE(llmx_fattr_hook, kuFuncGetAttribute);
LLMX_SAME_TYPE(llmx_occ_hook, kuOccupancyMaxActiveBlocksPerMultiprocessor);
LLMX_SAME_TYPE(llmx_ctxdestroy_hook, kuCtxDestroy_v2);
LLMX_SAME_TYPE(llmx_engine_load, llm_load);
_Static_assert(_Generic(&kuLaunchKernel,
                        CUresult (*)(CUfunction, unsigned int, unsigned int, unsigned int,
                                     unsigned int, unsigned int, unsigned int, unsigned int,
                                     CUstream, void **, void **): 1,
                        default: 0),
               "kuLaunchKernel changed its signature in kuda.h");

/* 1: LLM_EXT_SAMPLER=stable (read by llm_load in llm_ext.inc) */
static int llmx_sampler_stable;
/* Calls made through llmx_sample_route since the last llm_load, by the
 * sampler that ran (llm_ext_sampler_calls, census summary). */
static unsigned long llmx_samp_x5090, llmx_samp_stable;

/* The exact sampler relies on IEEE semantics (NaN tests, signed zero, the
 * order of serial sums); -ffast-math and -ffinite-math-only void that, so
 * such a build always runs the stable sampler and the load line says so. */
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#define LLMX_SAMPLER_FORCE_STABLE 1
#else
#define LLMX_SAMPLER_FORCE_STABLE 0
#endif

#include "llm_hook.inc"
#include "llm_ext.inc"

/* The exact sampler; its fallback calls are the stable sampler. */
#define sample_token llmx_stable_sample_token
#include "llm_x5090.inc"
#undef sample_token

static int llmx_sample_route(int site, float *logits, int n, const llm_params *p)
{
    (void)site;
    if (llmx_sampler_stable || LLMX_SAMPLER_FORCE_STABLE) {
        llmx_samp_stable++;
        return llmx_stable_sample_token(logits, n, p);
    }
    llmx_samp_x5090++;
    return x5090_sample_token(logits, n, p);
}

void llm_ext_sampler_calls(unsigned long *x5090, unsigned long *stable)
{
    if (x5090)
        *x5090 = llmx_samp_x5090;
    if (stable)
        *stable = llmx_samp_stable;
}
