/*
 * mock_ctl.h - 測試程式用來檢查假驅動內部狀態的介面。
 * 只用 C 的基本型別，所以測試程式可以同時引入 kuda.h 而不衝突。
 */
#ifndef MOCK_CTL_H
#define MOCK_CTL_H

/* 把假驅動恢復成剛啟動的狀態（計數器歸零；測試之間呼叫）。 */
void mock_reset(void);

/* cuCtxSetCurrent 被呼叫（且綁定非 NULL）的總次數。 */
int mock_set_current_calls(void);

/* 「呼叫的執行緒沒有目前 context，或 context 已失效」而被假驅動拒絕的次數。 */
int mock_no_context_errors(void);

/* 讀回時，另一條 stream 上還有沒執行的發射：代表讀到的可能是舊資料。 */
int mock_stale_reads(void);

/* 排進預設 stream／其他 stream 的發射次數。 */
int mock_launches_default(void);
int mock_launches_other(void);

/* 還沒釋放的裝置記憶體塊數、還沒卸載的模組數、primary context 的引用計數。 */
int mock_live_allocs(void);
int mock_live_modules(void);
int mock_primary_refcount(void);

/* cuCtxSynchronize 被呼叫的次數；primary context 被建立過幾次。 */
int mock_ctx_synchronize_calls(void);
int mock_contexts_created(void);

/* Launches queued on any stream and not yet executed (0 right after a
 * cuCtxSynchronize). */
int mock_pending_launches(void);

/* Calls of cuFuncGetAttribute / cuOccupancyMaxActiveBlocksPerMultiprocessor
 * that reached the mock (whatever they returned). */
int mock_func_attr_calls(void);
int mock_occupancy_calls(void);

/* Register count the mock reports for the kernels it knows. */
#define MOCK_REGS_INC_U32 16
#define MOCK_REGS_ADD_U32 24
#define MOCK_REGS_NOOP    32

/* Launches of the permissive-mode no-op kernel (MOCK_CUDA_ANY_KERNEL=1).
 * Cumulative for the whole process: mock_reset does not clear it. */
int mock_noop_launches(void);

/* Make the current primary context fail like the official driver after an
 * "unspecified launch failure": from now on every call that needs this
 * context returns CUDA_ERROR_LAUNCH_FAILED (719).  A primary context created
 * later (refcount back to zero, then retained again) starts clean. */
void mock_make_sticky_719(void);

/* cuLaunchKernelEx calls that carried
 * CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 1, and whether the
 * most recent accepted launch (either entry point) carried it.  The kernels
 * "x_q4k_mv", "x_q6k_mv", "x_attn_split" and "k3_prepack" are distinct
 * handles that run the inc_u32 body.  MOCK_CUDA_PDL_REFUSE=1 makes an
 * attributed cuLaunchKernelEx return CUDA_ERROR_NOT_SUPPORTED (801),
 * MOCK_CUDA_PDL_REFUSE=2 makes it return CUDA_ERROR_INVALID_VALUE (1). */
int mock_launches_pdl(void);
int mock_last_launch_pdl(void);

/* Undo mock_make_sticky_719 on the current primary context (unit test only:
 * the official driver has no way back from 719). */
void mock_clear_sticky(void);

#endif /* MOCK_CTL_H */
