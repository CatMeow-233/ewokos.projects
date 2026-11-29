# projects/llm — 通用 GGUF 推理 + OpenAI 标准接口 移交文档

> 状态：host 全链已测；orin.nano 板上 `--gen`/`--selftest` 已测（经 gpud），decode 性能见 §4a；**`-s` HTTP 服务板测未完成**；改动已 commit、未 push。最后更新 2026-11-29。
> 前身：`projects/qwen`（Qwen3-4B 专用）+ `projects/llama`（Llama-3.2-1B 专用），两者已被本项目取代，**专用移交文档已移除**，板端基础设施事实并入本文 §4。
> 接手先读本文 + `projects/kuda`。

## 1. 这是什么

- **libllm**（`libs/engine`）：通用 GGUF dense 推理引擎。按 `general.architecture` 自动选择架构变体（rope 布局、QK-norm、qkv bias、fused 权重、norm+1、softcap、post-norms、chat 模板、EOS 集合），一套解码图跑多家族模型。KUDA → GA10B GPU。
- **llm**（`bin/llm`）：CLI。**默认直接进交互式 chat**（多轮历史、流式打印、exit/quit 退出、空行跳过）；**`-s` 启动 OpenAI HTTP 服务**（与 llm_server 同一份代码链入，`--port N` 默认 8080）；另保留 `--gen/--raw/--selftest/--turn/--prof` 等与 llama_llm/qwen_llm 同款用法，含 7 家族合成自检。
- **llm_server**（`bin/llm_server`）：独立 HTTP 服务二进制（同一 `llm_server.c`，`-DLLM_SERVER_STANDALONE` 包一层 main），对外提供 **OpenAI 标准接口**（`/v1/models`、`/v1/chat/completions`、`/v1/completions`），流式（SSE）与非流式都支持。同一份 C 源码经 `-DLLM_HOST -DKUDA_SIM` 可在 macOS/Linux host 编译，用于协议级验证。

自研驱动 API 命名为 **KUDA**，与 NVIDIA CUDA 商标独立，不 CUDA 源码兼容。cubin 内 `$__cuda_sm3x_*` 为 nvcc 内部 libdevice 符号（NVIDIA 产物，保留）。

## 2. 支持架构（arch_def 表，libs/engine/src/llm.c）

| arch | rope | 特有处理 | chat 模板 |
|---|---|---|---|
| llama | 交错对 + rope_freqs（llama3 缩放） | tied output 可选 | vocab 含 `<\|start_header_id\|>` → LLAMA3，否则 CHATML(llama2) |
| mistral | 交错对（无缩放） | sliding_window 截断 ctx | MISTRAL（`[INST]`） |
| qwen2 | NeoX | qkv bias、untied output.weight | CHATML |
| qwen3 | NeoX | per-head QK-norm | CHATML |
| gemma | NeoX | norm γ+1（上传时折叠）、embd×sqrt(E)、final softcap 30 | GEMMA |
| gemma2 | NeoX | gemma 全部 + post_attention/post_ffn norms + attn softcap 50 | GEMMA |
| phi3 | NeoX | fused attn_qkv、fused ffn_up([gate;up]) | PHI3 |

- 量化：Q4_K_M（Q4_K+Q6_K）/Q6_K/F32/F16/BF16（沿 libllmgguf 反量化 GEMV，逐 block 在线反量化）。
- 维度约束：E、FF、QD 须 %256（GEMV kernel 约束）。
- **gemma 系 head_dim=256 > GQA_MAX_HD=128**：attention 落到 legacy 1-thread-per-head 路径，**正确但慢**（推断，未上板计时）。
- ctx 默认 cap **2048**（KV fp32 显存约束，`--ctx` 可覆盖）；mistral 再按 sliding_window 收紧。
- tokenizer：libllmtok 统一 gpt2 BPE + SPM unigram；specials 原子匹配；llama3 系 digits3 切分；EOS 由 arch_def eos_marks 经 vocab 精确解析（如 `<|eot_id|>`/`<end_of_turn>`/`<|endoftext|>`）。
- 采样：temp≤0 贪心；否则 /T + top_k/top_p + xorshift64*（seed 0 → 固定金种子）。stop 字符串采用 hold-back 缓冲（保留 max_stop-1 字节），命中截断并 finish_reason=stop。
- 基准模型规格（已测）：**Llama-3.2-1B-Instruct Q4_K_M**（0.74GiB）16L/E2048/FF8192/32q:8kv/hd64/vocab128256，tied embd，rope_scaling llama3（factor32/high4/low1/orig8192），bos 128000、eos 128009 `<|eot_id|>`；**Qwen3-4B-Instruct-2507 Q4_K_M**（2.5GB）36L/E2560/FF9728/32q:8kv/hd128/vocab151936。

## 3. 代码地图

| 位置 | 内容 |
|---|---|
| `libs/gguf` | GGUF v3 解析 + 反量化（自 llama 项目通用化，去掉模型专属校验器） |
| `libs/tok` | 统一 tokenizer（gpt2 BPE + SPM），chat 模板渲染在 engine 内 |
| `libs/engine` | **通用引擎 llm.c**：arch_def / cfg_read / weights_bind+upload / step / forward_batch / double 参考实现 / 采样 / generate / llm_chat |
| `include/llm.h` | 对外 API：llm_load/llm_free/llm_chat/llm_complete/llm_step/llm_batch/llm_ref_forward |
| `bin/llm` | CLI：默认交互式 chat / `-s` HTTP 服务 / --gen / --raw + 7 家族×{F32,量化} 合成自检（合成 GGUF 生成器内置） |
| `bin/llm_server` | OpenAI HTTP 服务（详见 §5） |
| `scripts/run_sim_selftest.sh` | host KUDA_SIM 编译 + 312 项自检（真 nvcc cubin + fatbin 双 loader） |
| `scripts/build_host_server.sh` | host 编译 llm_server（shim + 真 tinyjson/mstr 源码） |
| `scripts/test_openai.sh` | 协议回归 13 项（urllib） |
| `tests/host/shim` + `vfs_shim.c` | host 兼容层（ewokos_config.h / vfs_readfile） |
| `projects/kuda/libs/kuda/ops` | 算子核（单源：nvcc 出 cubin，`-DKUDA_SIM` 出 C 孪生）。llm 专用：`attention_decode_gqa_sc`（attn softcap，gemma2）、`attention_decode_gqa3`（每 KV 头一个 block）、`argmax_f32`（设备端贪心）、`gemv_an.cu`（add+norm / silu×mul 并入 GEMV 的融合核，见 §4a）|

产物名与 qwen/llama 项目不冲突：`libllmgguf.a / libllmtok.a / libllm.a`，头文件 `gguf.h / tok.h / llm.h`。

## 4. 关键设计

1. **flag 驱动而非 if-arch 散落**：arch_def 一行描述一个家族；weights_bind 按 flag 拼张量后缀；fused 权重（phi3 attn_qkv / ffn_up）用**共享 tensor_info + row0 偏移的 shadow 指针**，零拷贝复用同一块显存。
2. **gemma norm γ+1 上传时折叠**：host 端 F32 加 1 后再 HtoD，kernel 无需感知；double 参考实现同样 +1，保证对拍口径一致。
3. **softcap 分两级**：attn softcap 走新 kernel `attention_decode_gqa_sc`（仅在需要时加载）；final logits softcap 在 DtoH 后 host 端 tanh（每 token 一次，开销可忽略）。
4. **每进程一个模型**（沿 qwen/llama 约定）；llm_free 完整释放显存/stream/module/ctx，可同进程换载。GPU 属主一次一个；板上如有 gpud 常驻服务，libkuda GA10B 后端经 libga10br 与其对接（沿用现状，未改动）。
5. **对拍体系**：引擎内置 double 精度参考 forward（含全部架构变体），合成自检覆盖 logits（tol 2e-3）、batch==incr（1e-5）、argmax 一致。

### 板端基础设施事实（已测，原 qwen/llama 移交结论并入）

6. **GPU 高地址 DMA 池（block 1）**：BSP `find_memory_pool` 强制 DMA32（<4GB，xHCI/DCE 32 位 DMA 可达范围）；Orin DRAM 从 0x80000000 起，低区装不下大模型。GA10B 经 GMMU 64 位翻译无 DMA32 约束 → `gpu_dma_size` 池从 >4GB carve，注册为 dma block 1（shared，VA=DMA_END）；xHCI/DCE 仍用 block 0（64M）。conf 在 `machines/nvidia/orin.nano/system/etc/basic/kernel/kernel.conf`（2026-11-25 用户改为 **4000M**，原 3584M）。坑：`memory_exclusions` 在 GPU 池 `phy_base=0`（未预留）时会吞掉低池搜索 → 必须 guard `phy_base!=0`。
7. **nfsfsd readahead**：libc `fread` 直通 `read()` 无缓冲（`setvbuf` 空 stub）；GGUF 元数据海量小读若每读 1 RPC 极慢。per-node 1MB 窗口（小读缓存 / ≥256KB 直通 / 写失效）→ ~6.5MB/s。
8. **GMMU 表池 4096**：4KB 小页每 2MB VA = 1 PTE 表，大模型需 >1024 表 → `kuMemAlloc` OOM。扩到 4096（表占池 16MB）。
9. **量化权重常驻 + fp32 KV**：fp32 权重装不下；保持 Q4_K/Q6_K 块态，GEMV 在线反量化（一线程一行）。KV fp32，全量 ctx 不可行 → cap 2048。
10. **GGUF q/k 交错 rope 布局（根因，已测）**：GGUF `attn_q`/`attn_k` 按 ggml 交错布局存储（每头 `deq[2j]=HF[j]`、`deq[2j+1]=HF[half+j]`，HF 原版权重对拍 cos=0.997）；`attn_v`/`attn_output`/`ffn_*` 标准布局。llama/mistral 必须用交错对 rope（`rope_scaled`），llama3 频率再除 `rope_freqs.weight[j]`。用错 NeoX split-half 是退化生成的根因。
11. **板端 decode 早期基线（已测 2026-11-25，Llama-3.2-1B Q4_K_M）**：进程内无桌面 40.33 tok/s；gpud 无桌面 34.74；gpud+GPU 桌面 35.98。Qwen3-4B Q4_K_M 板上 ~2.6 tok/s。此后的优化与现值见 §4a。

## 4a. 板端 decode 性能（Orin Nano / GA10B，经 gpud）

基准：Llama-3.2-1B-Instruct Q4_K_M，`--gen --prompt Count_from_1_to_30_separated_by_commas. --temp 0`。短基准 23 prompt + 64 gen；长上下文加 `--ignore-eos --tokens 1000`。

**历史增量构建值（已测 2026-11-27，gpud 无其它客户端）**：短基准 **99.3 tok/s**（≈10.07 ms/步），1000 token **92.2 tok/s**。2026-11-29 查明该数值依赖 `f93e2466e` 之前的陈旧 `libewoksys` 对象，不能由同一源码树的干净重建复现，不再作为 clean-build 对照基线。

**Qwen3-4B-Instruct-2507 Q4_K_M（已测 2026-11-27，gpud65，桌面安静、decode 期间无其它 gpud 客户）**：同基准 prompt。融合移植前（llm65+ops65）短基准（22 prompt + 64 gen）**27.01 tok/s**、1000 token **24.89 tok/s**。移植后（llm66+ops66）相邻 A/B/A：短 **27.91 / 27.51（对照）/ 27.92**（**+1.5%**，三轮文本 md5 一致）；1000 token **25.21 对 24.88（对照）**（**+1.3%**，尾部文本 md5 一致）；prefill 746→712 ms。Llama 回归 **99.20 tok/s**，全文 md5 `51fb995d…` 与基线逐字节一致。输出正确（1–30 计数；长测过 EOS 后继续生成，同 Llama 行为）。KV fp32 ctx2048 ≈604 MB + 权重 2.32 GiB，总 ~3 GiB 在 4000M GPU 池内。NFS 加载 ~6.5–8 min/次。§4.11 的 ~2.6 tok/s 为优化前旧基线，已被取代。

| 优化 | 提交 | 板测 |
|---|---|---|
| 设备端贪心 argmax（只回传 4 字节）+ Q4/Q6 GEMV 调形 | projects `7a5cf239` | 短 92.5 → 96.3 |
| `attention_decode_gqa3`：每 KV 头一个 block，K/V 行整组只取一次 | projects `9c97bf87` | 注意力 0.245 → 0.104 µs/位置/层；1000 token +10%，短基准不变 |
| launch 信号量睡眠前自旋 20 ms（原 4 ms，长上下文每次排空多付 1 ms 轮询） | machines `1e3d07e6` | 1000 token +12.4% |
| 客户端 `kuLaunchKernel` 打包瘦身（参数窗上栈、核 id 缓存） | projects `577f1de3` | 打包 150 → 85 µs/步；短 96.9 → 97.4 |
| 算子融合：残差加 + RMS norm 并入 QKV GEMV；add + norm + gate/up + silu×mul 并为一次 launch（每层 8 → 5 次） | projects `736d3f34` | 短 97.3 → 99.3（+2.1%）；1000 token 90.57 → 92.24（+1.8%） |
| 融合核移植 Qwen3：KMAX 2560 变体 + qk_norm 走 cs=NULL + mixed warp 上限解除（每层 ~11 → 8 次） | projects `643b87b0` | Qwen 短 27.5 → 27.9（+1.5%）；1000 token 24.88 → 25.21（+1.3%）；Llama 99.2 无回归、md5 一致 |

以上各项 A/B 输出逐字符一致（短 md5 `51fb995d…`，长 md5 `2ed03217…`）。

**2026-11-29 clean-build 退化根因与修复（已板测）**

- 根因：`f93e2466e` 将 `ipc_call()` 的首次忙/未返回重试直接改为 500µs 起步的睡眠退避。gpud 是 single-task 服务，批量 launch RPC 的短等待因此被 tick 量化，GPU 核耗时不变但提交间隙增大。旧 `llm66` 的反汇编是首次重试立即继续，干净构建的 `llm83` 则含 `usleep`，证实旧高性能来自未随源码重编的 `libewoksys`。
- 修复：`ipc_call()` 先 64 次快速轮询，再至多 2048 次 `sched_yield()`，持续冲突后仍进入原有指数睡眠退避；不恢复无界忙等，不改 GPU/DMA/信号量路径。
- 同一 gpud、`ops66.cubin`、相邻 `llm83 → llm84 → llm83 → llm84`：decode **92.08 / 97.82 / 90.83 / 97.04 tok/s**；prefill **218 / 191 / 217 / 192 ms**。修复版两轮均值 97.43，对照两轮均值 91.46，提升 6.5%。四轮输出均为正确的 1–30 计数且文本一致。
- `llm83`/`llm84` 的符号对照只有 `ipc_call` 与 `ipc_call_wait` 大小变化；host 合成自检 312/0。Qwen 与 1000-token 路径本轮未测，不外推。

**2026-11-29 FFN 归一化统计融合（已板测）**

- `an_build<true>` 在写回归一化 x 时同步生成每 32 元素的 sum/max；有序 8-lane `__shfl_sync` 保持原浮点累加顺序，量化 amax 改用 8-lane xor shuffle。移除独立 X/M 扫描、QS 共享数组及两道 `__syncthreads`，两个 FFN 核的 SASS `BAR.SYNC` 5 → 3；QKV 的 `an_build<false>` 生成代码不变。
- 当前源码重建的 host 合成自检对 `ops66`/`ops69` 均为 312/312；独立 C 参考测试在 K=2048/2560 各 1000 轮逐比特一致，ASan/UBSan 无错误。host 自检不执行 GPU-only 分支，正确性以板测为准。
- 同一启动周期、同一 `llm86`，短基准按 `ops69 → ops66 → ops69` 相邻 A/B/A：decode **99.24 / 98.24 / 99.04 tok/s**，prefill **193 / 190 / 190 ms**。候选两轮均值 99.14，对照 98.24，提升约 0.9%；三轮均输出正确的 1–30 计数且文本一致。
- Llama 1000-token 相邻 A/B（`ops66 → ops69`）：decode **91.28 → 92.47 tok/s**（+1.3%），prefill **190 → 187 ms**；均生成 1000 token，过 EOS 后继续输出，全文逐字符一致。Qwen3-4B 本轮未测，不外推。

**融合核（`gemv_an.cu`）**

- `q4k_gemv3r_rope_an` / `q4q6k_gemv3r_rope_an`：每个 block 在共享内存里重建归一化后的 x，分块与运算顺序同 `add_rmsnorm`（256 线程），block 0 负责写回残差和 s，随后进入原 Q4/Q6 GEMV 主体。
- `q4k_ffn_an`：同样重建 x，一个 warp 负责同一 16 行组的 gate 与 up 两行，末尾直接写 `silu(gate)*up`。
- 约束：K ≤ 2048 且 %256，指针 16 字节对齐，packed 权重布局；不满足、`--prof` 开启或 cubin 里没有这些核时，引擎自动走原来的分离路径。
- `*_an_2560` 变体（模板 KMAX=2560，2048 变体 codegen 不变）：覆盖 E=2560 的 qwen3 类模型，按 E 自动选择，旧 cubin 无变体时回退分离路径。qk_norm 模型传 cs=NULL 跳过核内 rope，per-head norm 与 rope_qk 保持分离 launch（顺序：融合 QKV → qk_norm → rope_qk）。mixed Q4/Q6 核按 block 静态分割 Q/K 与 V，需全部 warps 驻留（qwen3 需 384），原 192 上限解除。
- 配套上限：`KUBIN_MAX_KERNELS` 40 → 64（cubin 现 46 个核）、`KUDA_SIM_MAX_PARAMS` 16 → 32（新核 17 个参数）。**gpud 链接同一份 `cubin.h`，必须同代重编**，旧 gpud 会拒收当前 cubin。

**每步预算（已测，短基准，gpud prof）**

- GEMV 占 ≈90%：FFN gate/up 16×221 µs，lm_head（Q6_K，215 MB）≈2.2 ms，down / o-proj / QKV 其余。
- 注意力 16×21 µs；每次 launch 的 GPU 固定成本 ≈5.5 µs，现约 84 次/步。
- 各 GEMV 已在内存总线（≈102.4 GB/s）的 85–97%：FFN ≈85 GB/s，lm_head ≈97 GB/s。每步权重读取量约 805 MB，按满带宽折算下限约 7.9 ms/步（推断）。

**已证伪、不必重试（均已测）**

- GEMV 数字表前导段外提：整段只占 3.6–5.3 µs/launch，上限 +2.2%。
- K 步设备端 token 回馈：约 +0.3%。
- GR 状态方法只发一次：8000 次探针 launch 44179 vs 44310 µs，无差别。
- 建表期间预读首批权重以重叠权重流：重复读不命中缓存，短基准 99.4 → 91.4（预读 1 个超块）/ 90.7（2 个）。

**同步阶段余量（推断）**：FFN 融合核已由 5 道 `BAR.SYNC` 降至 3 道且保持上述逐位测试；继续合并剩余同步阶段尚未实现或验证。

**板测方法**

- A/B 必须同一 gpud、相邻运行、桌面安静；gpud 起来后的第一次运行偏低（95.9 对 97.3），不计入。
- 逐核耗时：`devcmd /dev/gpu prof reset|on` → 运行 → `prof dump|off`；prof 会拉低 tok/s，且引擎在 `--prof` 下不走融合路径。
- 板上 `--selftest` 须在可写目录（如 `/tmp`）执行，会生成合成 GGUF。真 GPU 上为 273 过 / 39 败，39 项全是量化模型的 `batch==incr`（绝对容差 1e-5），融合前后相同，属容差问题而非回归。
- 模型从 NFS 加载约 3–3.5 分钟/次。

## 5. llm_server 设计

- 路由：`GET /v1/models`；`POST /v1/chat/completions`、`POST /v1/completions`；OPTIONS CORS 预检；其余 404。错误体 `{"error":{message,type,code}}`。
- 参数：messages（≤64 条，content 支持 string 或 parts 数组）、prompt、temperature/top_p/top_k/seed、max_tokens（兼容 max_completion_tokens，默认 512）、stop（string 或 array ≤8）、stream。
- 非流式：HTTP/1.0 + Content-Length + 连接即关；流式：HTTP/1.1 `text/event-stream`，chat 首 chunk 仅 role，随后 delta.content，末尾 finish_reason chunk + `data: [DONE]`。usage 三字段齐全。
- 并发：每连接 pthread；推理全局互斥（**请求串行执行**，单 GPU 属主）。客户端断连 → send 失败 → 生成回调 abort。
- **tinyjson 规避（未改系统库）**：系统 tinyjson 序列化器字符串转义未实现、解析器对畸形输入会死循环且不识别负数。llm_server 本地实现：① 自写 sb_t + 全转义 JSON 字符串输出；② 请求体 `\uXXXX`（含代理对）预处理为 UTF-8；③ 严格递归下降解析器（深度≤64）构建 tinyjson var 树，下游仍用 tinyjson getter。
- host 兼容：`LLM_HOST` 分支处理 `sin_addr.s_addr`、SO_REUSEADDR、SIGPIPE 忽略。**EwokOS 无 SO_REUSEADDR 定义**，板端重启服务是否受 TIME_WAIT 影响属推断项，板测确认。

## 6. 测试结果（全部已测，host；板端见 §4a）

| 项 | 结果 |
|---|---|
| 合成自检（7 家族 × F32/量化 × 21 检查 + 长序列 G=4 × 18，cubin+fatbin） | **312 / 0** |
| 真模型对拍：Llama-3.2-1B chat "2+2=" | "4."，20 prompt/2 gen，与 llama_llm 一致 |
| 真模型对拍：Qwen3-4B chat | "2 + 2 = 4."，18/8，与 qwen_llm 一致 |
| llama 采样（temp0.8/top-k40/seed42）/ stop "5" / 多轮 --turn | 连贯 / finish=stop / "Your name is Alice." 均正确 |
| 默认交互式 CLI（真模型，管道输入） | "4." → "Bob."（历史保持）、空行跳过、exit 退出 |
| `llm -s` 合并二进制服务 | /v1/models + chat 非流式 "4" + SSE 流式 role/content/finish/[DONE] 均正确 |
| kuda 全回归（ops/api/orin/bench/mini_llm/qwen/llama） | 全绿（28/338/163/18/23+21/57/42×2/42×2） |
| tokenizer 回归 | 59/57/22 |
| 真模型 host SIM 对拍（Qwen3-4B，step 对 double 参考，22 位置） | max_diff ≤1.7e-4，argmax/top5 全一致；chat 贪心输出 "1,2,3,4," 正确 |
| sim 后端 WHOLE_LAUNCH 索引复位（backend_sim.c，修复既有缺陷） | 修复前 argmax 孪生继承上一核 blockIdx/threadIdx 残值早退 → host 贪心恒 token 0；仅 host 受影响，GPU 无涉 |
| OpenAI 协议 battery（test_openai.sh，13 项） | **13/13**（含中文 \u 提示、stop、多轮、畸形 JSON 400、早断连存活） |
| OpenAI Python SDK 2.41.1 | models.list / chat 非流式+流式 / completions / 中文 全通 |

SDK 测试注意：本机 `NO_PROXY` 含 `[::1]` 会使 httpx 报 InvalidURL，需 `http_client=httpx.Client(trust_env=False)`（环境问题，非服务端）。

## 7. 构建与用法

```sh
# 板端交叉编译（产物入 system/build_aarch64/orin.nano/rootfs/bin/{llm,llm_server}）
make -C projects/llm HW=orin.nano ARCH=aarch64

# host 自检 / 协议测试
projects/llm/scripts/run_sim_selftest.sh
projects/llm/scripts/build_host_server.sh
projects/llm/scripts/test_openai.sh

# CLI（host sim 或板端同参）
llm model.gguf --cubin ops.cubin                 # 默认：交互式 chat（多轮）
llm model.gguf --cubin ops.cubin -s --port 8080  # OpenAI HTTP 服务
llm model.gguf --cubin ops.cubin --gen --prompt "..." [--ctx N --temp T --top-p P --top-k K --seed S --stop STR --prof]

# 独立服务二进制（与 llm -s 等价）
llm_server model.gguf [ops.cubin] [--port 8080] [--ctx N]
curl http://HOST:8080/v1/chat/completions -d '{"messages":[{"role":"user","content":"2+2=?"}],"stream":true}'
```

## 8. 板测状态

1. 已做：NFS（/Users/tony/work/nfs-orin）staging `llm`、gpud、cubin、Llama-3.2-1B Q4_K_M GGUF；板上 `llm --gen` 与 `--selftest`（结果见 §4a）。
2. 未完成：板上 `llm model.gguf -s --port 8080`（或独立 llm_server），host 经板 IP curl 非流式/流式/断连/重启（验证 EwokOS socket/pthread/TIME_WAIT 行为）。
3. 已做：Qwen3-4B 在当前 cubin 下换载复测（2026-11-27，长短上下文性能见 §4a）。

风险点（推断）：EwokOS accept/pthread 语义按 httpd 模式实现但未实测；SO_REUSEADDR 缺失影响服务重启；gemma 系慢路径耗时未计。

## 9. 未决事项

- 提交均未 push（等用户指示）。
- 板上固化镜像里的 gpud 早于当前 cubin 格式上限，测试时用 NFS 上同代编译的 gpud 替换；更新镜像需另行安排。
- `-s` HTTP 服务板测未完成。
- 板上 `batch==incr` 自检容差（1e-5 绝对值）对量化模型在真 GPU 上过严，待定是否放宽。
- gemma/gemma2/phi3/mistral/qwen2 仅合成自检，未用真模型验证（本机无对应 GGUF）。