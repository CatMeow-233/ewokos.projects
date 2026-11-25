# Qwen3-4B on Orin Nano — 移交文档

> 状态：baseline 已提交（**未 push**），板上生成已验证。最后更新 2026-11-25。
> 接手先读本文 + `projects/kuda`（推理运行时）+ `machines/nvidia/orin.nano/docs/ga10b-3d-handover.md`（GPU 驱动）。

## 1. 这是什么

在 EwokOS / Orin Nano（GA10B GPU，8GB LPDDR5）上跑 **Qwen3-4B-Instruct-2507 Q4_K_M**（unsloth GGUF，2.33GiB）推理。模型、测试二进制、cubin 全部经 **NFS** 从主机加载，板端无需持久存储。

- **已测**：中文/英文 prompt 均生成正确、身份正确、停于 `<|im_end|>`；decode **~2.6–2.8 tok/s**；qweninfo 模型校验 28/28。
- **推断**：带宽理论上限 ~29 tok/s（68GB/s ÷ 2.33GB/token），当前 11× 差距，瓶颈见 §8。
- 自研驱动 API 命名为 **KUDA**（`kuInit`/`KUdeviceptr`/`KUDA_SUCCESS`），与 NVIDIA CUDA 商标独立，**不 CUDA 源码兼容**。cubin 内 `$__cuda_sm3x_div_rn...` 是 nvcc 内部 libdevice 符号（NVIDIA 产物，非自研，保留）。

## 2. 数据流

```
主机 ~/work/models/*.gguf ──NFS(MCP nfs_server)──> 板 /mnt/nfs2
  qwen_llm:
    libgguf 解析 GGUF v3 (元数据+张量目录)
    逐张量 kuMemAlloc + kuMemcpyHtoD ──> ga10b block1 高地址 DMA 池 (>4GB)
    解码图 (每 token):
      emb row(q6k_row) →
      [ rmsnorm → q/k/v 量化GEMV → per-head QK-norm → rope_neox(pos)
        → KV write → attention_decode_gqa(plen) → o GEMV → 残差
        → rmsnorm → gate/up GEMV → silu → mul → down GEMV → 残差 ] × 36
      → rmsnorm → lm_head GEMV(复用 token_embd, tied) → argmax
    libbpe decode → 文本
```

Qwen3 架构要点（config.json 已验）：36 层 / hidden 2560 / FF 9728 / **GQA 32q:8kv** / head_dim 128（q_proj 输出 4096≠hidden）/ vocab 151936 / ctx 262144 / rope_theta 5e6 / rms_eps 1e-6 / **tie_word_embeddings=true（无 output.weight）** / **不加 BOS**（`add_bos_token=false`，模板以 `<|im_start|>` 开头）。共 398 张量。

## 3. 代码地图

| 位置 | 内容 |
|---|---|
| `projects/qwen/libs/gguf` | GGUF v3 解析 + Q4_0/Q8_0/Q4_K/Q6_K/F16/BF16 反量化 + Qwen3-4B 校验器 |
| `projects/qwen/libs/bpe` | byte-level BPE + tokenizer.json 正则等价预切分 + unicodedata L/N 表 + ChatML |
| `projects/qwen/bin/qweninfo` | 模型校验 CLI（`--kv/--tensors/--no-sample/--sample N`） |
| `projects/qwen/scripts` | `fetch_model.sh`（sha256 校验下载）、`gen_bpe_fixtures.py`（金标准 fixture） |
| `projects/qwen/tests/host` | test_gguf（910）、test_bpe（56，对真 HF tokenizer） |
| `projects/kuda/libs/kuda` | KUDA driver API + cubin/fatbin loader + QMD v3.0 + sim 后端 + GA10B 硬件后端 |
| `projects/kuda/libs/kuda/ops` | 单源算子（.cu，nvcc+sim 双编译）：含 q4k/q6k_gemv、q4k/q6k_row、rope_neox、attention_decode_gqa |
| `projects/kuda/bin/qwen_llm` | Qwen3 dense 推理运行时（`--gen/--selftest/--ctx/--tokens/--system/--raw`） |
| `projects/kuda/tests` | qwen_ops_test（56）、run_sim_tests.sh（全回归） |
| `machines/.../libs/ga10b` | `GA10B_DMA_BLOCK=1`、`GA10B_MM_MAX_TABLES=4096` |
| `machines/.../kernel/bsp/hw_info_arch.c` | GPU 高地址池预留（find_memory_pool floor/limit） |
| `machines/.../efi/Makefile` | nfsfsd 入 bring-up ramfs；`KUDA_CUBIN_DIR` |
| `kernel/kernel/` | `gpu_dma_size` conf + `sys_info.sys_dma_gpu` + dma_init block1 |
| `system/network/drivers/nfsfsd` | NFSv3 客户端 + per-node 1MB readahead |

## 4. 关键设计决策与根因（均已测）

1. **GPU 高地址 DMA 池（block 1）**：BSP `find_memory_pool` 强制 DMA32（<4GB，限定 xHCI/DCE 32 位 DMA 可达范围）；Orin DRAM 从 0x80000000 起，低区装不下 3.5G。GA10B 经 GMMU 64 位翻译无 DMA32 约束 → 新增 `gpu_dma_size=3584M` 池从 >4GB carve，注册为 dma block 1（shared，VA=DMA_END）；xHCI/DCE 仍用 block 0（64M）。
   - **坑**：`memory_exclusions` 在 GPU 池 `phy_base=0`（未预留）时 `ADD_EXCL(0, 3.5G)` 会吞掉低池搜索 → 必须 guard `phy_base!=0`。
2. **nfsfsd readahead**：libc `fread` 直通 `read()` 无缓冲（`setvbuf` 是空 stub）；GGUF 元数据 45 万小读若每读 1 RPC ≈ 7 小时。per-node 1MB 窗口（小读缓存 / ≥256KB 直通 / 写失效）→ 6.6MB/s。
3. **GMMU 表池 4096**：4KB 小页每 2MB VA = 1 PTE 表，3GB 需 ~1500 > 原 1024 → `cuMemAlloc` OOM。扩到 4096（表占池 16MB）。
4. **fp32 KV + ctx cap 2048**：全量 ctx 262144 的 KV = 77GB 不可行；默认 cap 2048（~0.6GB），`--ctx` 可覆盖。
5. **量化权重常驻**：fp32 权重 16GB 装不下；保持 Q4_K/Q6_K 块态，GEMV 在线反量化（`q4k_gemv`/`q6k_gemv`，一线程一行，无 smem/local）。

## 5. 构建与测试

**host（无需 GPU/工具链）**
```sh
cd projects/kuda && sh tests/run_sim_tests.sh        # 全回归: mini_model/api/orin/kudabench/mini_llm/qwen_ops/qwen_llm
cd projects/qwen/tests/host && make run              # test_gguf 910 + test_bpe 56
```
**cubin（VM nvcc sm_87，OrbStack debian + Rosetta）**
```sh
cd projects/kuda && sh scripts/build_cubins.sh       # 重建 cubin/ops.cubin/.fatbin
```
**交叉编译（orin.nano）**
```sh
make -C projects/qwen HW=orin.nano ARCH=aarch64
make -C projects/kuda/libs HW=orin.nano ARCH=aarch64
make -C projects/kuda/bin/qwen_llm HW=orin.nano ARCH=aarch64
```
**BPE 金标准 fixture**（需本地 `pip install tokenizers transformers` + 模型目录 tokenizer.json）
```sh
python3 projects/qwen/scripts/gen_bpe_fixtures.py
```

## 6. 部署与板测

**模型资产（仓库外）**：`~/work/models/qwen3-4b-instruct-2507/`（`fetch_model.sh` 下载，sha256=3605803b...）。
**NFS 导出**：`~/work/nfs-orin/`（model.gguf 硬链接 + qwen_llm/qweninfo/ops.cubin/ops.fatbin）。重 build 后需重新 cp 二进制到此目录。

**NFS 服务器**（board-pxe MCP 内置自研 NFSv3，非 macOS nfsd）：
```
nfs_server {"action":"set","export":"/Users/tony/work/nfs-orin","readonly":true}
nfs_server {"action":"start"}
```
配置存 `~/work/pxe/pxe/nfs-server.conf`。**并行会话会把 export 改回 tftp——板测前确认/切回。**

**板测命令**（rig 见 `reference-orin-test-rig`；PXE 网络 en7=192.168.8.1，板 DHCP 192.168.8.42）：
```
pico_reset → autoboot.py login
/bin/ipcserv /drivers/nfsfsd /mnt/nfs2 192.168.8.1:/Users/tony/work/nfs-orin
/mnt/nfs2/qweninfo /mnt/nfs2/model.gguf
/mnt/nfs2/qwen_llm /mnt/nfs2/model.gguf /mnt/nfs2/ops.cubin --gen "..." --tokens 16
```
- cubin 走 NFS 显式路径，**无需重打 ramfs**（ramfs 只需 kernel+nfsfsd+ga10b 固件）。
- ramfs 重 pack：`make -C machines/.../efi initramfs INITRAMFS_MB=32`（16MB 会满）。

**串口坑（已测）**：
- 长命令 + 中文经串口 RX overrun 截断（路径变 "/mnt"）→ `pico_gpio {"action":"set","tx_delay_us":20000}` + **纯 ASCII 命令**（中文 prompt 写进 NFS 脚本或改英文）。
- EwokOS **无 sh 脚本执行器**（/bin 无 sh）→ 直接跑二进制，别 `sh xxx.sh`。
- **同功率周期第二个 GPU 进程 bring-up 失败** → 每个 GPU app 前 `pico_reset`。

## 7. 板上实测结果（2026-11-25）

| 项 | 结果 |
|---|---|
| qweninfo | 28/28 PASS（NFS 加载真模型） |
| 中文生成 | "你好！我是通义千问，一个专注于提供信息查询、内容创作和逻辑推理等服务的AI助手。"（25 tokens） |
| 英文生成 | "Hello! I'm Qwen, a large-scale language model developed by Alibaba Cloud"（16 tokens） |
| 权重上传 | ~9 min（NFS 3MB/s，100Mbps USB LAN + uncached memset/memcpy） |
| prefill | 336 ms/token |
| decode | 387 ms/token ≈ **2.6 tok/s** |

## 8. 已知限制与下一步

**性能差距（推断瓶颈，待验）**：2.6 vs 理论 29 tok/s。
- **GMMU 4KB 页 TLB thrash**：570K 页 working set，GPU TLB 覆盖小 → 频繁 page walk。**下一步：64K/128K 大页**（PTE 数降 16–32×，ga10b_mm.h 已有 big-page 编码基础）。
- **GEMV 延迟受限**：一线程一行顺序读块，占用率/ILP 低。**下一步：warp 级并行 + 向量化加载**。
- 上传路径每 alloc `memset` 全量清零（权重随即覆盖，浪费）→ 可跳过。
- KV fp32 → fp16 可省半带宽/内存；更长 ctx 需大页+fp16 支撑。

**其它限制**：
- 同功率周期第二 GPU 进程需 reset（GR reuse 路径未修，见 ga10b-3d-handover）。
- 并行会话共享树：共享 SDK `rootfs/bin` 会被清理；NFS export 会被改回 tftp；提交前核对 diff 归属，勿扫入其半成品。
- `g3dtest` 因 nvcompiler 拆分（nv_pglc.c→.cpp）Makefile 失效，当前用旧 .o 重链恢复（未修源码）。
- cubin 内 NVIDIA nvcc 内部符号含 "cuda" 字样，属编译器产物，保留。

## 9. 提交记录（均未 push）

| 仓库 | HEAD | 说明 |
|---|---|---|
| projects | `3249747d` qwen / `7342d7f4` kuda | qwen 模型/校验/tokenizer；kuda 驱动 API 子系统 |
| machines | `45412067` | GPU 高地址池 + GMMU 4096 表 + efi nfsfsd |
| 主仓 | `33227cc9e` | kernel gpu_dma block1 + nfsfsd readahead + 子模块指针 |

- **cuda→kuda 改名**：自研部分全量符号/路径/文档改名（法律区分）；历史已覆盖，旧 cuda 提交对象经 `git gc --prune=now` 物理清除，三仓 `git log --grep=cuda` 全空。**reflog 已清空**。
- 并行会话的 cuda 增量（tf32 probe 等）随 kuda 全量提交保留；其 opengl/nvcompiler/USB 等半成品仍未提交。

## 10. 外部资产位置

| 资产 | 路径 |
|---|---|
| 模型权重 | `~/work/models/qwen3-4b-instruct-2507/`（仓库外） |
| NFS 导出 | `~/work/nfs-orin/` |
| GA10B 固件 | `~/work/gpu-fw/ga10b/`（NVIDIA 专有，仓库外，efi 打包入 /fs/nvidia/ga10b） |
| nvcc 工具链 | OrbStack debian `~/cuda-nvcc-full`（13.5.37 x86/Rosetta，见 reference-cuda-nvcc-vm） |
| board-pxe MCP | `~/work/pxe`（TCP 8899，helper /tmp/pxe_call.py） |