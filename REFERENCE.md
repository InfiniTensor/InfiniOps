# 参考资源说明（REFERENCE.md）

> 项目：2026 秋季启元人工智能大赛 · 九齿开发赛道 · 赛题 1-1（子题 2：`MiniCPM-V-2_6` / InfiniLM）
> 参赛选手：李天明（GitHub: `determine123`）
> 说明：本文件与 [`HONOR_CODE.md`](./HONOR_CODE.md) 一同作为 PR 附件提交，已如实列出全部参考开源项目、工具链、外部方法论与 AI 辅助情况；`情况1` 不适用已按模板要求移除。

---

## AI 辅助工程说明
- 在本项目赛题优化过程中，使用 AI 编码助手（Antigravity / Gemini）辅助完成 `nsys` 热点定位整理、NineToothed DSL kernel 草拟、AOT 编译问题排查与 `WORK_LOG` 文档归纳（赛题组已允许使用 AI 工具辅助）。
- 所有优化假设拍板、冻结基线测试、端到端与 Tier-1/2/3 正确性复核、性能验收及最终 PR 提交均由参赛选手本人审核确认并承担全部责任。

---

## 情况2：有参考外部开源代码及相关资源

### 参考资源 1
1. **参考开源项目 / 资源名称**：NineToothed（九齿）
2. **参考资源链接**：https://github.com/InfiniTensor/ninetoothed
3. **参考的具体内容**：
   - `docs/source/basics.rst`、`docs/source/build.rst`、`docs/source/python_api/tensor.rst`、`docs/source/python_api/code_generation.rst`：NineToothed `Tensor` 描述、`arrangement`/`application` 分离写法、`ninetoothed.make` 与 `ninetoothed.build(..., caller="cuda", lazy=False)` AOT C++/CUDA 导出接口；
   - PyPI `ninetoothed==0.26.0` 的安装元数据与编译器生成约定（如 `NineToothedTensor`、`NineToothedStream` 与 `NineToothedDataType` 的 `FP16=8 / BF16=9` 配置编号）。
4. **本人对参考内容的修改与优化说明**：
   - 基于 NineToothed DSL 独立编写并在阶段一（`R9+R14-B`）、阶段二（`R18`）、阶段三（`R19`）、阶段四（`R20 Cumulative`）与阶段五（`R21 Cumulative`）中合入六个核心算子生成器：
     1. [`nt_flash_attn_r9.py`](../08_技术方案分析/PR收口_R20_Cumulative/kernels/nt_flash_attn_r9.py)（R9）：面向 SigLIP 非因果 4D 注意力的在线 Softmax FlashAttention kernel（显式 `ntl.cast(scale_log2, ntl.float32)` 避免 `fp64` accumulator 隐式提升；针对 `D=72` 实现零拷贝偶/奇 head 分派恢复 16B 对齐 `cp.async` 向量化；通过 `triton.tools.compile` 直接导出 `:16/:1` 与通用兜底 cubin C 入口并在 `nt_flash_attn_r9_dispatch.cpp` 中静态分发）；
     2. [`build_pack_patch_embed_r14.py`](../08_技术方案分析/PR收口_R20_Cumulative/kernels/build_pack_patch_embed_r14.py)（R14-B）：纯 NineToothed 6D Patch-Embed 重排打包算子（`src[B,Ho,Wo,C_in,kH,kW] -> dst`）；
     3. [`build_conv2d_r14_verify.py`](../08_技术方案分析/kernels/build_conv2d_r14_verify.py)（R14-B）→ 升级为 [`build_conv2d_r18_tc.py`](../08_技术方案分析/PR收口_R20_Cumulative/kernels/build_conv2d_r18_tc.py)（R18）：基于 R14 精确 3D strides（直写 NCHW）的 `ntl.dot` Tensor Core 3D Batched GEMM + Bias 算子（`BM=64, BN=128, BK=32, nw=4, ns=3` + `spec16/gen`）；
     4. [`build_add_r16.py`](../08_技术方案分析/PR收口_R20_Cumulative/kernels/build_add_r16.py)（R16）：2D 连续与末尾对齐前缀广播纯九齿 `Add` AOT 算子（`_BM=1, _BN=512, nw=4, ns=2`，FP32 exact add，`spec16/gen`）；
     5. [`build_flash_attn_cgqa_r19.py`](../08_技术方案分析/PR收口_R19_Cumulative/kernels/build_flash_attn_cgqa_r19.py)（R19）→ 升级为 [`build_flash_attn_cgqa_r20.py`](../08_技术方案分析/PR收口_R20_Cumulative/kernels/build_flash_attn_cgqa_r20.py)（R20）：5D Zero-Copy Causal GQA FlashAttention，新增纯九齿动态块级因果裁剪（`full_end`/`k_end`）+ 无掩码内块/掩码边界两阶段拆分循环，并重调 `sm_120` 分块（`D=128`: `64x128` for `Sq<=512` / `128x64` for `Sq>512`, `nw=8, ns=2`；`D=64`: `64x64, nw=4, ns=2`），通过全套 Tier-1 `11/11` / Tier-2 / MMLU-100（`36/100`，对齐 HF FP16 SDPA `98/100`）/ Needle-4096（`279.42 ms`, N0）/ VRAM / Nsight 验收。
     6. [`build_flash_decode_r21.py`](../08_技术方案分析/PR收口_R21_Cumulative/kernels/build_flash_decode_r21.py)（R21）：5D 两阶段纯 NineToothed Split-K GQA FlashDecoding（面向 `Sq == 1` Decode，`partial BN=128` 内置 `G`-tile 循环 + `reduce` FP32 在线 softmax 归约与 `-inf` 防护，16 cubins，严格 FP32 Tier-1 `15/15 PASS`，`needle_4096` Decode Avg ITL `12.14 → 10.49 ms` / `gen64 11.98 → 10.465 ms` 全 `N0`，`4k` Triad MBU `74.99% → 86.78%–87.00%`，`MMLU-100 = 35/100` 对齐 HF FP16 SDPA `99/100`）。
5. **开源协议类型**：Apache-2.0（仓库 `LICENSE` 文件与 `ninetoothed-0.26.0.dist-info/METADATA` 均声明为 Apache License Version 2.0）。
6. **其他补充说明**：无。

### 参考资源 2
1. **参考开源项目 / 资源名称**：InfiniLM
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniLM （基线 commit `3a630d18024f781d58450ada534c9318ac3c04f9`）
3. **参考的具体内容**：
   - `csrc/models/minicpmv/siglip_vision.cpp`（原行 200–275，全文件共 467 行）：`SiglipAttention::forward` 中原有的 `AttentionBackend::FLASH_ATTN` 与非融合回退路径；
   - `csrc/models/minicpmv/resampler.cpp`（第 259–274 行）：位置编码零填充与 `runtime.syncStream()` 逻辑；
   - `csrc/layers/attention/backends/static_attn.cpp`（第 229–260 行）：静态缓存 LLM Prefill `Gemm + Softmax + Gemm` 路径；
   - `examples/bench.py` 与 `test/bench/backends/base.py`：端到端基准测试脚本与 MMLU `render_mmlu` / `extract_answer_mmlu` 评测口径。
4. **本人对参考内容的修改与优化说明**：
   - 在 `csrc/models/minicpmv/siglip_vision.cpp`（第 220–258 行）增加 `FlashAttnWithKvcache::CanMake` 条件检查，使 `AttentionBackend::FLASH_ATTN || AttentionBackend::Default` 在满足条件时统一走 `infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>`（对应补丁 [`infinilm_siglip_vision.patch`](../08_技术方案分析/PR收口_R9_R14B/pr_diffs/infinilm_siglip_vision.patch)）；
   - （R15 累积新增）在 `csrc/models/minicpmv/resampler.cpp` 移除无条件 CPU zero buffer 拷贝与 `runtime.syncStream()`，仅当 `tgt_h * tgt_w < seq_len` 时异步提交 `infini::ops::Fill(..., 0.0)`（[`infinilm_r15_resampler.patch`](../08_技术方案分析/PR收口_R18_Cumulative/pr_diffs/infinilm_r15_resampler.patch) 与 [`infinilm_r18_siglip_resampler.patch`](../08_技术方案分析/PR收口_R18_Cumulative/pr_diffs/infinilm_r18_siglip_resampler.patch)）；
   - （R19 终版新增，R21 扩展至 Decode）在 `csrc/layers/attention/backends/static_attn.cpp` 针对 `kv_quant_scheme_ == NONE && head_dim_ == value_head_dim && window_size == {-1,-1} && total_seq_len >= seq_len` 增加 `FlashAttnWithKvcache(..., causal=true)` 直连快路径（R19/R20 为 `seq_len > 1`，R21 扩展为 **`seq_len >= 1`**，对应补丁 [`infinilm_r21_siglip_resampler_static.patch`](../08_技术方案分析/PR收口_R21_Cumulative/pr_diffs/infinilm_r21_siglip_resampler_static.patch)）；
   - 复用 `examples/bench.py` 与 MMLU prompt/解析逻辑搭建交替 A/B 自动化验收脚本（记录每轮 `RAW_TOKEN_IDS` 与 `/proc/self/maps` `LOADED` 库校验）。
5. **开源协议类型**：MIT License（仓库 `pyproject.toml` 第 25 行声明 `License :: OSI Approved :: MIT License`）。
6. **其他补充说明**：实例早期编译环境适配差分另见下文「实测源码与构建差异」及 [`infinilm_env_workarounds.patch`](../08_技术方案分析/PR收口_R9_R14B/pr_diffs/infinilm_env_workarounds.patch)。

### 参考资源 3
1. **参考开源项目 / 资源名称**：InfiniOps
2. **参考资源链接**：https://github.com/InfiniTensor/InfiniOps （基线 submodule commit `5c597e4b09d6717fb17727d6232eb410e6a0879f`）
3. **参考的具体内容**：
   - `CMakeLists.txt`（第 219–225 行）、`cmake/NativeFlashAttention.cmake`（第 1–81 行）、`src/CMakeLists.txt`（第 162–210 行）；
   - `src/native/cuda/ops/convolution/kernel.h`（第 1–170 行，全文件 319 行）：`CudaConv::operator()` 与原生 `ConvKernel` 启动逻辑；
   - `src/native/cuda/ops/add/kernel.h`：`CudaAdd` 构造函数与 `AddKernel` 启动逻辑；
   - `src/native/cuda/nvidia/ops/flash_attn_with_kvcache/{kernel.h,kernel.cc,mla_kernel.cc}` 与 `flash_attn_varlen_func/{kernel.cc,mla_kernel.cc,mla_kernel.h}`：`FlashAttnWithKvcache` 接口与调度封装。
4. **本人对参考内容的修改与优化说明**：
   - **严格保持 `infini::ops::*` 公共算子接口与 BF16/FP16 精度不变**（R9+R14-B 补丁 [`infiniops_core_changes.patch`](../08_技术方案分析/PR收口_R9_R14B/pr_diffs/infiniops_core_changes.patch)；R18 补丁 [`infiniops_r18_cumulative.patch`](../08_技术方案分析/PR收口_R18_Cumulative/pr_diffs/infiniops_r18_cumulative.patch)；R19 补丁 [`infiniops_r19_cumulative.patch`](../08_技术方案分析/PR收口_R19_Cumulative/pr_diffs/infiniops_r19_cumulative.patch)；R20 补丁 [`infiniops_r20_cumulative.patch`](../08_技术方案分析/PR收口_R20_Cumulative/pr_diffs/infiniops_r20_cumulative.patch)；R21 补丁 [`infiniops_r21_cumulative.patch`](../08_技术方案分析/PR收口_R21_Cumulative/pr_diffs/infiniops_r21_cumulative.patch)）：
   - 彻底移除 `cmake/NativeFlashAttention.cmake` 中的 Dao-AILab `.cu` 与 `flash_fwd_*` 依赖，在 `Operator<FlashAttnWithKvcache, Device::Type::kNvidia, 0>` 中分别分派：非因果 4D 无 KV-cache 走 `nt_flash_attn_r9_launch`，`Sq == 1` Causal/GQA Decode（`D in {64,128}`）走 **`nt_flash_decode_r21_launch`（16 cubins，复用 `OperatorBase::workspace_`）**，`Sq > 1` Causal/GQA Prefill 走 **`nt_flash_attn_cgqa_r20_launch`（12 cubins）**，MLA 与 varlen 路径 `supports()` 置为 `false`；
   - 在 `src/native/cuda/ops/convolution/kernel.h` 对满足 `spatial_ndim==2 && groups==1 && bias.has_value() && stride==kernel && padding==0 && dilation==1 && layout_match` 的 BF16/FP16 卷积派发 NineToothed `launch_nt_pack_patch_embed_r14` + R14-B `launch_nt_gemm_conv2d_r14_verify`（R18 升级为 `nt_conv2d_r18_launch` Tensor Core GEMM，保留 `R14_NATIVE_CONV=1` 回退）；
   - （R16 新增）在 `src/native/cuda/ops/add/kernel.h` 中增加 `InitNtFastPath()` 与 `MatchContiguousSuffixBroadcast()`，对满足 `output_size_ >= 65536 && alpha == 1.0` 且连续或尾部对齐前缀广播的 BF16/FP16 `Add` 派发 `nt_add_r16_launch` 并跳过快路径 `metadata_` 分配传输；
   - 在工程内 `src/native/cuda/ninetoothed_aot/` 与 `src/CMakeLists.txt` 静态编入全部 NineToothed AOT 目标（含 `enable_language(C)` 与 `-O3 -DNDEBUG` 对齐）。
5. **开源协议类型**：Apache-2.0（仓库根目录 `LICENSE` 文件声明 Apache License Version 2.0）。
6. **其他补充说明**：无。

### 参考资源 4
1. **参考开源项目 / 资源名称**：Triton 编译器工具链（`triton==3.1.0`）
2. **参考资源链接**：https://triton-lang.org/
3. **参考的具体内容**：使用实例预装 `triton==3.1.0` 提供的 `python3 -m triton.tools.compile` CLI，将 NineToothed 生成的 Triton IR/Python 内核离线编译为带 `:16/:1` 指针/步长特化与通用兜底的 cubin C 源码与头文件（用于 `nt_flash_attn_r9.py` 第 77–128 行）。
4. **本人对参考内容的修改与优化说明**：未修改或复制 Triton 编译器源码；针对 `triton.tools.link` 在 `constexpr size_3` 前置于 stride 参数时出现的参数后缀映射问题，编写了独立 C++ 分发器 `nt_flash_attn_r9_dispatch.cpp` 直接调用 `triton.tools.compile` 产出的 C 入口函数。
5. **开源协议类型**：容器已安装 `triton 3.1.0` 包目录未附带单独 LICENSE 文件（其上游 `triton-lang/triton` 为 MIT License；本项目仅作为命令行构建工具调用，未拷贝 Triton 源码）。
6. **其他补充说明**：无。

### 参考资源 5
1. **参考资源名称**：MiniCPM-V-2_6 模型代码及权重卡 / 官方 MMLU 数据集
2. **参考资源链接**：
   - 模型：https://huggingface.co/openbmb/MiniCPM-V-2_6 （含自带测试图像 `assets/radar_final.png`）
   - 官方评测集：`cais/mmlu`（commit `5c1de75d8a97680170d05d87808fb3acf0422c72`，`abstract_algebra/test/0000.parquet`，SHA256 `92338cdcdb43d2871691ef9a0e125e633ca57335ed635a635fe6dead94f224c2`）
3. **参考的具体内容**：`MiniCPM-V-2_6` 模型 `config.json` 与权重结构（SigLIP 27 层 `H=16, D=72, patch_size=14`、Resampler 与 Qwen2 LLM 28 层架构）、`assets/radar_final.png` 与官方 MMLU 测试样本，用于正确性验证与算子形状分析。
4. **本人对参考内容的修改与优化说明**：仅用于端到端基线推理、正确性验证（N0/N1 与 MMLU-100）及权重参数量/FLOPs 统计，未修改模型结构与权重精度。
5. **开源协议类型**：代码为 Apache-2.0，模型权重遵循 MiniCPM Model License（见模型库 `README.md`）。
6. **其他补充说明**：无。

### 参考资源 6（仅方法论参考，无代码复制）
1. **参考开源项目 / 资源名称**：`ResearchBoost-Agent`（`ascend` 分支）及其 `ascend-opt` 方法论思路
2. **参考资源链接**：https://github.com/DAGroup-PKU/ResearchBoost-Agent （分支 `ascend`）；配套博客 https://ai4ai-for-anything.github.io/blog/ascend-910c/
3. **参考的具体内容（仅方法论/文档结构，不含任何代码复用）**：
   - 借鉴其闭环执行纪律（冻结基线 → 先 profile 再修改 → 单轮单假设 → 失败回退与死路记录）、三级验证体系（算子对拍 / 冻结 judge 逐 token / 端到端）、诚实 MFU（排除 embedding）、STREAM MBU、Roofline 物理地板与 SOL% 口径以及 `WORK_LOG` 记录形式，落地为项目内部指南 [`08_技术方案分析/Agentic优化执行协议_RBA方法论并入.md`](../08_技术方案分析/Agentic优化执行协议_RBA方法论并入.md)。
4. **本人对参考内容的修改与优化说明**：全部流程、验证指标与硬件标定均为面向 `InfiniLM` + `NineToothed` + NVIDIA RTX 5090（`sm_120`）独立重写与实测采集；**未使用其 Ascend C / CANN / NPUGraph / HCCL 技术栈，也未复制该仓库任何源码或脚本文件**。
5. **开源协议类型**：**该仓库未提供 LICENSE 文件，未声明开源许可**。因此本次提交严格不复制其任何代码，仅作公开优化方法论思路引用并如实披露。
6. **其他补充说明**：原披露草稿归档于 [`05_诚信文件/REFERENCE_待补充_ResearchBoost.md`](./REFERENCE_待补充_ResearchBoost.md)。

---

## 实测源码与构建差异

本项目的 InfiniLM 工作副本曾调整后端回退与显式抛错路径。MiniCPM-V 的 SigLIP 路径在当前 InfiniOps 构建选择 FlashAttention 时，实测于 warmup 报 `FlashAttn unavailable in this InfiniOps build`。后续对比实验的 `csrc/models/minicpmv/siglip_vision.cpp` 启用 `FlashAttnWithKvcache` 默认分发：
1. 在 **R14-B**（`libinfiniops_r14_pure_nt.so`）单轮验收中，R0 与 R14-B 曾在同一 `_infinilm_r9.so` 下对照，其中 `FlashAttnWithKvcache` 当时仍由 `InfiniOps` 内置 `infini_flash::flash_fwd_splitkv_kernel` 执行。
2. **阶段一 · 联合 PR 收口版本（`R9 + R14-B`）**已将 **R9（纯 NineToothed FlashAttention AOT）** 与 **R14-B（纯 NineToothed 6D Patch-Embed Pack + Conv2d GEMM AOT）** 合并构建至自包含 `-O3 -DNDEBUG` 隔离库（SHA256 `b9afcc56fb1f2daed8a89a66cb4320668116589f152a37bc272d304c0853a31e`），已从 `cmake/NativeFlashAttention.cmake` 彻底移除 Dao-AILab `.cu` 与 `flash_fwd_*` 依赖，并保留干净可应用的双仓库补丁 [`08_技术方案分析/PR收口_R9_R14B/pr_diffs/`](../08_技术方案分析/PR收口_R9_R14B/pr_diffs/)（区分核心改动 [`infinilm_siglip_vision.patch`](../08_技术方案分析/PR收口_R9_R14B/pr_diffs/infinilm_siglip_vision.patch) 与历史环境适配 [`infinilm_env_workarounds.patch`](../08_技术方案分析/PR收口_R9_R14B/pr_diffs/infinilm_env_workarounds.patch)）。
3. **阶段二 · R18 累积优化版本（[`08_技术方案分析/PR收口_R18_Cumulative/`](../08_技术方案分析/PR收口_R18_Cumulative/README.md)）**在阶段一基础上进一步合并 `R15`、`R16`（`f54ab23e...`）与 `R18`（`25dc542498bedd09ccc6090466406d2ad84785a3ef76a6a0716f2542ffe5a18a` + InfiniLM `ce14ca369cc55ef4983fdbca378a0b344f801424bbf4769890733f3aa8beb961`），GPU 恢复后已补齐 `needle_4096`（`7429` N0）与 `vram_probe`（`-320/-448 MiB`）。
4. **阶段三 · R19 基准版本（[`08_技术方案分析/PR收口_R19_Cumulative/`](../08_技术方案分析/PR收口_R19_Cumulative/README.md)）**在 `FlashAttnWithKvcache` 新增 5D Zero-Copy Causal GQA FlashAttention（`flash_attn_cgqa_r19` 12 cubins），并在 `InfiniLM/static_attn.cpp` 接入 `seq_len > 1` Prefill 直连，产出 `libinfiniops_r19_nt.so`（SHA256 `d49323e9ebed8fd5261a17aa6e96c2cb8ae52d990d591a73614147ab870d9c53`）与 `R19 _infinilm.so`（SHA256 `af7c41e55778c4bf4a22b58f78dbf71cb96dfa812c3fe6e822833189de65f3ce`）。
5. **阶段四 · R20 累积实验包（[`08_技术方案分析/PR收口_R20_Cumulative/`](../08_技术方案分析/PR收口_R20_Cumulative/README.md)）**在 R19 基础上进一步加入纯九齿动态块级因果裁剪（`full_end`/`k_end`）+ 无掩码内块/边界两阶段拆分循环与 `sm_120` 分块重选型，产出 `libinfiniops_r20_nt.so`（SHA256 `8e554e644a8fcd911bbedc41bb3cd30275783e6900513d30385aeb4942feff60`）；（后续按 `验收复核_20261204.md` 对 `resampler_nc_bf16` 与 `sample_64` 做待复核标记）。
6. **阶段五 · R21 Split-K GQA FlashDecoding 累积实验包（[`08_技术方案分析/PR收口_R21_Cumulative/`](../08_技术方案分析/PR收口_R21_Cumulative/README.md)）**在 R20 基础上增加 `Sq == 1` Split-K GQA FlashDecoding（16 cubins）并将 `InfiniLM static_attn.cpp` 扩为 `seq_len >= 1`，产出 `libinfiniops_r21_nt.so`（SHA256 `83d6ac1e13ca12fb76c4ed31b70ec7cc203bbfe341078020d8f4d04a0330a73`）与 `R21 _infinilm.so`（SHA256 `5e3164ce351fcfbcf66b4ad73bf0ae140ad22b94a99452b7055a253b13585805`）；洁净上游 `InfiniOps 5c597e4b`（`build_all_aot_r21.py` + 离线 CMake configure `CLEAN_R21_FULL_REPRO_OK`）与 `InfiniLM 3a630d18`（`3 files`）均通过验证。
7. 本次端到端对照测试在 `InfiniLM` 工作副本中均在同一 BF16 主链路基线下对比（按轮次分别以 `_infinilm_r0.so`、`r9_shadow/_infinilm.so`、`r15_resampler/_infinilm.so`、`r19_causal_fa/_infinilm.so` 与 `r21_flash_decode/_infinilm.so` 作逐轮交替 A/B 验证），所有核心加速代码均独立归集在干净补丁中。

---

## 签署

本 REFERENCE.md 由本人如实填写，所列参考资源信息完整、准确。

参赛选手姓名：李天明

日期：2026 年 12 月 04 日
