# 算子命名与特化边界

一条判断原则是，去掉模型名以后，调用者能否仅凭张量、参数和状态写入规则准确复现结果。能复现的架构算子可以独立存在，即使目前只有一个热门模型使用。性能敏感的融合允许保留独立入口。仅有特定形状或某款芯片上的性能差异时，在已有契约下新增实现。

## 已有框架的做法

- [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) 用注意力语义定义接口，根据输入选择实现，也允许通过 [sdpa_kernel](https://docs.pytorch.org/docs/main/generated/torch.nn.attention.sdpa_kernel.html) 控制候选。InfiniOps 的点名实现和自动选择可以沿用这一分工。
- [vLLM 的 GroupedTopk](https://docs.vllm.ai/en/v0.14.1/api/vllm/model_executor/layers/fused_moe/fused_moe/) 明确列出 DeepSeek 的使用场景，同时用分组选择命名操作。[MLA](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/attention/mla_attention/) 也有独立的架构名称。
- SGLang 在 [Qwen3-Next 模型层](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/qwen3_next.py) 使用带模型名的模块，在 [MoE 路由层](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/layers/moe/topk.py) 区分 grouped top-k 和带校正偏置的变体，并按平台选实现。InfiniOps 提供模型层以下的张量运算。

## 新接口的命名规则

| 变化 | 放置位置 | 示例 |
| --- | --- | --- |
| 数学运算和常用架构 | 公开契约，优先沿用语义相符的通用名称 | `gather_axis`、`selective_scan`、`mrope`、`gated_delta_rule` |
| 相邻操作共享中间数据，调用者需要整组结果 | 用数据流、输入组织或可观察结果命名融合契约 | `qk_rms_rope`、`routed_swiglu_moe`、`grouped_weighted_add_rms_norm` |
| 同一运算的常用参数组合 | 由调用方或已有 `nn` 入口展开 | 分组数、卷积步长、RoPE 分段、路由 top-k |
| 同一结果的布局快路径、芯片、库、线程块和调优分桶 | provider 的标识、支持条件和选择策略 | 单 token、小批量、固定对齐、向量宽度 |
| 层号、权重路径、请求调度、模型配置对象、缓存生命周期 | 上层调用者 | 由调用者传入索引、状态及有效长度 |
| 旧签名或旧默认值 | 可删除的 Legacy 适配或迁移文档 | 显式传入历史参考容量 |

1. 公开函数使用小写下划线。采用“必要限定词 + 核心运算 + 可观察变体”，例如 `paged_depthwise_conv1d`、`rms_norm_with_stats`。反向用 `_backward`。缩写须能对应公认算法、运算或数据格式。文档首次出现时给出全称。保留 `MoE`、`MLA`、`RoPE`、`LoRA` 等技术名。
2. ID 沿用 `infini.<name>@<version>:<overload>`。重载描述输入组织和写入形式。版本承载不兼容的语义变化。不要用 `_v2`、`_new`、`_fast`、`_optimized` 区分公共函数。普通融合用运算名描述，`fused` 单独不能说明差别。
3. 以形状、数据类型、地址空间或位宽命名需要有调用方可见的理由。例如 `rms_norm_residual_fp32` 的 FP32 保留在结果语义中。仅仅使用 FP32 累加、某个头宽更快、某库只支持连续输入，都属于实现条件。
4. 模型名可放在文档检索词、基准来源及模型适配层。仅当它已成为外部定义的精确算法或格式名称、且通用名称会造成歧义时，才考虑把专名放进公开 ID。先写出独立公式或可复现的位布局，记录原始规范版本、反例和复用范围。常用程度决定优化顺序，不赋予同义入口存在的理由。
5. 能用参数无损表达的差异共用契约。状态写回、舍入位置、无效索引行为、输出别名或所需辅助张量不同，必须先明确语义边界。禁止用包含多个互斥布尔开关的统一入口掩盖这些差别。只有对同一合法输入可替换的实现才能参加同一轮调优。

## 本轮 18 个迁移项的评估

[迁移表](OPERATOR-MIGRATIONS.md) 给出原名与新名。下表是接口评估，标为待评估的项目在当前版本仍有实现与独立测试，未新增运行时分级或别名。

| 现有契约 | 建议 | 依据 |
| --- | --- | --- |
| `routed_swiglu_moe` | 保留独立融合 | 输入已经给出路由，分别传入三组专家矩阵。可直接复用专家计算，无需引入路由策略 |
| `selective_scan`、`gather_axis` | 保留通用接口 | 前者描述状态递推，后者将索引维度插入指定轴，和逐元素 gather 有差别 |
| `sharded_embedding`、`update_sliding_window`、`paged_depthwise_conv1d` | 保留 | 分片、窗口更新和分槽状态访问决定输入及写回方式 |
| `masked_fill_rows`、`masked_update_rows` | 保留行操作 | 区分写常量与写入另一组行。精确别名和掩码广播需按契约验证 |
| `grouped_weighted_add`、`grouped_weighted_add_rms_norm` | 保留两种结果 | 后者同时输出残差与归一化结果，单输出内核不能直接替代 |
| `block_depthwise_conv1d_silu`、`block_history_attention`、`block_topk_top_p_mask` | 保留架构融合 | 左右卷积宽度、额外历史项、按列累计概率质量均改变公式。普通卷积、注意力或逐行采样都无法直接替换 |
| `grouped_sigmoid_mix`、`projected_sigmoid_mix` | 保留架构融合 | 同时输出混合值和两倍 sigmoid 注入系数。投影版还需低秩投影输入。不能仅凭应用来源把它们归为完整的超连接算法 |
| `grouped_dot_rms_gate` | 保留具体公式，谨慎扩大用途 | 有符号平方根、两次归一化和双输出均有语义。若新增普通点积门控，应明确限定现有变体 |
| `paged_ngram_hash` | 保留算法，明确哈希变体 | 现有实现是加权异或、64 位回绕、遇结束符截断和分词表取模。新增其他哈希时应区分算法和边界行为 |
| `update_id_mask` | 不建议扩展为通用基础接口 | 它依据旧 ID、新 ID 和刷新标志生成掩码，再覆盖快照。只有同时需要这两步才适用。优先比较与等价组合的同步直调成本，再决定是否长期单列 |

## 容易误合并的场景

- **DeepSeek 类 MoE**。分组路由和专家计算分别保留。当前 `moe_fused_gate` 用加偏置的概率选专家，用未加偏置的概率算权重，按组取前两名之和评分。建议下一次有意变更接口时用 `grouped_sigmoid_topk` 描述这一族，把共享路由输出写入签名。它和普通 `topk_sigmoid` 不可互换。三组矩阵的 `routed_swiglu_moe` 在 down 投影前加权，打包权重的 `moe_fused_dense` 在投影后加权，`moe_decode_dense` 还承诺无效 ID 贡献零。合并前须分别验证舍入、非法 ID、偏置和输出别名。
- **Qwen 类序列算子**。保留多轴旋转位置编码（M-RoPE）和门控增量规则（Gated Delta Rule）。零初态、外部状态池、变长序列有不同的状态输入。当前 `chunk_gated_delta_rule` 还接收 `cu_seqlens`，和 `recurrent_gated_delta_rule` 并非同一签名。将来可按状态和变长输入组织重载，只有证明写回和舍入一致后才把分块和递推下沉为实现选择。
- **多头潜在注意力（MLA）**。若未来接入，优先描述压缩 KV 表示、解耦位置分量和必要的缓存写入。建议用 `multi_head_latent_attention` 或已明确全称的 `mla` 作为族名。普通分页注意力不自动获得 MLA 语义。
- **历史名称**。保留确实影响输出的统计量、数值阶段与数据格式。例如 BatchNorm 是否更新运行统计量是可观察差异。今后定义接口优先用 `with_stats`、`update_running_stats` 等语义描述。FlashAttention 风格的独立入口要审查变长、分段、分页和附加输出。若仅算法不同，应由后端选择。

## 新增特化的评审证据

给出独立参考公式、至少一个能区分相近接口的输入、状态和别名检查，并标明支持范围。性能理由需比较同一设备上融合直调与产生全部同等输出的组合，报告同步延迟、额外工作区、峰值显存和数值误差。组合包含必要的转换和中间张量，双方都不含图回放。除热点形状外还测边界形状，覆盖可用设备并列出未支持项。旧版和新版同一融合的回归数据只能说明版本间变化，不能单独证明该融合比拆分更快。
