# 固定 InfiniLM 的模型与执行路径覆盖审计

本文件以 InfiniLM `1b005e15ad3a0f965935a645d46f3b69abe12314` 为唯一模型源码基线。目录、注册和算子引用来自 [lm-inventory.json](https://github.com/InfiniTensor/InfiniOps/blob/75a1c81ac842dbf095f73ee391a5d644a2889520/profiles/infini_lm/inputs/lm-inventory.json)，不是按当前上游分支推断。固定代码位于 `verification/.cache/sources/InfiniLM`；下文 `csrc/...:行号` 均指该快照，也可在[固定 GitHub 源码](https://github.com/InfiniTensor/InfiniLM/tree/1b005e15ad3a0f965935a645d46f3b69abe12314)核对。

**139 个原始翻译单元重编、53 个算子类和 4 个 Config 类型编译通过，不等于所有模型或所有分支已经执行。** r7历史上只完成4/25目录的选定模型对照。最终功能候选r9已完成下述36个成功配置及4个原版拒绝配置的同源对照：24/25目录至少一种合法机制执行一致，Kimi3明确保留原版拒绝。这仍不等于所有模型参数、注册别名、视觉/量化/并行分支或生产质量已通过。

## 证据层级和固定输入

| 层级 | 当前证据 | 能证明什么 |
|---|---|---|
| 源码盘点 | 25 个目录、28 条注册记录、53 个算子类、4 个 Config 类型；198 处 DefaultConfig、221 处 submit、4 处 Call、4 处 CanMake、1 处 Make | 词法引用完整性；不是调用覆盖率 |
| 编译/安装 | 固定 LM 原源码、原脚本零修改，139 TU；实际 wheel 打包和去 SDK 路径加载 | 选定 ABI、包含路径、链接和部署输入；不是模型功能 |
| 独立算子协议 | 39 条实例规则、11 条资源规则及其他同源算子测试 | 指定参数与生命周期行为；不能代替 LM 触发路径 |
| r7 模型对照 | Qwen3-14B：TP1/TP2 × eager/Graph，每组一个8步请求；小MoE、GatedDelta、Mamba：TP1 eager，各两次请求/reset | 指定模型、输入、精度、缓存与并行组合的功能一致性；Qwen未做请求间reset验证 |
| 扩展旧版基线 | 后文分批保留；小型真实safetensors、原loader/finalizer、原公开推理API | 新路径的旧版oracle；最终r9另有逐项同源对照 |

旧 Ops SHA256 为 `28b6b61a66fa83688a79a613b33ddaf69b56e9acc9b7da2685d9666742e9ac1a`；旧 LM wheel 为 `9e1dbe500c1cdf4671955d9a4e5c59d4c3b4438d9d7401e97a1ed460f26ced1d`。r7 Ops 为 `ed94c43e52a60e4e16698afe4ec5e3a00ee7f553b142dcabdb5f51c0aa622eab`，r7 wheel 为 `520f8d99748756e0412471af3ad016199221f1ee4dbe457f141cc975b68048d7`。r7 的完整功能记录见 [lm-candidate-r7-functional-result.json](../verification/baseline/lm-candidate-r7-functional-result.json)。更换候选 DSO 后必须重新生成该候选的模型证据。

Qwen3-14B 有完整预训练权重，其他小检查点是固定 seed 的机制测试，不验证模型质量。r7 的 64 份完整 logits 逐字节相同：Qwen 32 份、MoE 16 份、Mamba 16 份；GatedDelta 只有 16 个 token 对照，固定公开 `forward_raw` 缺少 Mamba 状态索引，不能伪造 logits 或 execution report。

## 最终功能候选 r9 的实际结果

完整机器记录见 [lm-candidate-r9-functional-result.json](../verification/baseline/lm-candidate-r9-functional-result.json)。固定LM源码和原构建脚本零修改，12个runtime+127个扩展翻译单元实际编译，cache hit、remote hit、fallback均为0；wheel完成去SDK路径加载。RT、CCL、sampling、TVM与原版固定二进制相同。

| 验证对象 | 已完成的r9结果 | 范围 |
|---|---|---|
| Qwen3-14B四组 | TP1/TP2 × eager/Graph，32份完整logits与原版逐字节相同 | 每组一个8步请求；未做请求间reset。Graph prefill为eager，decode观测为全部worker完成后的rank0公开report |
| 原3个小检查点 | MoE/Mamba共32份完整logits一致；GatedDelta16个token一致 | 每项两次8步请求及原cache reset |
| 新增29个小检查点 | 27项共432份完整logits一致；Qwen3.5两项共32个token一致 | 选定TP1/eager机制；W4加载后CPU参数字节仍未核验，不能隐藏此限制 |
| Eagle条件输入 | 已计入29项；另16份实际MiniCPM4 target hidden states逐字节一致 | 有真实checkpoint/公开target输出，无缺省零hidden；不是完整speculative调度验收 |
| 4个原拒绝配置 | KV-int8、Kimi3不等宽V、Kimi3等宽V后的SiTU、DeepseekV2非零qLoRA | 前3项在完整加载后的首次公开forward拒绝，最后1项在原constructor拒绝；匹配公开阶段/错误，不算可执行模型成功 |

合计 **36个成功配置（33个full-logit、3个token-only）+4个原拒绝配置**，**496份完整logits、48个token-only值、16份Eagle隐藏状态**均已实际核对。独立本机脚本再次从下载包读取每份logits检查哈希、finite和argmax，重算40项清单和25目录映射，无重复或遗漏。该记录的 `sdk_qualified` 始终为false：没有授予正式性能、24小时长稳态、全部业务或其他硬件资格。

r9 Ops SHA256为 `50017bee6384d3c82c545ecb128539ff98f6972ce1bea9d4280542d64baea822`，wheel为 `bc44efbfbedc8025127c0af561ad97a3b2541943b56a6cc18905708774fc7af3`，绑定r20源码包 `a8628dcccc9b120750aa79556da3a931d8564d6ef6d213992dfc1c9d8b27b96d`。功能证据包 `verification/.cache/lm-final-r9-evidence.tar.gz` 含新wheel、原始日志、逐项旧/新结果、tiny checkpoints、各冻结runner、r20构建及安装来源；大小279,975,007 bytes，1,656个文件，SHA256 `1278e0c956c2a8a5e5e04eb8cb681abcdab7ff4868c2508b6b95591f9b107f47`，本机已逐文件核验。下面各批次描述保留旧oracle建立过程；它们相应的最终r9对照已完成。

## 第一批扩展检查点

远端任务根为 `/home/whj/infiniops-validation-20261031`。`lm-coverage-extension-r1` 保留首轮工具限制；`r2` 是原源码包 r18 所捕获工具的真实旧版执行；`r3` 单独修正 MiniCPMV fixture 的激活配置，不覆盖 r2。每个结果目录保留 argv、退出码、日志、wheel 全树校验、实际加载运行库、fixture 前后 manifest、raw/native 权重 schema、seed 与工具哈希。所有 `sdk_qualified` 仍为 false。

第一批旧版证据归档 `lm-coverage-extension-old-evidence.tar.gz` 为 49,259,631 bytes，SHA256 `95516475de31e57d7c2ea5343c1cb026062c87e6a54a7c851952abe9a91db880`。已下载至 `verification/.cache`，安全提取后逐一核验清单中的 430 个文件。成功用例共 9 个、144 份完整 logits；r2/r3 原 runner SHA256 均为 `1c5b44cc43d4ea5e1fcf64941aa6b34a722c3d24a9d42619eab7089ad4928c82`。该归档只含旧版证据，不是候选通过记录。

| 检查点 | 旧版真实结果 | 进入的不同路径 | 未覆盖部分 |
|---|---|---|---|
| `mistral_window` | r2 完成 2×8 步，16 完整 logits | sliding_window=4；6-token prefill 超过窗口；有限窗 prefill 与 cache decode | 非均匀批次、不同窗口、长上下文、TP/Graph |
| `gpt2` | r2 完成 2×8 步，16 完整 logits | HF fused QKV 拆分、Conv1D 权重转置、绝对位置 embedding、LayerNorm、GELU-tanh、bias | tied embedding、其他激活、官方权重质量、TP/Graph |
| `qwen3_paged` | r2 完成 2×8 步，16 完整 logits | 显式 paged-attn、block table 与 slot mapping、prefill/decode | 多页边界、稀疏物理页、多请求、迁移/复用 |
| `qwen3_flash` | r2 完成 2×8 步，16 完整 logits | 显式 flash-attn 与 paged cache；Varlen/KV 扩展参数 | 其他 cache 几何、mask/dropout/alibi、非零 softcap |
| `qwen3_i8` | r2 完成 2×8 步，16 完整 logits | compressed-tensors W8A8：静态 channel INT8 权重/FP32 scale，动态 token 激活量化，I8Gemm | bias、TP 分片、不同 scale 策略、Graph、真实量化模型 |
| `qwen3_awq` | r2 完成原 GPU finalize 与 2×8 步，16 完整 logits | AWQ GEMM、group128、K/N 对齐、raw I32 nibble packing、Marlin 重排/执行 | group32/64/-1、bias、TP、Graph、真实 AWQ 模型 |
| `qwen3_gptq` | r2 完成原 GPU finalize 与 2×8 步，16 完整 logits | GPTQ symmetric、历史 zero+1、group128、desc_act=false、g_idx、Marlin | desc_act=true、组重排、TP、其他 group、真实 GPTQ 模型 |
| `qwen3_vl_text` | r2 完成 2×8 步，16 完整 logits | 真实嵌套 `qwen3_vl_text` 配置和 `qwen3_vl` wrapper | **没有视觉塔；不是多模态通过** |
| `qwen3_kv_i8` | r1/r2 均在原第一次 forward 拒绝 | 原 loader/finalizer 已完成，25 个 CPU native 参数字节已核验 | 原错误 `KV tensors and scales must belong to Runtime device`；不降精度、不绕过，不计执行成功 |
| `minicpmv_pixels` | r3完成2×8步，16完整logits；r1/r2失败独立保留；最终r9同源一致 | 非空1×3×28×28像素、2×2 patch grid、query_num=4、图片区间[1,5)、Siglip+Resampler+Qwen2 | 多图、多请求、动态尺寸、Graph尚未覆盖 |

W4 审计边界与其他检查点不同：CPU 上逐键校验真实 raw safetensors 的 shape/dtype/bytes，调用原 `load_state_dict(strict=True)`，再核对完整 native key 集和公开 shape/dtype/stride。CPU 上加载后的参数字节**未核验**：原公开 `to_numpy()` 会请求 worker-owned 非连续张量的执行而拒绝。报告必须将 `cpu_post_load_native_weights_verified` 设为 null；不能通过裸指针或私有线程规避。GPU 仍执行原完整 loader/finalizer，完成 16 次全 logits 和 reset 检查；它不是 CPU W4 fallback。

MiniCPMV 的 r1 失败是工具对 3D image-bound 使用了只接受 1D/2D 的 `from_list`，r2 已改用公开 `from_numpy`。r2 随后真实进入视觉路径，但 fixture 的 `gelu_pytorch_tanh` 被原 Siglip 拒绝；`siglip_vision.cpp:298-325` 只接受 `gelu_tanh`、`gelu`、`relu`。r3 只将新 fixture 配置改为原实现接受的 `gelu_tanh`，不修改 LM；r2 失败不改写为成功。

KV-int8的拒绝只描述这里冻结的checkpoint、配置和输入组合，不据此声称原库全部INT8 KV用法均不支持。最终r9已匹配首次公开forward的原错误；进一步定位与扩大支持属于另一项原LM能力工作，不能通过更换缓存dtype把当前用例变成成功。

第二批 `lm-coverage-extension-r4` 的 9 个独立工厂全部完成旧版真实执行：llama、qwen2_bias、internlm3、fm9g_mup、minicpm4_mup、baichuan_fused、glm4_fused、chatglm_fused、deepseek_dense。每项完整核验原 loader 后的参数字节，完成 2×8 步和 16 份完整 logits。FM9G 设置 `scale_emb=2`、`scale_depth=0.5`、`dim_model_base=128`，实际核验 embedding 乘2后的字节；MiniCPM4 使用非1残差/输出比例；Baichuan/GLM4/ChatGLM 分别生成原 W_pack、gate_up 和 query_key_value/legacy module-name 权重。原始 schema 中 raw/native 的融合关系保留。

第二批归档 `lm-coverage-extension-second-old-evidence.tar.gz` 为 23,961,494 bytes，SHA256 `5de23b7329d046abfdbccaa11f3e73245af2075240f60586782e6ce6d2fb0b0c`，本地已逐一核验 221 个文件。前两批建立时新增18个成功机制用例、288份完整logits；旧版执行记录当时为17/25，候选当时为r7的4/25。现在这些用例的最终r9对照已完成，旧oracle和新制品证据仍分别保留。

第三批 `r5/r6` 的 5 个旧版用例全部完成原加载及 2×8 步：FP32 generic attention、DeepseekV2普通与MLA、MoE sigmoid/fused_gate，共 80 份完整 logits。普通 DeepseekV2 使用 q_head=64、v_head=32，实际走值维度 padding；FP32 激活使用原 generic attention 的 GemmConfig::FullFp32 与 causal mask；两个路由分别有 correction bias 和 groups=2/topk_group=1/routed_scale=1.5。r5 的 `use_mla=true, q_lora_rank=64` 在原构造函数拒绝 `DeepseekV2MLAAttention: q_lora_rank is not supported yet`；失败配置与日志保留。r6 独立改为原源码明确允许的 `q_lora_rank=0` 后通过，不能用于声称非零 qLoRA 已支持。

第四批 `r7` 的 Qwen3.5、Qwen3.5-MoE 文本检查点均完成 2×8 步和 reset。真实 nested text_config 使用 linear/full 两层、3轴 mRoPE；raw 权重经原 contiguous QKV split、offset norm +1，MoE 再经过原 3D packed expert split。两项都逐键核验加载后的 CPU 参数字节。它们必须传 Mamba 状态索引，原公开 `forward_raw` 不提供该参数，因此使用原 `forward`，只保存 token，logits/report 均为 null；它们**不包含视觉权重或像素输入**。

第三、四批合并归档 `lm-coverage-extension-third-fourth-old-evidence.tar.gz` 为 26,267,140 bytes，SHA256 `e271b69c22c0a34ba1135785718e2115e5c182fb6567d526e66f3ff506312ae5`；本地安全提取并逐一核验 172 个清单文件。四批合计新增 25 个成功机制用例，其中 23 个有 368 份完整 logits、2 个只有 32 个 token，旧版范围为20/25目录。

## 第五批：剩余目录的实际能力边界

`lm-coverage-extension-r8/r9/r10` 保留原构造诊断、合法新配置与各自冻结工具。r9 的 Ernie/Kimi2.5 成功，runner SHA256 为 `06e454265bb01bce2b8ecb375d7094d141b48db2ed2270cd8809bf6d2f6e5cde`；r10 的 VideoNSA/Eagle 成功，runner 为 `3d81d1a0bb5450f3e5f8af96d0ce17b7713234413a9c9b73804e5a1c2a2d06f7`。没有修改原 LM 或使用私有工作线程接口。

| 目录/检查点 | 原版结果与真实机制 | 明确未证明的内容 |
|---|---|---|
| Ernie4.5-VL / `ernie_text_dense` | 21个native权重加载后字节核验；原严格loader；dense文本，原grouped MRoPE `[batch,seq,3]`、sections `[8,8,16]`；16全logits/reset | 没有视觉tower/pixels；没有Ernie专用MoE、多模态专家或QuickGelu |
| Kimi K2.5 / `kimi25_text_dense` | 50个权重字节核验；真实独立低秩Q/KV、RoPE、Cat、V维padding，16全logits/reset | 视觉权重虽完整加载但没有输入像素；没有MXFP4/专家路径，不证明发布的量化模型可用 |
| VideoNSA / `videonsa_static` | 48个native keys逐字节核验；原5D patch checkpoint flatten与两个共享Weight别名；真实static NSA压缩块、窗口和三门控路径，16全logits/reset | 原实现注明selected-block复用compressed output，是实验性dense拼装；没有视频/图像、paged owner或paged decode，不能称完整NSA稀疏算法通过 |
| MiniCPM-Eagle / `minicpm_eagle_target` | Eagle24个+独立MiniCPM4 target21个权重字节核验；真实target公开`forward_raw`返回非零hidden_states，经公开参数传给Eagle；16全logits+16完整target-hidden文件，双方reset后逐字节一致 | 没有通过缺省零hidden伪装；也没有验证speculative scheduler的accept/reject、回滚、性能或预训练质量 |
| Kimi K3 / `kimi3_mla_dense` | 51个权重字节、原GPU完整loader/finalizer通过；paged NoPE MLA，v_head=64后首forward明确拒绝 `SiTU activation requires an InfiniOps implementation` | **原版不支持该真实执行链**，零logits，不算模型成功；不替换激活、不填fallback。KDA/MXFP4另有源码明确拒绝，尚未做各自实测 |

第五批原始失败同样保留：r8 的 Ernie `[8,12,12]` grouped-section 重叠、Kimi3缺vision `qkv_hidden_size`、VideoNSA缺vision config，均属于fixture尚不合法；r9 VideoNSA错误地给共享别名生成不同字节，被CPU加载审计拒绝；r10按 `videonsa_vision.cpp:31-33` 的同一Weight和原 `_remap_videonsa` 生成5D raw权重后通过。r9 Kimi3的v_head=32在原Ops选择阶段拒绝；r10只使用合法等宽v_head=64后进一步暴露固定 `kimi_k3_moe.cpp:69` 的SiTU拒绝。两个Kimi3配置分别保留，不把前一个失败改写成支持。

第五批归档 `lm-coverage-extension-fifth-old-evidence.tar.gz` 为30,850,866 bytes，SHA256 `05baa3d32f350805c522786b88b367f2776d83bac5e5296e45770f583e6ec075`；本地已安全提取并核验185个清单文件。五批新增 **29个成功机制用例**，27项有 **432份完整logits**、2项只有32个token；Eagle另有16份真实target hidden states。旧版25个目录已全部分类：**24个至少一种合法机制实际执行，Kimi3为原版明确执行拒绝**。这不是25个目录全功能覆盖，该旧版统计本身也不能作为新库通过证据。最终r9已另行逐项同源重跑，结果见上节及机器记录。

## 逐模型目录的尚未覆盖项

每一行单独计数。`fm9g` 的三个 model_type 别名不能算三个目录；`qwen3_vl_text` 是 config-only 注册，不是第二个模型 creator。工厂执行范围见 `csrc/models/model_factory.cpp:34-72`，注册宏见 `csrc/models/models_registry.hpp:131-161`。

| 目录 | 具体结构与源码定位 | 已有模型执行证据 | 仍需真实 checkpoint/公开 API 触发 |
|---|---|---|---|
| baichuan | `baichuan_for_causal_lm.cpp:40`；Llama alias + 配置补全；Python `_remap_baichuan` | r9 W_pack fused同源full-logit一致 | Baichuan1/2 区分；Baichuan2 lm_head RowL2Normalize；各 dtype/TP |
| chatglm | `chatglm_for_causal_lm.cpp:55`；自定义 config，GPT-J partial RoPE、attention bias | r9 legacy config/keys、QKV+gate_up、partial RoPE同源一致 | 其他多查询组和旋转比例、官方权重、TP/Graph |
| deepseek | `deepseek_for_causal_lm.cpp:102`；dense/MoE decoder 变体 | r9 dense、nullable experts同源一致 | routed/shared expert；norm_topk=false、dense/MoE层序 |
| deepseek_v2 | `deepseek_v2_for_causal_lm.cpp:184`；Attention/MLA，专用 MoE | r9普通/MLA同源一致；非零qLoRA原拒绝匹配 | q_lora非零原拒绝；其他kv ranks/head/cache布局；DeepseekMoe、group/shared experts |
| ernie4_5_vl | `ernie4_5_for_causal_lm.cpp:157` 注册 `ernie4_5_moe_vl` | r9 dense文本、严格loader/grouped MRoPE同源一致 | 专用MoE、视觉塔/patch merger、QuickGelu、图像token映射、多shard streaming |
| fm9g | `fm9g_for_causal_lm.cpp:19/24/29` 注册 fm9g/fm9g7b/minicpm | r9 fm9g非1 MuP及embedding乘2同源一致 | fm9g7b/minicpm 两个别名仍需独立输入；其他比例/TP/Graph |
| glm4 | `glm4_for_causal_lm.cpp:32`；专用 decoder、共享 Attention | r9 fused gate_up/GPT-J/bias同源一致 | 其他偏置/旋转/并行配置与官方权重 |
| gpt2 | `gpt2_for_causal_lm.cpp:400`；独立绝对位置 decoder | r9独立GPT2 checkpoint/Conv1D变换同源一致 | 同输入tied embedding、其他 GELU/activation、偏置与 TP；源码拒绝的 cross_attention 等保留为拒绝 |
| internlm3 | `internlm3_for_causal_lm.cpp:27`；Llama alias | r9独立internlm3工厂与加载同源一致 | 官方权重、其他配置与并行 |
| kimi_k25 | `kimi_k25_for_conditional_generation.cpp:166`；视觉/MoE/projector | r9低秩Q/KV dense文本同源一致；vision参数已加载未执行 | 视觉位置插值Bicubic、专家权重；原quark/MXFP4 unsupported保持，不伪造实现 |
| kimi_k3 | `kimi_k3_for_conditional_generation.cpp:209`；MLA/Delta/shortconv混合与视觉 | r9两配置均匹配原首次forward拒绝，未计成功 | 原 `kimi_k3_delta_attention.cpp:268` KDA、`kimi_k3_moe.cpp:220` MXFP4均明确缺实现；不能假定可运行 |
| llama | `llama_for_causal_lm.cpp:41`；共享 TextModel | r9独立llama工厂同源一致 | RoPE scaling、tied 参数、不同 head/KV、官方权重 |
| mamba | `mamba_for_causal_lm.cpp:586`；selective scan | r9小检查点full-logit/reset同源一致 | 仅 state16/conv4/rank4、FP32、2层；其他 state/kernel/dtype、TP/Graph、真实预训练权重 |
| minicpm4 | `minicpm4_for_causal_lm.cpp:239`；scaled Attention/MLP/decoder | r9非1残差/head比例同源一致 | 更多MuP配置、官方权重、并行/Graph |
| minicpm_eagle | `minicpm_eagle_for_causal_lm.cpp:152`；speculative draft | r9真实target hidden条件输入，16份hidden和logits同源一致 | speculative调度/accepted-rejected token/cache回滚未测；普通条件推理不是完整草稿生成验收 |
| minicpmv | `minicpmv_model.cpp:256`；Qwen2+Siglip+Resampler | r9真实像素输入完整视觉路径同源一致 | 多图多请求/尺寸；原非空 pixels 已走 Convolution、manual Gemm/Softmax、投影与embedding替换 |
| mistral | `mistral_for_causal_lm.cpp:53`；有限窗 Attention | r9有限窗prefill/decode同源一致 | 同输入窗口变体、非均匀 row、长 cache、TP/Graph |
| qwen2 | `qwen2_for_causal_lm.cpp:35`；共享 TextModel | r9独立Qwen2、QKV bias同源一致 | 其他bias/tied/并行/官方权重；此记录独立于MiniCPMV内嵌Qwen2 |
| qwen3 | `qwen3_for_causal_lm.cpp:23`；QK norm dense | r9 Qwen3-14B四组及量化/后端/FP32扩展同源一致 | KV-int8原拒绝；量化/多页/混合请求/长上下文/非greedy/异常恢复 |
| qwen3_5 | `qwen3_5_for_causal_lm.cpp:283`；full/linear attention + 多模态 | r9独立mixed-state文本，token-only/reset一致 | 完整logits；vision patch merger、Bilinear、像素mRoPE；其他schedule/dtype/TP/Graph |
| qwen3_5_moe | `qwen3_5_moe_for_causal_lm.cpp:30`；3.5模板 + MoE | r9 packed专家/mixed-state文本，token-only/reset一致 | 完整logits；其他专家路由、EP/TP、视觉与专家组合 |
| qwen3_moe | `qwen3_moe_for_causal_lm.cpp:61`；MoE decoder | r9 Softmax/Sigmoid/fused_gate三个路由同源一致 | 仅4专家/top2/FP16/TP1；legacy runner、EP、更多group/bias/softcap |
| qwen3_next | `qwen3_next_for_causal_lm.cpp:181`；linear/full attention、shared experts | r9小检查点token-only/reset同源一致 | grouped fused-QKV/BA split与offset norm已测；其余 schedule/dtype/state形状、Graph/TP/EP、完整logits仍缺 |
| qwen3_vl | `qwen3_vl_for_conditional_generation.cpp:144`；文本 wrapper | r9固定文本wrapper同源一致；无视觉塔 | **该固定源码仅构造language_model并转发input，未实现视觉塔，不得标为VL已支持** |
| videonsa | `videonsa_for_conditional_generation.cpp:279`；NSA/sparse attention、视觉 | r9真实static NSA dense拼装路径同源一致 | selected-block非完整稀疏算法；paged owner、Take/视频图像未测；原`:323-326`明确拒绝paged decode |

## 53 个算子类的真实 LM 调用缺口

下表覆盖 inventory 的全部 53 个类。成功模型只证明选定配置走通；当前 eager `execution_report.operator_count=0`（graphs_disabled），没有采集逐算子计数，因此不发布“53/53 已调用”之类结论。表中“路径”来自固定源码条件与真实输入，不替代逐分支动态 trace。

| 算子类 | 当前路径证据与仍缺的 LM 条件 |
|---|---|
| Add、Argmax、Cast、Copy、Embedding、Fill、FusedAddRmsNorm、Gemm、Mul、RmsNorm、RotaryEmbedding、SiluAndMul、Softmax | Qwen/MoE/Mamba 等主链已执行；不能推定所有短/长重载、bias、alpha/beta、转置、out alias、FP32精度、零长输入都由 LM 触发。独立实例协议测试另计。 |
| FlashAttnVarlenFunc、FlashAttnWithKvcache、ReshapeAndCacheFlash | r7 static、r2 old finite-window/paged/flash；缺多请求非均匀长度、跨页、物理row重排、MLA、非默认softcap/alibi等；r2扩展已在最终r9同源对照。 |
| CausalConv1d、ChunkGatedDeltaRule、FusedGatedDeltaNetGating、RecurrentGatedDeltaRule、Sigmoid、Silu | r7 GatedDelta/Mamba 指定形状；Qwen3.5选定mixed-state已在r9对照；Kimi3明确原拒绝；缺其他排列/状态/层序，decode state复用/回滚与Graph组合。 |
| MambaSelectiveScan | r7 Mamba 指定 state16/conv4/FP32；其他扫描形状/精度/并行未测。 |
| DeepseekMoe、MoeAlignBlockSize、MoeFusedDense、MoeFusedGate、TopkSigmoid、TopkSoftmax | r7 qwen3_moe 的固定代码创建 FusedMoE/CudaFusedMoeRunner，成功路径经 TopkSoftmax、MoeAlignBlockSize、MoeFusedDense；扩展r5 old另补TopkSigmoid/MoeFusedGate及correction bias/group选择，且最终r9已同源对照。以上不是逐调用trace。Deepseek专用MoE、其他group/softcap、EP dispatch/combine仍缺。 |
| I8Gemm、PerChannelQuantI8 | r2 old W8A8与最终r9同源一致；缺 bias、不同scale/TP/Graph。 |
| W4MarlinGemm、W4MarlinParameters、W4MarlinRepack | r2 old AWQ/GPTQ原finalizer/执行与最终r9同源一致；缺其他group、act-order、TP与真实量化权重。 |
| PerTensorQuantI8、PerTensorDequantI8 | r2 old KV-int8 在 Runtime 设备检查处拒绝，不能计入算子真实成功调用；r9已匹配原拒绝；进一步支持属于原LM能力工作。 |
| Convolution、Gelu、LayerNorm、Cat、QuickGelu、Relu、Mrope、UpsampleBicubic2d、UpsampleBilinear2d、Sum、Take | GPT2 old已有LayerNorm/GELU；MiniCPMV old真实pixels已有Convolution/vision；Qwen3.5和VideoNSA old已有文本Mrope，Kimi2.5实际Q/K拼接Cat、VideoNSA压缩块Sum，均已在最终r9同源对照。QuickGelu/Relu/两类resize/Take及其他视觉mRoPE仍缺实际分支。Bicubic为锁定A100 profile的API-only，不能填CPU fallback。 |
| Pad、RowL2Normalize、SeparateTableRope、Tril、Triu、TopKTopPSamplingFromLogits | 第三批old补DeepseekV2值维padding与FP32 generic mask(Triu/Tril)，第二批old补ChatGLM/GLM4 GPT-J旋转，均已在最终r9同源对照。Baichuan2归一化、其他独立表/不整齐padding和非greedy采样仍缺。temperature=0只证明greedy，不覆盖top-k/top-p随机分支。 |

具体缺口入口：`layers/attention/backends/static_attn.cpp:95-135` 选择 Varlen/cache/generic；`:240-304` 的 GemmConfig::FullFp32 + Triu/Tril mask 路径与半精度Flash不同。`layers/moe/router/topk_router.cpp:129-172` 明确分 Softmax、Sigmoid、FusedGate；`models/deepseek_v2/deepseek_v2_moe.cpp:218` 有独立 DeepseekMoe。`layers/rotary_embedding/rope.cpp:271/325/376/391` 分 SeparateTableRope/Mrope；`models/videonsa/videonsa_attention.cpp:145/235/534` 和 `videonsa_vision.cpp:412` 才包含其特定 Sum/Take。`pybind11/bindings.cc:71` 的 RowL2Normalize 属于加载阶段调用，不能只看 forward。

MoE 已执行路径的具体依据是 `models/qwen3_moe/qwen3_moe_sparse_moe_block.cpp:21/47` 创建并调用 FusedMoE；`layers/moe/fused_moe.cpp:65-70` 固定 CudaFusedMoeRunner；`layers/moe/runner/cuda_fused_moe_runner.cpp:178/232` 提交 Align 与 Dense。不能把已存在的 `layers/moe/legacy` 目录当成这次运行实际选择的后端。

4 个配置类型也要分支验收：`Config::Automatic`/显式 slot/default mapping；`FlashAttnWithKvcacheConfig` 的静态 decode capacity/逻辑长度；`GemmConfig` 的 FullFp32/DefaultFast 与 CanMake 后选择；`TopkSoftmaxConfig` 的非零 softcapping/bias。编译可见不代表这些状态已经在模型中生效。

## 后续批次与验收门槛

1. r9已完成36成功配置及4原拒绝的逐项对照。更换DSO、LM wheel、原runner、fixture或依赖时必须重新生成绑定该制品的证据，不能复用r9通过记录。Qwen单请求、小检查点reset、token-only、W4字节审计等边界继续保留。
2. 独立 dense 工厂与融合原key加载的旧版基线已建立，继续补Baichuan2归一化、官方权重/其他dtype/tied/分片加载，以及fm9g注册别名各自输入。
3. Deepseek普通/MLA、MoE路由与Qwen3.5 mixed-state旧版基线已建立，r9对应对照已完成；继续Deepseek专用MoE、更多router/runner/EP组合与Kimi3专用mixed state。对每类remapper逐键核验原始权重和加载后派生关系。
4. 补Ernie、VideoNSA、Qwen3.5、Kimi的真实非空媒体及元数据；Eagle已建立真实target hidden输入基线，但仍需speculative完整调度。原来不支持的SiTU/KDA/MXFP4、Bicubic或Graph动态视觉路径单列，不新增stub/fallback后宣称替代成功。
5. 扩至TP/EP/Graph、非均匀动态batch、多页复用、异步加载、tie/sharded checkpoint、sampling、错误恢复等；先定义可观察oracle，再执行。最后才是长稳态、真实业务权重与性能资格，不能由小权重逐字节相等替代。

固定 LM 与其构建脚本始终只读。工具改善、合法新fixture输入、原模型不支持、候选新回归四者分别留证；每一批都用新目录，不能覆盖原失败日志或既有 r7/r1 发布候选证据。
