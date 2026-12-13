# 寒武纪 legacy 框架验证

MLU590 物理 7 卡，按既有双锁和空闲门禁运行，结束释放；候选由 InfiniOps-stable-base 552c83a 构建。原框架源码未改。以下均为单卡短样本，不代表全模型性能保证。

[构建后核对](lm-build-report.json)显示 InfiniLM 的 1,799 项输入与固定清单相同。
[InfiniTensor 的 997 个文件](tensor-source-check.log)来自只读挂载，构建后目录摘要与 A100 固定源一致。

## InfiniTensor（复用原二进制）
同一框架二进制与 RT，仅替换 SDK：基线 libinfiniops SHA256 `2b8615fe505055cdbc198ca4e803f3f0fd13a0d9472a7f6728bcff2f2243880b`；候选 `4b303d60a5c55cfb4f4305257d13b1e9f09ff997c1d595ae271e55d16a7eeb8a`。FP32 NormalizePool [1,2,4,4]，输出通过，32 次预热、256 次计时、端点同步。ABBA eager 旧 255.99/258.05 µs，新 213.59/214.24 µs；图重放旧 43.32/42.47 µs，新 42.73/42.38 µs。`tensor-abba.json` 含实际映射与 SHA。

## InfiniLM（复用原二进制）
同一框架与 RT，仅替换 SDK：兼容基线 `76974d5fdd53bf08125a515e7bc851e85f4cc67a4a3868f7e9e61a789b860593`，候选 `ae866f61fbff251c7a7a838f81f083b434e7e6b7a3f06d9996ff979bd72e94c7`。Qwen3-0.6B FP32、batch 1、输入17 token、16 decode，eager，5 次预热、10 次计时。ABBA 每臂 request 中位：旧 309.778/308.470 ms，新 306.584/312.855 ms；波动内未见明确退化。四臂 17 步 logits SHA 全一致。`lm-abba/` 为各臂原始运行日志。

更旧 SDK `76391c32…` 与此框架二进制不兼容，加载报告缺少 compat Copy binding，未进入设备推理；因此选用上述兼容基线。

## 源码重编
原版 InfiniLM 源码针对候选 SDK 的隔离重编及 wheel 打包通过，构建退出码 0。原版配套 wheel SHA256 `91d780f3d72e13cc8fc7e11e6d01acfde2c2f643735443f8d2e11227e3261af5`，候选 wheel `ccee7417c7f77cac6babe36f6e295578ef117cfb3372fc8d0f087f344b80f112`。原版 SDK `76391c32209ba25ad73bcde68c6ca480a4ef31e8d032cf9d6a2f3e8c74968d2e`，候选 `ae866f61fbff251c7a7a838f81f083b434e7e6b7a3f06d9996ff979bd72e94c7`。四臂独立加载对应完整 wheel，17 步 logits SHA 全一致。首轮 request 中位旧 302.729/303.301 ms，新 308.336/308.476 ms；框架和 SDK 均不同，不能将差额单独归因。原始日志见 `lm-rebuilt-abba/`。

InfiniTensor 原源码在独立容器以候选 SDK 配置并重编成功，设备实测同一 NormalizePool 输出通过；eager 208.89 µs、图重放 42.84 µs。实际框架库 SHA256 `9d8401f0e2309569231eb4d23cb6993edf9ca76ca76e4b278c8f2239e6f4b22f`，加载路径和全部制品哈希见 `tensor-rebuilt.json`；该单次结果为功能验证，不作为新的严格性能对照。


追加一次独立 ABBA（保留首轮），四臂 17 步 logits SHA 同样一致。每臂十个热样本的 reset 中位：旧 6.141/6.170 ms，新 6.123/6.175 ms；request 中位：旧 304.079/303.136 ms，新 310.091/306.234 ms。request 不含 reset；首轮 reset 旧 7.313/6.296 ms、新 9.536/6.184 ms，波动明显。两轮使用不同原版与重编框架 wheel，差额无法仅归因 SDK。追加原始记录见 `lm-rebuilt-abba-repeat/`。
