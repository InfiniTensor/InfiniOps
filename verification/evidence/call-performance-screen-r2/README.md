# r2 Add64 性能初筛证据

本目录仅记录公开旧接口的 Add64 微基准与分配诊断，不是模型性能资格或完整兼容性结论。旧 SDK 为 `legacy-sdk-r2/sdk`，候选为 `lm-native-a100-r2/sdk`；两者使用相同固定基准源码、编译参数、CPU 0 亲和性及 `OMP_NUM_THREADS=1`。CPU、GPU 各进行 10 对 AB/BA 交替测量，初始化与预热独立记录。

120 条原始测量均通过独立固定预期值校验，源码、runner、二进制和加载库哈希见各子目录及 `local-integrity.json`。r2 候选核心库 SHA256 为 `1f4c70d9f14de51ac2c1b63644bb75b02c993ce214fba93983ceb7f4e4c2ed19`。

| 指标 | 候选/旧版配对中位数 | 结论边界 |
|---|---:|---|
| CPU Call 完成延迟 | 1.1385 | 10/10 对更慢，触发既定回退调查规则 |
| CPU prepared 完成延迟 | 1.3675 | 10/10 对更慢，触发既定回退调查规则 |
| GPU Call 批量提交 | 1.0227 | 10/10 对更慢；未触发 10% 调查阈值不等于通过 |
| GPU prepared 批量提交 | 1.0592 | 9/10 对更慢；保留旧端一次尖峰，不剔除数据 |
| GPU Call 逐次同步完成 | 1.0040 | 初筛，不能据此证明无回退 |
| GPU prepared 逐次同步完成 | 1.0149 | 初筛，不能据此证明无回退 |

`call-allocation-profile-r2-attempt2` 是独立诊断，拦截分配会改变运行开销，不能作为计时结果。它确认 r2 Call 每次 7 次分配，其中 6 次来自 TensorMetadata 的 shape/stride 向量，1 次来自内层 Handle 克隆；r2 prepared 每次 2 次 Handle 分配，旧版为 1 次。第一次诊断因缺少 CUDA 公共头搜索路径而编译失败，其日志保留在 `call-allocation-profile-r2`；第二次仅补齐该路径后完成。原始日志、报告和两个压缩包均保持原样。
