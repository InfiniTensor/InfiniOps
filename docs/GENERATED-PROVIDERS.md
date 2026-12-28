# 生成式 Provider

公共 API、语义和测试用例由 InfiniOps 维护。第三方库只是实现来源。仓库保存
`contracts/<family>/<op>.json`、`suites/<family>/<op>.json`、包内的
`provider_adapter.py`、适配头和有依据的能力限制。生成的翻译单元与探测清单留在构建目录。

## 选择构建

在已配置 InfiniRT 的构建命令中加入以下选项。每个目标设备使用独立构建目录和匹配的 SDK。
`TORCH_ROOT` 指向包含 include 和 lib 的 torch 包目录，可以与运行生成器的 Python 环境不同。

```sh
cmake -S . -B build-aten -DCMAKE_PREFIX_PATH="$RT_PREFIX" \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_PORTABLE=OFF \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DBUILD_TESTING=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=common/aten/operators \
  -DINFINIOPS_ATEN_DEVICE=cpu -DINFINIOPS_ATEN_TORCH="$TORCH_ROOT" \
  -DINFINIOPS_ATEN_MODE=both
cmake --build build-aten --target infiniops
```

- `manual` 保持已有包的默认行为。`generated` 只编入生成适配与设备、流支持。`both` 同时启用两类实现。
  设备工具链选项见 [ATen 算子包](ATEN-OPERATORS.md)。
- CUDA 上可以追加 `nvidia/flashinfer/generated` 包，指定
  `INFINIOPS_FLASHINFER_INCLUDE`、`CMAKE_CUDA_ARCHITECTURES`，并同时编入覆盖目标输入域的
  原生包。详见 [FlashInfer 包](../providers/nvidia/flashinfer/generated/README.md)。
- 例如 `-DINFINIOPS_GENERATED_aten_ONLY='arithmetic/sin;arithmetic/cos'` 强制生成指定映射。
  缺失或签名不匹配将使配置失败。用 `INFINIOPS_GENERATED_aten_EXCLUDE` 显式排除。
  FlashInfer 用相同前缀，将 `aten` 替换为 `flashinfer`。参数均采用完整契约路径。
  必选项只要求该映射能生成，实际支持的 dtype 和布局仍由设备和实现决定。

## 映射与回退

1. 在现有契约中检查数学语义、参数顺序、默认属性、类型提升、输出别名、空张量和写入约束。
   同一语义的不同拼写共享一个契约，多个库可以实现它。禁止直接按名称导入所有上游重载。
2. 每个适配器用 `catalog()` 列出已审核的映射。`generate(ctx)` 读取目标 SDK，
   用 `watch` 跟踪输入，按 `selected` 过滤，逐项 `emit` 或 `skip` 并说明原因。
   缺项、重复或注册锚点冲突均失败。修复生成器后，重新配置会重新解析所有选中项。
   清理旧分片只涉及前一次生成清单内的文件。构建目录下
   `generated/providers/<包>/<设备>/manifest.json` 记录分片、哈希、元数据和跳过原因。
3. 现有注册先执行。没有已有实现时，生成实现可以成为默认实现。有同设备实现时，
   生成式 ATen 作为域扩展，在默认实现不接受当前绑定时参与选择。FlashInfer 的纯函数
   可参加已有在线调优，带原地写入的变体只允许显式选择。只有一个受限实现时，
   不满足条件的输入仍可能无解。需要在同一 SDK 中编入可替代的实现。
4. 选择发生在执行前。指定实现 ID、执行失败或已经发出写操作后禁止自动重试。
   从不通过复制到 CPU、Portable、降精度或放宽误差来补足能力。ATen 借用调用方张量，
   绑定显式流并禁用自动混合精度。PrivateUse1 需要设备注册，只有经验证的版本与算子允许
   使用 Composite。厂商分支即便 Torch 主版本相同也要单独做真机验收。
5. 视图与别名、多输出、动态形状、随机状态、稀疏或量化布局、需要提前规划工作区或存在
   分阶段舍入约束的 API 需独立契约或专用适配模板。在此之前记录缺口，保留可用的既有候选。

## 验证

`tools/check_operator_catalog.py` 只验证源码中的声明与映射。下列命令用标准 runner 的
显式流、直接调用记录核对每条正例。传入同一设备上启用 `--native-only` 的完整日志，
以及与该 SDK 对应的归一化 tensor_cases 目录。可加入同一目标配置下其他包的验证日志。
覆盖结果列出每条用例实际命中的实现 ID；多个日志的并集无法证明某个单独构建已注册所有候选。

```sh
python3 -B tools/check_provider_coverage.py \
  --manifest build-aten/generated/providers/aten/cpu/manifest.json \
  --suites "$NORMALIZED_CASES" --output coverage.json --strict validation.log
```

工具要求精确匹配用例哈希。仅有默认调用、预期拒绝或实现不接纳的记录不会计为正例命中。
`--strict` 在正例覆盖不全时返回非零。未命中可能来自缺失实现、未选用例或测试数据变化。
非法输入、显式流行为、后端告警与性能仍需另行核验。

## 函数式扩展

[ATen 函数式扩展包](ATEN-FUNCTIONAL-PACK.md) 描述多输入、多输出、列表、属性和一阶自动微分的批量接入，以及按设备和 SDK 核验的方法。

## 联合组装与职责边界

同一契约可以同时提供原生实现和生成实现。指定实现的正例只证明该实现接受了这组输入。组装时如果出现多个候选，需另查公开入口是否仍有默认实现。以下命令读取同一设备的上一版 ATen 准入记录和本轮完整联合日志，生成供复核的独立策略包。

```sh
python3 -B tools/aten_pack/defaults.py previous.csv joint.log build/proposal \
  --device "$DEVICE" --sha256 "$LIBRARY_SHA256" --policy path/to/package.json
```

- 对每个已有策略文件传一次 `--policy`。已有默认、未通过的输入、设备不匹配或同名但用例摘要不同均不能作为自动补齐的依据。历史 CSV 省略提供方 ID 时，仅使用已在导出阶段核对过实现身份的 ATen 记录。
- 查看 `report.json` 的未覆盖范围。建议仅针对完全缺少默认入口的契约，先比较候选通过的输入范围，再比较共同输入上的相对耗时。样本覆盖不代表所有形状、精度或步长都支持。
- 把复核过的目录追加到 `INFINIOPS_PACKAGE_PATHS`，重新链接库和测试驱动。重新验证所有公开入口、指定实现、预期拒绝、精度探测和显式流。策略使用现有 `fallback_device_defaults`，只在组装时补充默认选择。运行中某个实现拒绝输入时，不能把这次调用记为另一个实现的成功。
- 更换设备、SDK、实现或生成器后保留原始候选和失败证据，重新生成和验证。不要将某台机器的建议策略写进通用算子定义。

[InfiniRT](RT-EXECUTION.md) 负责分配、存储引用、设备与流的生命周期，以及异步操作的依赖。张量存储重绑遵循 [storage::rebind](STORAGE-REBIND.md) 的所有权约束。InfiniOps 负责数学语义、参数和别名检查、具体布局与量化格式、候选选择及在调用方流上的执行。路由索引、页表与状态张量由调用方传入。缓存淘汰、批次调度、模型名称和业务策略不属于算子契约。

### 离线筛选即时调用候选

```sh
python3 -B tools/aten_pack/preferences.py forward.csv reverse.csv build/trial-preferences \
  --device "$DEVICE" --group-layout --exclude-manifest "$EXTERNAL_MANIFEST"
```

先对相同设备、库摘要、用例与入口独立测量两对相反顺序的交错调用。每张 CSV 每行对应一个用例的一个入口，列包括 `device,case,case_hash,provider,baseline,candidate,a1,a2,b1,b2`。库和用例采用 SHA-256。A 和 B 分别代表旧库和候选库，数字表示该版本第几次测量，值为同步调用耗时中位数，单位微秒。每个输入的指定实现和默认入口必须来自同一轮次。

- 工具筛选公开入口在四次比较中持续退化、且同库指定实现有足够优势的候选。指定实现可以复用准备结果，公开入口可能需要重新准备。实际收益必须在重建后的公开入口复测。
- 默认按整个契约审查。可选的 `--group-layout` 从可核对摘要的测试样本中提取首个有效张量的 dtype、是否有空张量及是否有非连续视图。不会把测试名称、输入值或特定维度常量写入执行逻辑。该分组不能证明未测规模也获益。
- 每个外部在线候选包传一次 `--exclude-manifest`，额外排除项可用 `--exclude`。需要重新测量的实现不要沿用旧数据。生成包须在相同 SDK 上单独组装，不与已有 IOT1 策略同时启用。
- 仅对即时调用建议优先实现。原始默认的适用范围、显式选择、已缓存与长期持有的计划保持原有语义。优先实现资格不符时仍走原始路径，执行失败后不得再次提交。按设备、包组合和编译选项归档测量记录。不要把试验目录或实验策略签入通用源包。
