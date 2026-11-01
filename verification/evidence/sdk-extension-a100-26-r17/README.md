# r17 CPU SDK 扩展与迁移增量门禁

本目录保存 2026-11-01 在 26 节点重新执行的结果。r17 包含新的缓存提交和 Handle 状态协议，因此没有沿用 r15 的通过结论；所有旧证据保持不变。本次不修改核心、不使用 GPU。

## 输入与复核

- 源码归档 SHA256：`b75f4d9896168c5396f0c1a7ad3152d08c792daf4c08581cd064c227310657f9`，实际源码目录为远端 `unified-source-r9/InfiniOps-next`。目录名称不是版本身份；[source-overlay.json](source-overlay.json) 记录 r17 的 3284 个文件及哈希。
- [driver.py](driver.py) 是实际执行脚本。[provenance.json](provenance.json) 保存 21 条顶层命令、全部日志哈希，以及 3284 个文件的运行前后哈希；前后均匹配该快照。
- [report.json](report.json) 保存 `verify_sdk.py` 的 40 条实际子命令，全部返回 0；它另记录 257 个选定源码输入。40 份 `command-*.log` 均已拉回。
- [root-python-tests.log](root-python-tests.log) 记录实际执行的 28 项 Python 单元测试，全部通过。
- 使用 GCC 13.3、CMake 3.31.6 与既有 `linux-unified-r6/rt-prefix` CPU-only RT。这里只验证固定 RT 源码与安装头一致并记录 DSO 身份，未重新构建 RT；其历史源码到制品构建链见 [r6 foundation 报告](../unified-a100-26-r6/foundation-report.json)。
- 原始证据包 [evidence.tar.gz](evidence.tar.gz) SHA256：`928462acf18a6ee4676192eaad9dd31708ae9f43dd5e1d642f7dac47bed54342`。[SHA256.json](SHA256.json) 列出 87 份原始文件的哈希；下载后全部复核通过，详见 [local-validation.json](local-validation.json)。

下载时，257 个 SDK 输入与本地当前文件全部一致。全部 3284 个快照文件与本地比较时，仅并行更新的 `docs/ARCHITECTURE.md` 不同；已测代码没有差异，原始快照证据未改写。

## 实际通过范围

1. OFF 安装 SDK 的独立公开接口消费者编译、运行。
2. 单文件外部 Add provider 接入、安装消费、共享套件执行，旧默认实现不被抢占；删除 provider 后同构建目录重新配置、构建、执行。
3. disposable 源码副本仅增加 `contracts/mul.json`、`providers/cpu/mul.cc`、`tests/suites/mul.json` 三文件；共享套件及安装后套件实际运行，核心修改数为 0。
4. out-of-tree 新契约与 helper TU 编译、运行；移除契约/实现后重新配置、安装，无对应残留生成头。
5. OFF SDK 人为残留旧 `compat/enabled.h` 时，消费者仍在编译期确认 OFF 并运行成功。这验证模式选择，不代表全部历史 ON 安装文件均被清理。
6. 独立副本先实际构建 `LM_COMPAT=ON, NVIDIA=OFF` 的 CPU 库，再逐项污染后直接增量构建。拒绝测试前不手动重新配置：

| 污染 | 实际拒绝原因 |
| --- | --- |
| 改动锁定 CPU Add 内核输入 | `Native input differs from the fixed source` |
| 改动锁定公共声明 | `Public declaration differs from the fixed source` |
| 从 manifest 删除 CPU Add provider | `Native provider inventory differs from the fixed profile/source` |
| 删除 CPU Add provider 源文件 | `Missing migration input: src/native/cpu/ops/add/add.h` |
| 混入旧 `src/operator.h` dispatcher | `Unexpected or missing imported native source` |

五次拒绝均非零且命中对应原因，原 DSO 哈希始终为 `77616692646ab0c368735ff4af870187a91436685941f18ffea34ca928389cd9`。每项恢复后重新配置、构建成功，DSO 哈希不变，最终副本完整恢复。所有失败和恢复日志保留为 `guard-*`、`restore-*`。

## 同快照核心与资源协议只读复核

未发现新的 P1 阻断。此结论来自本次源码复核，不能单独替代运行验证：

- 普通 `Plan::run` 仍依次保留结构/metadata、实时 supports 与 workspace 检查；普通 provider 未默认获得 legacy 执行族。
- legacy 族限定在锁定迁移 provider；Core 仍检查执行族和准备设备，provider 保留结构验证，原 native 负责其执行参数和资源校验。没有将 constructor supports 错当成跨重载执行条件，也没有宣称每个旧 native 都具备完整检查。
- legacy 路径先绑定 owning Clone 与独立执行字段，再验证结构；getter 不消费 pending，消费后才清标志。`set_handle` 成功后立即释放旧 owner，Clone 异常保留旧 owner。canonical 路径保留其先验证再绑定规则。
- Call 保留显式 workspace 优先、空 lease 交 native、短非空 lease 拒绝、有效 lease 两次 Clone 及提交期租约寿命；执行字段取自 effective Handle，保存的 Clone 不被覆盖。
- 缓存提交钩子没有引入第二套选择或缓存；失败保留对象仅针对 legacy facet，普通路径仍失效。递归活跃项使用独立临时 Plan，完整 metadata/config equality 与 Registry/Key 双 epoch 比较保持，保存的快照不借用输入对象。
- 本次复核的锁定 native workspace 查询来自准备时保存的字段；固定 budget 优化限于 qualified binding，普通 typed 运行仍查询 kernel。

这些结果仅证明本快照的 **CPU 二元契约扩展、安装、迁移输入门禁及上述源码边界**。未在本目录验证 GPU、完整 LM 模型或性能非劣性；`sdk_qualified` 保持 `false`。后续 GPU、模型与性能证据必须绑定各自实际源码和制品身份。
