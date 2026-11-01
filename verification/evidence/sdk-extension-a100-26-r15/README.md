# r15 CPU SDK 扩展与迁移增量门禁

本目录保存 2026-11-01 在 26 节点实际重跑的结果。此前 r6、r12 及失败证据均保留；本次没有修改核心源码，也没有使用 GPU。

## 输入与可复核记录

- r15 源码归档 SHA256：`9b6aa3a019eea01dd77c401be26a09f2e3a2af84fba9d4391d554f06eaf4d1a3`。它覆盖远端 `unified-source-r9/InfiniOps-next`；[source-overlay.json](source-overlay.json) 记录 2625 个文件的期望哈希。
- [driver.py](driver.py) 是实际执行脚本；[provenance.json](provenance.json) 记录 21 条顶层命令、逐项结果、日志哈希，以及全部 2625 个文件的执行前后哈希。前后均匹配该快照。
- [report.json](report.json) 记录 `verify_sdk.py` 的 40 条子命令，全部返回 0；40 份 `command-*.log` 已拉回，并在下载后复核哈希。该工具另记录 256 个选定源码输入的哈希。
- 根目录 Python 单元测试实际运行 28 项，全部通过，见 [root-python-tests.log](root-python-tests.log)。
- 使用 GCC 13.3、CMake 3.31.6 与既有 `linux-unified-r6/rt-prefix` CPU-only RT。本次仅核对固定 RT 源码与安装头、识别实际 DSO 指纹，**没有重新建立 RT 源码到二进制的构建链**；历史构建链见 [r6 foundation 报告](../unified-a100-26-r6/foundation-report.json)。
- 原始证据包 [evidence.tar.gz](evidence.tar.gz) SHA256：`806808a7a34e7432b7cf0d7761fb15891955f32aa330227352887dc9cd0fadb9`。[SHA256.json](SHA256.json) 保留原始 87 个报告、日志及脚本文件的哈希；[local-validation.json](local-validation.json) 记录下载复核。

下载时全部 256 个 SDK 输入仍与本地当前文件相同。全部 2625 个快照文件与本地比较时，仅 `docs/STATUS.md` 已在并行工作中更新；这不改变本次所测源码身份，旧快照记录未改写。

## 通过范围

1. OFF 安装 SDK 的独立公开接口消费者实际编译、运行。
2. 单文件外部 Add provider 接入、安装消费、共享套件执行；旧默认实现未被抢占；移除该 provider 后同目录重新配置、构建、运行。
3. disposable 源码副本仅新增 `contracts/mul.json`、`providers/cpu/mul.cc`、`tests/suites/mul.json` 三文件，共享及安装后套件实际执行，核心修改数为 0。
4. out-of-tree 新契约及 helper TU 实际编译、运行；删除契约与实现后重新配置、安装，无对应残留生成头。
5. OFF SDK 中人为保留旧 `compat/enabled.h`，消费者仍编译期确认 OFF 并运行成功。这验证模式选择，不代表所有历史 ON 安装文件均被清理。
6. 在独立 disposable 源码副本上，先实际构建 `LM_COMPAT=ON, NVIDIA=OFF` 的 CPU 库，然后对每项污染**直接增量构建**，没有在拒绝测试前手动重新配置：

| 污染 | 实际拒绝原因 |
| --- | --- |
| 改动已锁定 CPU Add 内核输入 | `Native input differs from the fixed source` |
| 改动已锁定公共声明 | `Public declaration differs from the fixed source` |
| 从 manifest 删除 CPU Add provider | `Native provider inventory differs from the fixed profile/source` |
| 删除 CPU Add provider 源文件 | `Missing migration input: src/native/cpu/ops/add/add.h` |
| 混入旧 `src/operator.h` dispatcher | `Unexpected or missing imported native source` |

五次拒绝均返回非零并匹配对应原因；每次旧 DSO 的 SHA256 均保持 `0acfa2c614164ef38284b2f07eb19c61b69cb42b70776218ace8efaff56c4534`。逐项恢复原文件后，显式重新配置和构建均成功、DSO 哈希不变；最终副本完整恢复。具体命令及失败日志完整保留为 `guard-*`、`restore-*`。

这些结果证明本快照的 **CPU 二元契约扩展、安装与迁移输入门禁**。不证明 LM 模式任意新契约、任意 schema、GPU 算子、完整 LM 模型或性能非劣性通过；`sdk_qualified` 保持 `false`。迁移 baseline 的 CPU 编译成功也不等同于新增 GPU 功能验收。
