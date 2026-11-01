# r12 CPU SDK 扩展与生命周期独立验证

本目录保存 2026-11-01 的实际验证结果。旧 r6/r1 证据没有覆盖或改写。

## 实际执行与输入

- 远端源码由 r12 归档覆盖到 `unified-source-r9/InfiniOps-next`；归档 SHA256
  为 `03a7f4232a0516cb21c5f4f9dca5529fbdf400a0e106f63a82e3146f16b5f3ed`。
  覆盖验证见 [source-overlay.json](source-overlay.json)。
- 使用 26 节点 GCC 13.3 与既有 `linux-unified-r6/rt-prefix` CPU-only RT；
  本次不重新构建 RT，也不执行 GPU。RT 来源链见历史
  [r6 foundation 报告](../unified-a100-26-r6/foundation-report.json)。
- [provenance.json](provenance.json) 保存完整顶层命令、远端路径及制品指纹；
  [report.json](report.json) 保存 40 条实际命令、返回值、日志哈希、RT 检查和
  252 个选定源码文件的哈希。所有命令返回 0，源码检查前后未变；下载后与
  本地当前文件逐项比较，0 mismatch。所有命令日志哈希复核通过。
- 远端原始证据包 [evidence.tar.gz](evidence.tar.gz) 的 SHA256 为
  `5358dd51d4069d61dc020581e3d200e187fdc1fbd69281297e4139eb1943a349`。
  解出的 `command-*.log` 和 `driver.log` 可直接审阅。

## 通过范围

1. 安装后独立消费者使用公开 legacy 与 functional 接口；许可证文件字节匹配。
2. 单文件外部 Add provider 接入、安装消费以及全部共享用例执行；默认实现未被抢占。
3. 同一构建目录删除外部 provider 后重新配置，无残留注册或执行。
4. disposable 源码副本仅新增 `contracts/mul.json`、`providers/cpu/mul.cc`、
   `tests/suites/mul.json` 三个文件；共享套件和安装后套件实际执行，核心修改数为 0。
5. out-of-tree 新契约与 helper TU 接入；删除契约和实现后重新配置、安装，无残留生成头。
6. OFF SDK 中人工保留历史 `compat/enabled.h` 后，消费者编译期确认仍为 OFF，
   并执行成功。这是模式选择回归测试，不代表所有 ON 安装残留文件已被清理。

本链条范围仍为 **CPU float32 二元契约扩展与安装基础**。
没有验证 LM 模式下任意新契约扩展、任意 schema、所有硬件或性能；
`sdk_qualified` 保持 false。

## 借用参数与生命周期复核

- [borrowed-protocol-report.json](borrowed-protocol-report.json) 是本地 GCC 8.3
  实际编译八个生成桥接 TU 与完整协议测试的记录；编译和执行均返回 0，
  编译期间输入哈希不变。对应日志保留在同目录。
- 独立 [lifecycle-probe.cc](lifecycle-probe.cc) 及
  [lifecycle-report.json](lifecycle-report.json) 验证：准备参数和 Registry 销毁后
  Plan 仍可执行；执行时重新检查 supports，拒绝时不执行；缓存异常后重新准备，
  不重试失败执行；同键递归使用独立 kernel；执行期间 clear 不销毁活跃 kernel，
  随后正确清理旧代缓存；不同 Registry 身份隔离。
- 代码复核确认 `Plan::run` 保留 validate、metadata match、supports、workspace 检查，
  然后执行；Plan 不保存借用 Args，ImportedKernel 不保存参数 tuple。
- 本地工具单测：`test_verify_sdk.py` 8 项、`test_codegen.py` 8 项、
  `test_compat_codegen.py` 5 项全部通过，日志在 `local-*.log`。

这些为同步 CPU 功能与生命周期证据。不得将其解释为 GPU 异步资源、图捕获、
性能非劣性或生产切换资格；性能初筛暴露的问题必须由新的独立实测判定。
