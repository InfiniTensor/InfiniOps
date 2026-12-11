# 固定旧 SDK 的离线构建

此构建器使用 `profiles/infini_lm/inputs/stack.lock.json` 固定的源码，按 **InfiniRT → InfiniOps →
InfiniCCL** 顺序安装到一个全新 SDK 前缀。它只负责构建证据，不把构建成功称为
LM、通信、模型正确性或性能验收。`sdk_qualified` 始终为 `false`。

## 配方和输入

共同参数为 Release、CPU + NVIDIA、SM80、`_GLIBCXX_USE_CXX11_ABI=0`。
Ops 启用 linked sampling、原生 FlashAttention 和 W4 Marlin，禁用 Torch 与
Python 绑定，使用源码中的完整 NVIDIA inference profile；CCL 启用 NCCL。
固定执行工具为 CUDA 12.9、GCC/G++ 13.3、CMake 3.31.6、Python 3.12。
相较源码文档里的 CUDA 12.8，此处按本轮实机环境统一到 CUDA 12.9；基线和候选
必须使用同样工具与参数，构建器不会据此宣称已完成该工具链的运行资格验证。

准备已校验的源码与外部依赖后，保存如下配置。路径按实际 Linux 主机替换：

```json
{
  "schema_version": 1,
  "source_root": "/srv/infini-conformance/sources",
  "source_lock": "/srv/InfiniOps/profiles/infini_lm/inputs/stack.lock.json",
  "artifact_root": "/srv/infini-conformance/artifacts",
  "artifact_manifest": "/srv/infini-conformance/baseline/artifacts.lock.json",
  "output_root": "/srv/infini-conformance/runs/legacy-sdk-001",
  "jobs": 4,
  "toolchain": {
    "cmake": "/opt/cmake-3.31.6/bin/cmake",
    "python": "/srv/infini-conformance/build-env/bin/python",
    "cc": "/usr/bin/gcc",
    "cxx": "/usr/bin/g++",
    "nvcc": "/usr/local/cuda-12.9/bin/nvcc",
    "ninja": "/usr/bin/ninja",
    "patch": "/usr/bin/patch",
    "cuda_root": "/usr/local/cuda-12.9"
  }
}
```

所有路径必须是绝对路径。`output_root` 必须尚不存在，且不能和源码、依赖或
输入锁文件重叠。拒绝重复使用已有输出，包括上次失败的输出。Python 环境需
预装源码文档指定的构建工具依赖；构建器不会联网安装它们。若 CMake 来自
`pip --target`，应指向包内真实 CMake 可执行文件，避免依赖未记录的 PYTHONPATH。

旧 RT/Ops 的 CMake 会在源码目录生成文件。构建器先把三个项目原样复制到
`output_root/work-sources`，核对副本字节，再以副本作为 `-S`。副本内的生成物
允许变化，原始 `source_root` 前后必须通过 `check_sources`。不修改旧 CMake。

## 外部依赖清单

外部依赖必须提前取得并完成来源校验；此模块只读本地内容。外部源归档的固定
版本/归档 SHA256 见固定源码 `InfiniOps/docs/build-nvidia-inference.md`。
四个源码组件应对应该文档的 CUTLASS、FlashAttention、FA 私有 CUTLASS、
vLLM/Marlin；NCCL 的确切部署版本和来源另行保存。不能对未知来源的目录现场
生成一份 hash 后就宣称验证了来源。

`artifact_root` 下必须有八个互不重叠的目录，名称可由 manifest 的 `path` 指定：

| 组件键 | 内容 |
| --- | --- |
| `cutlass` | 普通 Ops CUTLASS 源码 |
| `flash_attention` | 固定 FlashAttention 源码 |
| `flash_attention_cutlass` | FA 私有 CUTLASS 源码 |
| `marlin` | 固定 vLLM/Marlin 源码 |
| `nlohmann_json` | 3.12.0 官方 release 源码，归档 SHA256 `42f6e95cad6ec532fd372391373363b62a14af6d771056dbfc86160e6dfff7aa` |
| `sampling` | site-packages 布局，含 `flashinfer_jit_cache` 及完整 `.dist-info` |
| `tvm_ffi` | site-packages 布局，含 `tvm_ffi` 及完整 `.dist-info` |
| `nccl` | `include/nccl.h` 和 `lib/libnccl.so`，以及来源所需其他内容 |

组件必须由普通文件组成；在依赖准备阶段将需要的链接解析成独立文件，构建器
拒绝符号链接、路径穿越和大小写冲突。sampling 与 tvm_ffi 目录要分别准备，
不能各自指向同一个 site-packages 目录。

清单结构如下；实际 `files` 必须完整列出全部文件，不能仅填示例所列一个文件：

```json
{
  "schema_version": 1,
  "components": {
    "cutlass": {
      "path": "cutlass",
      "files": {"include/cutlass/cutlass.h": "实际文件的64位小写SHA256"},
      "manifest_sha256": "完整files映射的规范化SHA256"
    }
  }
}
```

上面是结构示意，缺少七个组件和真实 hash，不能作为合格输入。对**已完成来源
校验且冻结**的八个目录，可用以下 Python 片段采集实际字节清单并独占写入新锁：

```python
from pathlib import Path
from conformance.sources import tree_manifest, manifest_digest, write_json_new
from conformance.baseline_build import COMPONENTS

root = Path("/srv/infini-conformance/artifacts")
components = {}
for name in sorted(COMPONENTS):
    files = tree_manifest(root / name)
    components[name] = {
        "path": name,
        "files": files,
        "manifest_sha256": manifest_digest(files),
    }
write_json_new(
    "/srv/infini-conformance/baseline/artifacts.lock.json",
    {"schema_version": 1, "components": components},
)
```

构建器对每个组件重新计算全树文件 hash，并检查新增/删除/修改。sampling 和
TVM FFI 的 `.so` 还必须匹配旧文档固定 SHA256，分发包 METADATA 必须分别为
`flashinfer-jit-cache 0.6.7+cu128`、`apache-tvm-ffi 0.1.10`，且保留 RECORD。
NCCL 要求主版本 2，其原始头与库包含在同一清单中。

四个源码依赖复制到本次输出下，通过四个显式 `FETCHCONTENT_SOURCE_DIR_*`
覆盖值供 CMake 使用；`FETCHCONTENT_FULLY_DISCONNECTED=ON` 禁止 FetchContent
获取缺失依赖。完整 Python 包及元数据复制进 `sdk/python`，库复制进 `sdk/lib`。
NCCL 库以 `libnccl.so` 和 `libnccl.so.2` 两个普通文件保存，避免依赖外部符号链接。
此流程不构成操作系统级网络沙箱。

## 调用及报告

主 CLI 集成调用约定：

```bash
python -m conformance build-baseline --config /absolute/build.json --output /absolute/plan-report.json
python -m conformance build-baseline --config /absolute/build.json --execute --output /absolute/execution-report.json
```

第一次默认 dry-run，仅校验输入并返回命令，不创建构建输出，不运行工具探测。
API 等价调用为：

```python
from conformance.io import read_json
from conformance.baseline_build import plan_build, build_sdk

config = read_json("/absolute/build.json")
plan = plan_build(config)                  # 校验失败时抛出异常；无文件写入
report = build_sdk(config, dry_run=True)   # 校验失败返回 INVALID
# 经调度在 Linux x86-64 主机执行：
report = build_sdk(config, dry_run=False)
```

CLI 在 dry-run 时仅 `PLANNED` 返回 0，执行时仅 `BUILT` 返回 0；其他情况均非零。
执行器使用参数数组调用进程，保存工具版本、全部命令、独立日志、环境和依赖
指纹。环境不继承外部编译 flags、LD_PRELOAD、用户 Python 路径或 CMake registry。
每个构建命令最长两小时；超时/中断终止该命令的进程组并保留失败证据。

执行结果保存在 `output_root/report.json`；CLI 的 `--output` 应使用另一条新路径，
避免独占写入冲突。`plan.json` 保留启动时计划，`logs` 保留每条命令的合并输出。
没有最终报告的中断目录不是成功结果，不应提升为基线。

只有所有工具探测、九条构建/安装命令、必需安装物检查，以及原始源码和依赖的
后置完整性检查都通过，才返回 `status=BUILT, sdk_built=true`。任一步失败即停止
后续构建，保留输出，返回 `sdk_built=false`。构建成功仍需后续独立完成安装消费、
加载来源、实际算子、多卡通信、LM 模型与性能验收。

本地 `test_baseline_build.py` 通过临时目录和替身 runner 验证流程正反例；替身成功
不是实际 Linux/CUDA 构建证据。
