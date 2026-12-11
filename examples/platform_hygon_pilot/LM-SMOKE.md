# Hygon 固定 InfiniLM 首次实机验证

使用 DTK 26.04、gfx936、C++17、ABI 0。固定 InfiniLM
`1b005e15ad3a0f965935a645d46f3b69abe12314` 和旧 InfiniOps
`1ca4777610d77e9063fffdb975ab35da8466104d`。InfiniRT、InfiniCCL 及依赖
从同一份 [stack.lock.json](../../profiles/infini_lm/inputs/stack.lock.json) 恢复，
两个 LM wheel 使用逐字节相同的 RT/CCL。

## 冻结基线和候选

已复验的固定源码清单在 53 个 LM 算子族中找到 17 个海光原生算子、3 个同算子的
可选 ATen 档，以及两个独立的链接 Attention slot 16。只有已安装旧 SDK 的导出、
能力查询与运行结果才能确定实测支持范围。其余 34 个族在冻结源码中未找到海光
专属实现。扩展包的 Fill、Triu、Tril 是显式试验能力。[海光路由清单](../../verification/evidence/contract-progress-20261117/domestic-fixed-lm-route-candidates.json)

在已授权海光作业中操作。以下命令在隔离目录执行。准备 `NEXT_SRC`（当前仓库快照）、
`FIXED_OPS_SRC`（锁定旧源码，目录名为 InfiniOps）、`OLD_SDK`（固定旧 SDK
安装前缀）、`OLD_SDK_LOCK`（完整旧安装树哈希）及可写的 `RUN_DIR`。保留旧
RT、CCL 的 `install_manifest.txt`，用于按原制品组装候选。

```sh
DTK_CUDA=${DTK_CUDA:-/opt/dtk/cuda/cuda}
"$DTK_CUDA/bin/nvcc" --version
python3 -X utf8 -B "$NEXT_SRC/verification/tools/audit_lm_platform_routes.py" \
    --source "$FIXED_OPS_SRC" --output "$RUN_DIR/routes.json"
nice -n 10 cmake -S "$NEXT_SRC" -B "$RUN_DIR/ops-build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$DTK_CUDA/bin/nvcc" \
    -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA" -DCUDAToolkit_ROOT="$DTK_CUDA" \
    -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 \
    -DCMAKE_PREFIX_PATH="$OLD_SDK" -DINFINIOPS_ENABLE_LM_COMPAT=ON \
    -DINFINIOPS_ENABLE_NVIDIA=OFF -DINFINIOPS_HYGON_LM_PRIMITIVES=ON \
    -DINFINIOPS_HYGON_STATIC_ATTENTION=OFF -DBUILD_TESTING=OFF \
    -DINFINIOPS_PACKAGE_PATHS="$NEXT_SRC/examples/platform_hygon_pilot" \
    -DPILOT_OLD_SOURCE="$FIXED_OPS_SRC" \
    -DPILOT_STACK_LOCK="$NEXT_SRC/profiles/infini_lm/inputs/stack.lock.json"
nice -n 10 cmake --build "$RUN_DIR/ops-build" --parallel 2
python3 -B "$NEXT_SRC/verification/tools/assemble_candidate_sdk.py" \
    --build "$RUN_DIR/ops-build" --legacy "$OLD_SDK" \
    --legacy-lock "$OLD_SDK_LOCK" --cmake "$(command -v cmake)" \
    --output "$RUN_DIR/assemble.json" --prefix "$RUN_DIR/new-sdk"
```

先在旧 SDK 冻结真实启用的路由。若原配方包含链接 Attention，记录厂商
`flash_attn_2_cuda*.so`、Torch 和 DTK 的哈希，再检查两个固定导出名和消费者源码。
海光使用裸 C 符号，匹配导出名只能确认符号存在。保留确切制品的发布 ABI 记录，
并完成原库加载、数值与 Graph 对照。旧 SDK 若启用其中任一路由，该路由仍是完整
替换门槛。

```sh
python3 -B "$NEXT_SRC/verification/tools/audit_linked_flash_attention.py" \
    --source "$FIXED_OPS_SRC" --device hygon --library "$OLD_FLASH_ATTN_SO" \
    --sha256 "$OLD_FLASH_ATTN_SHA256" --output "$RUN_DIR/linked-attention.json"
```

旧 SDK 确认启用链接 Attention 时，在上述候选 SDK 的 CMake 配置中加入
`legacy/providers/hygon/linked_torch`。原 `examples/platform_hygon_linked_attention`
路径继续指向同一个包。按旧 SDK 的实际路由选择
`varlen`、`kv_cache` 或两者。下例适用于旧 SDK 两条路由都启用。

从固定旧配方使用的 Torch 安装和 DTK HIP 头生成链接依赖清单。先保存这份清单，
随后供候选配置使用。

```sh
(
    set -e
    cd "$OLD_TORCH_ROOT"
    sha256sum include/c10/hip/HIPStream.h lib/libtorch.so lib/libtorch_cpu.so \
        lib/libc10.so lib/libtorch_hip.so lib/libc10_hip.so
    cd "$DTK_HIP_INCLUDE_DIR"
    sha256sum hip/hip_runtime_api.h
) > "$RUN_DIR/hygon-linked-dependencies.sha256"
```

```sh
-DINFINIOPS_PACKAGE_PATHS="$NEXT_SRC/examples/platform_hygon_pilot;$NEXT_SRC/legacy/providers/hygon/linked_torch"
-DHYGON_LINKED_ATTENTION_ROUTES='varlen;kv_cache'
-DHYGON_LINKED_FLASH_ATTENTION_LIBRARY="$OLD_FLASH_ATTN_SO"
-DHYGON_LINKED_FLASH_ATTENTION_SHA256="$OLD_FLASH_ATTN_SHA256"
-DHYGON_LINKED_TORCH_ROOT="$OLD_TORCH_ROOT"
-DHYGON_LINKED_HIP_INCLUDE_DIR="$DTK_HIP_INCLUDE_DIR"
-DHYGON_LINKED_DEPENDENCY_LOCK="$RUN_DIR/hygon-linked-dependencies.sha256"
```

这些参数随同原候选 SDK 配置传入。Torch 根目录取旧配方的 Python wheel 安装目录，
HIP include 指向同一 DTK 的头文件目录。沿用已冻结的 ABI 0 配方时，Python ABI 探针
可省略。若旧配方采用 ABI 1，新旧 SDK 及依赖均按同一 ABI 构建，并设定
`-DHYGON_LINKED_TORCH_PYTHON=/absolute/path/to/python`。两种入口使用同一个探针，
在设备不可见的子进程中导入指定目录的 Torch 并核对 SDK ABI。ABI 0 配方也可以设置
解释器来核对实际 ABI。配方接收指向同一实际 HIP 目录的 DTK 顶层别名，
核对两个入口头和五个直接 Torch DSO 的内容。安装验收继续核对实际加载的 HIP、BLAS、HSA
和其他传递依赖。实现包使用固定旧包装器、旧 slot 16
和公共 Attention 契约。安装后先对照旧签名的支持查询和实际加载的库，再用同一
输入验证 packed varlen、分页 KV、KV 更新和调用方 stream。只有通过实际捕获和
重放的组合才有设备图资格。宿主符号和源码检查用于构建验证。

### 可选 ATen 档位

固定海光源码的 Add 和 RotaryEmbedding 使用 slot 1，Gemm 使用 slot 2。三个手写
旧包装器沿用 ATen 当前 stream。现代 Plan 通过 HIP stream guard 绑定和恢复调用方
stream。按旧发布配方选择 `HYGON_ATEN_ROUTES`。仅启用 ATen 时也加入同一路径的
源码包，省略所有 FlashAttention 路由和 ELF 参数。例如以下参数启用三个档位。

```sh
-DINFINIOPS_PACKAGE_PATHS="$NEXT_SRC/examples/platform_hygon_pilot;$NEXT_SRC/legacy/providers/hygon/linked_torch"
-DHYGON_ATEN_ROUTES='add;gemm;rotary_embedding'
-DHYGON_LINKED_TORCH_ROOT="$OLD_TORCH_ROOT"
-DHYGON_LINKED_HIP_INCLUDE_DIR="$DTK_HIP_INCLUDE_DIR"
-DHYGON_LINKED_DEPENDENCY_LOCK="$RUN_DIR/hygon-linked-dependencies.sha256"
```

固定旧安装使用 `WITH_TORCH=ON` 并包含自动生成的 slot 8 时，再同时传入
`HYGON_ATEN_GENERATED_ROOT` 和 `HYGON_ATEN_GENERATED_LOCK`。前者指向该构建实际
使用的 `generated/`，后者为 JSON 对象，包含 `revision` 和 `files` 字段。
`revision` 填固定旧 Ops 提交，`files` 按 `torch/<op>/<op>.cc` 和
`torch/<op>/<op>.h` 记录生成源的 SHA-256。九个操作目录为 `argmax`、`cat`、
`fill`、`gelu`、`mul`、`relu`、`sigmoid`、`silu` 和 `softmax`。
用固定 Torch 的 `torchgen` 复现此目录时，allowlist 使用 ATen schema 名称。
`fill_` 和 `mul_` 生成的目录分别是 `fill` 和 `mul`。保持已发布清单的 SHA-256，
在 Linux 上用以下命令生成，由 provider 构建入口核对全部 18 个文件。

```sh
"$HYGON_LINKED_TORCH_PYTHON" "$PILOT_OLD_SOURCE/scripts/generate_torch_ops.py" \
  --ops argmax cat fill_ gelu mul_ relu sigmoid silu softmax
```

该选项同时恢复 CPU 的三个专用 ATen 档。通过独立 SDK 消费测试检查 CPU 与海光的
旧派发、实时输出和写入范围。ABI 1 的 LM 重编将验收配置的 `cxx11_abi` 设为 1。

### 组合配方的主机路由验收

在上述原生 LM 配方的独立构建与安装目录，保留固定 Torch、HIP、FlashAttention
及哈希参数，同时传入以下五个配置项。

```sh
-DINFINIOPS_PACKAGE_PATHS="$NEXT_SRC/examples/platform_hygon_pilot;$NEXT_SRC/legacy/providers/hygon/linked_torch"
-DINFINIOPS_HYGON_LM_PRIMITIVES=ON
-DINFINIOPS_HYGON_STATIC_ATTENTION=ON
-DHYGON_LINKED_ATTENTION_ROUTES='varlen;kv_cache'
-DHYGON_ATEN_ROUTES='add;gemm;rotary_embedding'
```

用该组合 SDK 的安装前缀和 `PILOT_OLD_REFERENCE=OFF` 构建
`examples/platform_hygon_pilot` 消费者，归档时把同目录的 `route_checks.h`
与 `consumer.cc` 一起纳入输入清单。在能加载上述锁定依赖的环境中运行消费者。

```sh
"$COMBINED_PILOT_BUILD/hygon_pilot" --check-combined-routes
```

日志列出 Add、Gemm、RotaryEmbedding 的旧索引、旧默认及两个现代 provider ID。
三个现代默认通过原生与 ATen 对同一组元数据的资格差异确认。两条 Attention
各检查旧 slot 16、旧 automatic 默认，以及公共 Plan 选中的 linked provider ID。
探针也检查其余原生路由和 Fill、Triu、Tril。GEMM 资格检查会查询当前设备序号。
运行只创建主机元数据和 Attention Plan，数值、DCU Graph 与整模结果另行验收。

纯原生 SDK 使用 `--check-native-routes`。只增加三个掩码的 SDK 使用
`--check-extended-routes`。普通 C++17 主机可用 `PILOT_ROUTE_FIXTURE_ONLY=ON`
运行 CTest，对合成索引与 provider 清单验证漏项、错项和多余项的拒绝逻辑。

用发布配方的 Torch 环境运行以下元数据消费者，检查独立安装的两份 SDK。纯原生
配方省略 `--python-host` 和 `--python-init-module`。

从旧版实际进程的映射记录冻结 `HYGON_LINKED_RUNTIME_LOCK`。JSON 以库文件族名
为键，例如 `libtorch_hip.so`、`libgalaxyhip.so`，值包含 `path`（绝对路径）及
`sha256`。清单列出旧链路实际使用的 Torch、FlashAttention、HIP、BLAS、HSA
等版本。通过下列选项比较两臂查询进程的实际映射，每个登记的文件族必须只有一条
实际路径并且内容一致。海光查询同时采集锁外的库路径。如果发现未登记的 Torch、
C10、FlashAttention 或它们同时加载的 DTK 依赖，查询对照拒绝出具回执，原始映射
保留在对应的 `queries.log`。冻结清单时使用旧版的路径和内容。运行期间才加载的库
在设备验收阶段复核。

```sh
python3 -B "$NEXT_SRC/verification/tools/check_lm_sdk_dispatch.py" \
    --baseline "$OLD_SDK" --candidate "$RUN_DIR/new-sdk" \
    --inventory "$NEXT_SRC/profiles/infini_lm/inputs/lm-inventory.json" \
    --output "$RUN_DIR/legacy-dispatch" --devices hygon --cxx11-abi 0 \
    --toolkit "$DTK_CUDA" --runtime-library-dir /opt/dtk/lib \
    --python-host "$PINNED_TORCH_PYTHON" --python-init-module torch \
    --runtime-lock "$HYGON_LINKED_RUNTIME_LOCK"

python3 -B "$NEXT_SRC/verification/tools/audit_hygon_aten_slots.py" \
    --compare-report "$RUN_DIR/legacy-dispatch/report.json" \
    --baseline-ops-sha256 "$OLD_OPS_SHA256" --candidate-ops-sha256 "$NEW_OPS_SHA256" \
    --rt-sha256 "$PINNED_RT_SHA256" --output "$RUN_DIR/aten-slots.json"
```

完整元数据对照发现差异时仍会写出报告。继续用第二条命令判定这三个档位来自哪一臂，
并保留完整报告核对其他算子。两臂都不提供某档时记录为 `ALTERNATE_STILL_UNAVAILABLE`。
若旧版提供该档，则记录候选的实际可用性、默认值和顺序，并追加固定 Torch／DTK
下的显式槽位执行、精度与 stream 恢复检查。

纯原生旧 SDK 可能缺少部分查询导出。保留上述严格模式的完整链接日志，然后在独立
输出目录重跑，追加 `--allow-unexported-baseline-queries`。工具保留编译器实际引用的符号
和旧版 ELF 导出，执行旧版可链接的全部查询以及候选的全量查询。每组要求旧版同时
导出实现索引和默认配置查询。候选在缺少旧查询的一组返回可用实现或可用默认值时，
对照失败。成功状态 `LEGACY_DISPATCH_EXPORTED_QUERIES_MATCH` 只覆盖已经配对的查询。
当前纯原生复验找到 24 组可对照查询，另有 29 组未导出，后续设备执行能力须单独验收。

按 [固定 LM 构建配置](../../verification/README.md) 准备两个绝对路径 JSON。
两者使用同一组源、依赖及 Python 环境锁，`cuda_root` 取
`realpath -e "$DTK_CUDA"` 的结果，`jobs` 取 2。若构建或独立装载需要
DTK 的附加库，按已核验的依赖清单把库的真实文件平铺到任务目录，
保留需要的 SONAME 名称并逐项核对哈希，再让两份配置的 `runtime_library_dir`
指向这同一个目录。构建工具会拒绝附加目录中任何符号链接。
分别使用 `OLD_SDK`、`RUN_DIR/new-sdk` 和独立的 `old-lm`、`new-lm`
输出。需要保留 `BUILT_AND_IMPORTED` 报告、源码 manifest 校验和 wheel 哈希。
若 Hygon 原构建依赖缺失，保留位置和失败日志。
令 `LM_PYTHON` 指向两份配置共用的 `environment_root/venv/bin/python`，用同一
固定解释器安装和执行 wheel。

```sh
python3 -B "$NEXT_SRC/verification/tools/build_lm.py" --config "$RUN_DIR/old-lm.json"
python3 -B "$NEXT_SRC/verification/tools/build_lm.py" --config "$RUN_DIR/new-lm.json"
"$LM_PYTHON" -m pip install --no-index --no-deps --no-compile --target "$RUN_DIR/old-site" "$RUN_DIR"/old-lm/dist/*.whl
"$LM_PYTHON" -m pip install --no-index --no-deps --no-compile --target "$RUN_DIR/new-site" "$RUN_DIR"/new-lm/dist/*.whl
```

## 固定版 InfiniLM 的构建环境

固定版 InfiniLM 使用原 Xmake 和 PEP 517 入口，从独立 SDK 前缀构建。该前缀包含
`include/infiniccl/infiniccl.h`。这是固定 InfiniCCL 正常安装时生成的头文件，
量化模块会直接引用。CCL 的头文件生成使用一次性源码副本。交给固定 InfiniLM
构建检查的五仓源码各自从封存归档解出，并核对原哈希清单。

构建工具会遍历并核对附加运行库和 Python 输入。构建用的 62 个运行库保存为普通文件，
Python 3.12 虚拟环境使用 `venv --copies`，两者的内容都按冻结输入校验。
设备复验沿用封存的厂商库搜索顺序和映射路径校验。wheel 中使用封存的 RT 和 CCL
二进制。原源码、构建命令和隔离导入证据随构建回执保存。
[固定 InfiniLM 构建回执](../../verification/evidence/contract-progress-20261117/hygon-fixed-linked-lm-rebuild-20261202.json)

## 首轮固定模型对照

当前正式设备验证输入使用[双 wheel 归档](../../verification/evidence/contract-progress-20261117/hygon-exact-kv-wheel-device-handoff-20261126.json)
和[独立 Graph／KV 归档](../../verification/evidence/contract-progress-20261117/hygon-exact-dtk-graph-kv-device-handoff-ready-20261126.json)。
两份归档绑定相同的新旧 Ops 及 RT，具体恢复和运行见[锁定双归档设备验收](#锁定双归档设备验收)。

选定空闲物理卡，记录完整 PCI 地址和该卡的空闲显存上限（MiB）。执行入口用
`hy-smi -d "$GPU" --showbus --showmeminfo vram --showuse --json` 查询。
每臂开始前间隔三秒取两次快照，退出后再查一次。历史验证卡为
7／`0000:f5:00.0`，本轮以实际设备为准。

从隔离目录运行，`DTK_LIBS=$DTK_CUDA/lib64:$DTK_AUX_LIB`，默认
`DTK_AUX_LIB=/opt/dtk/lib`。若使用其他 DTK 安装前缀，
厂商库的其余路径也按该次配方和内容锁填写。使用原 LM 的 CPU 引擎生成并冻结
FP32 一层 Llama，两版先严格加载同一份权重。B1、单 token prefill 加四步 decode
先观测旧配方的合法域。任一设备臂失败时保留错误、栈和执行阶段，另一臂使用同一
已冻结的检查点。每臂之间重做卡准入。

从已确认的 DTK 26.04 和固定旧 SDK 生成一份 JSON 内容锁。键为
`libcudart.so.12`、`libcublas.so.12`、`libinfinirt.so`、`libinfiniccl.so`，
值为对应文件的 SHA-256，以 64 个小写十六进制字符表示。将同一份只读锁传给两臂。
探针会在设备准入和写出结果前核对实际映射的库。

`verify_hygon_lm_pair.py --preflight` 在申请设备之前核对原构建回执、两份 wheel 和
独立安装前缀内的完整文件。安装源文件和二进制必须来自各自 wheel，pip 单独生成的
分发元数据可以存在。使用上面的 `--no-compile` 安装和下方的 `-B` 启动。

```sh
probe="$NEXT_SRC/verification/tools/probe_metax_lm_checkpoint.py"
smoke="$RUN_DIR/smoke-eager"
DTK_AUX_LIB=${DTK_AUX_LIB:-/opt/dtk/lib}
DTK_LIBS="$DTK_CUDA/lib64:$DTK_AUX_LIB"
OLD_OPS_SHA256=$(sha256sum "$OLD_SDK/lib/libinfiniops.so" | cut -d ' ' -f1)
NEW_OPS_SHA256=$(sha256sum "$RUN_DIR/new-sdk/lib/libinfiniops.so" | cut -d ' ' -f1)
python3 -B "$NEXT_SRC/verification/tools/verify_hygon_lm_pair.py" \
    --run-dir "$RUN_DIR" --preflight \
    --old-ops-sha256 "$OLD_OPS_SHA256" --new-ops-sha256 "$NEW_OPS_SHA256" \
    >"$RUN_DIR/preflight.json"
fixture_only() {
    arm=$1
    shift
    env -u LD_PRELOAD LD_BIND_NOW=1 LD_LIBRARY_PATH="$DTK_LIBS" \
        "$LM_PYTHON" -I -B "$probe" --device hygon --fixture-only --fixture-dtype float32 \
        --site "$RUN_DIR/$arm-site" --model "$RUN_DIR/model" \
        --hygon-dtk-cuda-root "$DTK_CUDA" --hygon-stack-lock "$RUN_DIR/hygon-stack.lock.json" "$@"
}
# 已从锁定验收包恢复 model 时，省略 --generate。
fixture_only old --generate >"$RUN_DIR/old-fixture.log" 2>&1
fixture_only new >"$RUN_DIR/new-fixture.log" 2>&1
```

完成 CPU 准备后，使用同一份锁定制品启动顺序运行的新旧两臂。入口在本机使用
按 PCI 地址的协作锁。同机协作者使用同一个锁目录，设备状态以每臂的快照为准。
将 `GPU` 设为当前容器中 DTK 运行时可见的序号，将 `BDF` 设为同一卡的完整 PCI
地址。入口按 BDF 解析 `hy-smi` 的卡号，空闲快照沿用该卡号，模型进程独立检查
DTK 序号的 BDF。若 SMI 依赖额外库目录，重复传入 `--runtime-library-dir`，两个
进程入口均使用这些目录。日志、退出码、输出和独立审计结果保存在新目录。使用归档里的工具时，
`NEXT_SRC` 指向归档解包根目录。

```sh
"$LM_PYTHON" -I -B "$NEXT_SRC/verification/tools/run_hygon_lm_smoke.py" \
    --run-dir "$RUN_DIR" --output "$smoke" --gpu "$GPU" --pci-bdf "$BDF" \
    --idle-vram-mib "$IDLE_VRAM_MIB" --dtk-cuda-root "$DTK_CUDA" \
    --runtime-library-dir "$DTK_AUX_LIB" \
    --old-ops-sha256 "$OLD_OPS_SHA256" --new-ops-sha256 "$NEW_OPS_SHA256"
```

独立审计只在两个原始进程均退出成功时生成 `pair.json`。它核对固定源和子模块、
两份 wheel 和独立安装前缀、与选定哈希匹配的实际 Ops、LM 扩展和项目库、DTK 锁和设备，
以及逐步 token、完整 logits 和执行报告。固定配方包含链接版依赖时，加上
`--runtime-lock "$HYGON_LINKED_RUNTIME_LOCK"`。入口先核对锁定文件的内容，再向两个
模型进程传递同一份快照。进程分别核对导入时已映射的已登记依赖和前向结束时的完整
登记清单，后者包括运行中才加载的库。若任一阶段观察到 Torch、C10 或 FlashAttention，
实际装载的相应库及关联 DTK 库必须出现在同一份锁中。归档中保留两阶段的路径、哈希及
清单摘要。
CPU 权重装载探针也接受 `--hygon-runtime-lock`，其第二次记录对应权重装载完成。
Graph 对照向入口加 `--graph`，使用新日志
目录与同一检查点。入口向两臂传递同一份 DTK 栈锁快照。若某臂超时，入口回收其进程组，
保存退出码 124 和超时记录，并在确认设备仍空闲后继续采集另一臂的诊断结果。
结果单列实际执行模式，以及四步 Decode
是否都观察到原生设备图。追加多 token prefill 前先记录旧版是否依赖链接 Attention。
为静态掩码扩展另建安装前缀和 wheel，打开 `INFINIOPS_HYGON_STATIC_ATTENTION`，
复跑独立消费者的 `--check-static-attention` 及 `--check-cache-write`。

在 DTK 26.04 上同时启用 `INFINIOPS_HYGON_SHARED_TRIANGULAR` 的独立 wheel
已经通过 P17 eager、P17 Graph 请求及 P124 加四步 Decode 的容量 128 场景。
P17 两种请求的完整 FP32 logits 相同，Graph 请求实际按 `no_matching_plan`
走 eager。严格配方对三项请求保留了旧版的 Prefill 拒绝。
[可选配方实机回执](../../verification/evidence/contract-progress-20261117/hygon-target-jammy-shared-static-opt-in-device-20261127.json)

功能对照后可以在新输出目录增加 `--screen-requests 30`，收集同一 B1/P1/D4 检查点
的缓存重置、Prefill 和四步 Decode 延迟。两个独立进程都先验证逐步输出，然后每臂
预热五轮。计时结束后会核对 token 序列和实际执行路径。输出保留每轮数据、中位数及
候选相对差值。每次启动贡献一个独立进程配对，只有全部请求和正确性证据完整才写出结果。
通过当前工作区的海光入口运行计时，模型与 wheel 仍使用归档锁定的文件。独立审计时
保留 launcher `preflight.json`、传入其中预先记录的同一 `--screen-requests`，并选择
尚未写入 `pair.json` 的副本目录。审计将复核预检中的模型、wheel 和栈哈希。

已冻结的旧成功路径与候选逐项一致后，正式性能比较仍须另行执行独占设备的 A/A 校准
与交替 A/B，初筛数据只用于性能归因。

## 独立混合设备图

用同一份 C++17 源码分别消费原 SDK 与候选 SDK 的安装 target。探针将 slot 0 GEMM、
RMSNorm 和 Add 放在同一条 DTK stream 上预热及捕获，检查原捕获标记、图内依赖、
捕获期输出哨兵和两次不同输入的回放。设备运行时决定捕获后的节点数量。
探针要求图中至少有一条连接不同节点的依赖，并检查每个算子两次回放的输出。
新旧两臂的节点数、边数和回放字节都必须匹配。
这条探针直接捕获设备图。LM 中实际的设备图和 host replay 仍由整模对照确认。

使用 DTK 的编译器和 LLVM 工具目录。若固定旧 SDK 的 ELF 依赖由其他 DTK 库间接
提供 `__kmpc_*`，将同一份已锁定的 `libomp.so` 显式加入两臂的链接命令。纯原生
参考的验证使用 `DTK_GRAPH_LINK_FLAGS="-Wl,--no-as-needed,$DTK_OPENMP,--as-needed"`，
其中 `DTK_OPENMP` 为该 DTK 安装的 `libomp.so` 绝对路径。
InfiniRT 独立安装时，设置 `GRAPH_INFINIRT_PREFIX` 为固定 InfiniRT 的安装前缀。

```sh
set -eu
for arm in old new; do
  if [ "$arm" = old ]; then sdk="$OLD_SDK"; else sdk="$RUN_DIR/new-sdk"; fi
  prefixes="$sdk"
  if [ -n "${GRAPH_INFINIRT_PREFIX:-}" ]; then prefixes="$prefixes;$GRAPH_INFINIRT_PREFIX"; fi
  cmake -S "$NEXT_SRC/examples/platform_hygon_pilot" -B "$RUN_DIR/mixed-$arm" \
    -DCMAKE_CXX_COMPILER="$DTK_CUDA/bin/nvcc" -DCMAKE_BUILD_TYPE=Release \
    -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA" -DCUDAToolkit_ROOT="$DTK_CUDA" \
    -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 \
    -DCMAKE_EXE_LINKER_FLAGS="${DTK_GRAPH_LINK_FLAGS:-}" \
    -DCMAKE_PREFIX_PATH="$prefixes" -DPILOT_SHARED_INPUTS="$NEXT_SRC" \
    -DPILOT_INSTALLED_MIXED_GRAPH=ON
  cmake --build "$RUN_DIR/mixed-$arm" --parallel 2
done
sha256sum "$RUN_DIR/mixed-old/hygon_mixed_graph" "$RUN_DIR/mixed-new/hygon_mixed_graph" \
  > "$RUN_DIR/mixed-build-artifacts.sha256"
```

用以下入口顺序执行新旧两臂。它与 LM smoke 共用基于 PCI 地址的协作锁，按 BDF
匹配 `hy-smi` 卡号并沿用每臂两次空闲准入和退出后复查。探针启动前验证
Ops、RT、DTK runtime／BLAS 和两份探针构建产物的冻结哈希。InfiniRT 按 Ops 目录、
DTK `lib64` 和额外运行库目录顺序查找，首个匹配项进入预检记录。两臂各自实际加载的
InfiniRT 必须匹配预检路径及冻结哈希。
`OLD_GRAPH_SHA256` 和 `NEW_GRAPH_SHA256` 分别取上述构建回执中旧、候选探针的值。
每臂都在同一独立验收目录下启动并保存
stdout、stderr、退出码、loader trace 和回放输出。若第一臂失败或设备已被占用，
入口会保留已有证据并退出。

```sh
set -eu
DTK_AUX_LIB=${DTK_AUX_LIB:-/opt/dtk/lib}
set --
if [ -n "${DTK_OPENMP_SHA256:-}" ]; then set -- --dtk-openmp-sha256 "$DTK_OPENMP_SHA256"; fi
if [ -n "${GRAPH_VENDOR_RUNTIME_LOCK:-}" ]; then set -- "$@" --runtime-lock "$GRAPH_VENDOR_RUNTIME_LOCK"; fi
if [ -n "${GRAPH_INFINIRT_PREFIX:-}" ]; then set -- "$@" --runtime-library-dir "$GRAPH_INFINIRT_PREFIX/lib"; fi
python3 -B "$NEXT_SRC/verification/tools/run_hygon_mixed_graph.py" \
  --old-consumer "$RUN_DIR/mixed-old/hygon_mixed_graph" \
  --new-consumer "$RUN_DIR/mixed-new/hygon_mixed_graph" \
  --old-consumer-sha256 "$OLD_GRAPH_SHA256" --new-consumer-sha256 "$NEW_GRAPH_SHA256" \
  --old-ops "$OLD_SDK/lib/libinfiniops.so" --new-ops "$RUN_DIR/new-sdk/lib/libinfiniops.so" \
  --old-ops-sha256 "$OLD_OPS_SHA256" --new-ops-sha256 "$NEW_OPS_SHA256" \
  --stack-lock "$RUN_DIR/hygon-stack.lock.json" --dtk-cuda-root "$DTK_CUDA" \
  --runtime-library-dir "$DTK_AUX_LIB" \
  --output "$RUN_DIR/mixed-evidence" --gpu "$GPU" --pci-bdf "$BDF" \
  --idle-vram-mib "$IDLE_VRAM_MIB" "$@"
```

审计复算各阶段数值，对比输出字节、节点数和依赖边数，并核对执行时实际初始化的
Ops、DTK/RT。加载 DTK `libomp.so` 时需要提供它的冻结哈希。新旧配方携带
额外厂商依赖时，`GRAPH_VENDOR_RUNTIME_LOCK` 按前述 JSON 格式冻结旧版这个探针
真实加载的厂商库路径和内容。若加载记录包含 Torch、C10 或 FlashAttention，锁必须
覆盖这些已观察到的库，以及同时加载的 HIP、HSA 和 HIP BLAS 依赖。两臂实际加载记录
须都满足该锁。最终回执封存两份探针
二进制的哈希和七份设备状态证据。

也可对完整目录使用 `verify_hygon_mixed_graph_pair.py` 独立重审。将
`--run-dir` 指向保存两臂和栈锁的目录并传入相同设备、SDK、哈希及厂商锁参数；
新回执还读取 `preflight.json` 校验两臂实际加载的 InfiniRT 路径。缺少预检路径的
历史目录只提供内容哈希核验，回执中 `infini_rt_path_verified` 为 `false`。
工具只在目标回执尚不存在时写出独立结果。该探针证据单独记录，整模 Graph 和
性能须使用固定版 InfiniLM 的端到端验收。

验收融合 Add＋RMSNorm 的旧对象协议时，将 `--fused-rms-rebind` 加到上述运行命令。
用同一份重新编译的探针分别链接两份 SDK。探针在 slot 0 以 epsilon 4 准备一次，
随后两次调用均传入 epsilon 121。第二次更换输入和残差的地址与 stream，并省略
准备时提供的 weight。两臂必须分别匹配独立参考、保留 padding，并逐位匹配两个
原位输出。回执单独记录四份融合输出的哈希。独立重审时也传入该选项。

用两份真实 DTK 26.04 产品验证过无 DCU 环境的准入失败路径。厂商 SMI 在 PCI
枚举阶段报告无 DRM 设备，两臂均未启动。
[准入回执](../../verification/evidence/contract-progress-20261117/hygon-dtk2604-mixed-graph-runner-admission-20261126.json)

## 锁定双归档设备验收

归档使用旧 Ops `1ecebc72…`、候选 Ops `412d7f60…` 和新 LM wheel `d8454640…`。
`WHEEL_BUNDLE` 和 `PROBE_BUNDLE` 分别指向证据记载的两个本地归档，`RUN_DIR` 是
已创建的空目录。脚本来自 `NEXT_SRC` 当前工作树。使用同一 DTK、Python 3.12 和
同一锁目录。重复运行时使用新的 `RUN_DIR`。将 `KV_DEVICE_BUNDLE` 指向
[显式设备绑定的三精度 KV 探针归档](../../verification/evidence/contract-progress-20261117/hygon-kv-explicit-device-handoff-20261127.json)，
即可按当前容器的 DTK ordinal 和完整 PCI 地址选择任意空闲卡。沿用原 Graph／KV 归档
里的旧探针时，省略 `KV_DEVICE_BUNDLE` 并使用 DTK ordinal 7、PCI `0000:f5:00.0`。

```bash
set -euo pipefail
printf '%s  %s\n' 63dce5225cb4dd79f93488aad0ab075511fa224ce6f30a20b8c2239387d01126 "$WHEEL_BUNDLE" \
  | sha256sum --strict -c -
printf '%s  %s\n' c4c2d503824a9f889df259592912048d68b1bcfb1611aaa92d6bcb751fb13947 "$PROBE_BUNDLE" \
  | sha256sum --strict -c -
LM="$RUN_DIR/lm"; PROBES="$RUN_DIR/probes"
mkdir "$LM" "$PROBES"
tar -xzf "$WHEEL_BUNDLE" -C "$LM"
tar -xzf "$PROBE_BUNDLE" -C "$PROBES"
for folder in "$LM" "$PROBES"; do (cd "$folder"; sha256sum --strict -c payload.sha256); done
if [ -n "${KV_DEVICE_BUNDLE:-}" ]; then
  printf '%s  %s\n' f20b291a26e8f40a1ef24cdb7d19b57a8eb241ac7c4358fed70dda4c75baff4b "$KV_DEVICE_BUNDLE" \
    | sha256sum --strict -c -
  KV="$RUN_DIR/kv-probe"
  mkdir "$KV"
  tar -xzf "$KV_DEVICE_BUNDLE" -C "$KV"
  (cd "$KV"; sha256sum --strict -c payload.sha256)
  kv=(--consumer "$KV/hygon_kv_write" --explicit-device
    --consumer-sha256 e54a1595084ff76eb2fa14ef7602b7599849bc1d007025545053526c5f74f3fd)
else
  test "$GPU" = 7
  test "$BDF" = 0000:f5:00.0
  kv=(--consumer "$PROBES/new/hygon_kv_write"
    --consumer-sha256 bdebb9206b2f3fddf2b64218d5811d4121ce67ee0c2a160db8a63711af9bd0b2)
fi
for arm in old new; do
  "$LM_PYTHON" -m pip install --no-index --no-deps --no-compile \
    --target "$LM/$arm-site" "$LM/$arm-lm"/dist/*.whl
  for library in libinfiniops.so libinfinirt.so; do
    cmp "$LM/$arm-site/infinilm/_lib/$library" "$PROBES/$arm/lib/$library"
  done
done
OLD_OPS_SHA256=1ecebc72120190fe7a84e393c011701fffa1c4e91254b7e144f6a170f6553c60
NEW_OPS_SHA256=412d7f60e34dd9b3444d283c7c0332187337b8f3689316921da99733c8a792fe
OPENMP_SHA256=4a990e7311defafdb32f9e17a236fda3a9f974d4634b4710e48a2d4a719ac1fc
TOOLS="$NEXT_SRC/verification/tools"
common=(--gpu "$GPU" --pci-bdf "$BDF" --idle-vram-mib "$IDLE_VRAM_MIB"
  --dtk-cuda-root "$DTK_CUDA" --runtime-library-dir "$DTK_AUX_LIB"
  --lock-dir "$DEVICE_LOCK_DIR" --hy-smi "$HYGON_SMI")
# 按目标 DTK 配方将其余运行库目录追加到 common，一目录一个 --runtime-library-dir。
smoke=(--run-dir "$LM" --old-ops-sha256 "$OLD_OPS_SHA256" --new-ops-sha256 "$NEW_OPS_SHA256")
"$LM_PYTHON" -I -B "$TOOLS/run_hygon_lm_smoke.py" "${common[@]}" "${smoke[@]}" --output "$RUN_DIR/eager"
"$LM_PYTHON" -I -B "$TOOLS/run_hygon_lm_smoke.py" "${common[@]}" "${smoke[@]}" --output "$RUN_DIR/graph-lm" --graph
"$LM_PYTHON" -I -B "$TOOLS/run_hygon_mixed_graph.py" "${common[@]}" --output "$RUN_DIR/graph-native" \
  --stack-lock "$LM/hygon-stack.lock.json" --dtk-openmp-sha256 "$OPENMP_SHA256" \
  --old-ops "$PROBES/old/lib/libinfiniops.so" --new-ops "$PROBES/new/lib/libinfiniops.so" \
  --old-ops-sha256 "$OLD_OPS_SHA256" --new-ops-sha256 "$NEW_OPS_SHA256" \
  --old-consumer "$PROBES/old/hygon_mixed_graph" --new-consumer "$PROBES/new/hygon_mixed_graph" \
  --old-consumer-sha256 5d240b5330610b6facb497093ca29c1e997e934b39f280b92752f957996d6802 \
  --new-consumer-sha256 f6cf311d54138e27465d95426c46273bcf44d9e223b8f064a07068742cca134d
"$LM_PYTHON" -I -B "$TOOLS/run_hygon_kv_write.py" "${common[@]}" --output "$RUN_DIR/kv-native" \
  --stack-lock "$LM/hygon-stack.lock.json" --dtk-openmp-sha256 "$OPENMP_SHA256" \
  --ops "$PROBES/new/lib/libinfiniops.so" --ops-sha256 "$NEW_OPS_SHA256" "${kv[@]}"
if [ "${SCREEN_REQUESTS:-0}" != 0 ]; then
  "$LM_PYTHON" -I -B "$TOOLS/run_hygon_lm_smoke.py" "${common[@]}" "${smoke[@]}" \
    --output "$RUN_DIR/screen" --screen-requests "$SCREEN_REQUESTS"
fi
```

整模 `--graph` 保留原路径选择并报告实际模式。独立 Graph 直接验证设备捕获和回放。
候选 KV 探针分别检查 FP32、FP16、BF16 的旧接口和类型化入口，对照独立预期值、
跨 stream 地址重绑和未写区域。显式模式在 `cudaSetDevice` 前复核 DTK ordinal 对应的
PCI 地址。两者各自产生回执。DTK SMI 空闲窗口和实际加载的
Ops、RT、CUDA runtime、BLAS 与 OpenMP 均进入探针证据。

## Copy 公共用例

用 `verification/hygon_copy` 分别消费两份安装版 SDK。在原版配置中传入
`-DHYGON_COPY_LEGACY_REFERENCE=ON`，候选配置使用默认值。构建使用相同的 DTK 编译器、
固定 InfiniRT 前缀和 ABI，沿用前述 DTK 链接参数。两份都读取公共 Copy 数据，检查
旧 slot 0、显式 Call、准备对象重绑以及零长度和同视图行为。候选还执行现代 Plan。

完成空闲设备准入后，向 `hygon_copy_conformance` 传入 DTK ordinal 与小写 PCI BDF。
保存实际加载的 Ops、RT 与厂商库，以及四条 `COPY_CASE_PASS` 和终态
`HYGON_COPY_CONFORMANCE_PASS`。用例检查重绑后的实际输出与 guard。
