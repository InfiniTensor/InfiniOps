# 当前已实测的算子接入方法

普通新增算子的三文件流程目前限定CPU float32二元broadcast规则、零或一个double
属性、disjoint输出。固定LM的53类旧接口、CPU/NVIDIA及量化实现已经通过另一条
迁移前端接入同一Registry/Plan；不能将旧接口迁移成功外推为任意新契约均已模板化。

## 已有声明，添加实现

在已有源码包的providers目录新增一个C++实现文件，引用已生成的公共契约，并用
`INFINIOPS_REGISTER_PROVIDER`提供注册锚点。完整单文件样例见
`examples/external_provider/add_reverse.cc`。实现不修改公共声明、核心、总头或公共用例。

普通实现必须满足原公共套件；实现支持域或算法边界需要新增用例时仍须补公共测试。
不能通过过滤失败用例缩小原有能力。现有默认由包级策略保持，新实现不会抢占旧slot。

选择外部实现目录：

```console
cmake -S . -B /absolute/fresh-build -DCMAKE_PREFIX_PATH=/absolute/rt-sdk -DINFINIOPS_PROVIDER_PATHS=/absolute/package/providers
cmake --build /absolute/fresh-build
ctest --test-dir /absolute/fresh-build --output-on-failure
```

## 没有声明，添加新算子

当前规则域内新增三份内容：

1. `contracts/mul.json`：公共契约及接口。
2. `providers/cpu/mul.cc`：实现及注册。
3. `tests/suites/mul.json`：公共数据及独立golden。

实际完整样例在`tests/fixtures/new_operator/`。验证工具把这三份文件加入临时源码
副本，比较所有原文件hash，随后构建、调用、安装并从SDK外部消费；中央CMake、
registry、总头和测试入口不需要手改。安装后的声明与suite会自动生成和导出。

新契约仅一个实现时可唯一选择；多个实现没有明确策略时必须拒绝，不能依靠加载顺序。
包级manifest可配置稳定默认，属于包或部署策略，不放入公共数学声明。

## 全部放在out-of-tree包

外部包使用`contracts/`、`providers/`、`suites/`目录，用一次包路径选择接入：

```console
cmake -S . -B /absolute/fresh-package-build -DCMAKE_PREFIX_PATH=/absolute/rt-sdk -DINFINIOPS_PACKAGE_PATHS=/absolute/external-package
```

这条路径重编并链接聚合宿主库，不是向已发布DSO动态注入代码。多TU实现允许helper
文件没有注册锚点；helper确实参与链接的测试已经执行。多源、外部库及新工具链需要
额外文件，不能将这些成本藏进“三文件”承诺。

固定旧接口的复杂重载、可选/列表Tensor、多输出、typed Config、状态算子及CUDA
厂商库已在迁移路径实编、执行。通用新契约前端仍须扩展这些语义；DSL AOT和正式
组合provider尚未交付，当前不能声称任意算子都已经三文件可接。

## 固定LM实现的迁移边界

`compatibility/infiniops-1ca4777/`保存冻结版本的65份公共声明输入及hash；
`providers/lm_native/`保存192份原实现/构建/许可输入及64条provider映射。
生成器为53类、63个正式重载产生兼容桥；旧数字slot有显式映射，不按发现顺序编号。
这两个目录服务于一次性兼容迁移，不是新增普通算子的编辑入口。禁止为接新实现
放宽旧`CanMake`配方，或重新引入旧Factory/调度器。迁移输入必须逐字匹配固定源锁。

所有实现共用新核心，`Call`和准备实例走相同选择逻辑。测试通过安装公开接口运行；
新旧SDK使用相同测试源码及独立输入，保留旧版不支持行为。完整LM资格还取决于
性能与模型矩阵，不能只以文件数或已编译的provider数量判定。

## 复现证据

从verification目录获取固定源：

```console
python -m conformance fetch
```

从仓库根目录运行真实安装消费与三文件验证：

```console
python verification/tools/verify_foundation.py --sources verification/.cache/sources --next-source . --work /absolute/new-verification-run
```

所有输出必须新建。共享套件还验证非默认实现的错值、NaN和输入写入会导致失败。
同一进程混用外部自建registry与global functional也是安装后回归的一部分。

LM编译审计还需要固定JSON/spdlog依赖，可在verification目录通过现有公开工具获取：

```python
from pathlib import Path
from conformance.sources import fetch_sources
from tools.lm_integration import LM_INPUT_PROJECTS
fetch_sources(Path('.cache/lm-deps'), Path('baseline/lm-build-inputs.lock.json'),
              source_root=Path('.cache/lm-deps-sources'), projects=LM_INPUT_PROJECTS)
```

之后运行`tools/lm_integration.py`。它只做真实安装SDK的语法/模板/原源文件编译，
不会补空算子声明，不替代完整LM链接、打包、模型和性能验收。
