# 首批实现边界与复现

本仓库与 InfiniOps-next 按 2026-10-31 批准计划实施。权威架构在新算子仓库
`docs/ARCHITECTURE.md`。当前只交付源冻结与清单、预检、旧SDK构建器、性能证据
分析器、记录汇总器及新核心CPU单元的外部构建验证；不是首版LM替换产品。

## 本地验收

Python 3.12运行 `python -m unittest discover -s tests -v`。
有缓存时运行 `python -m conformance fetch --offline` 后运行
`python -m conformance check --archives .cache/archives`。锁缺失/篡改、源增删改、
异常归档或输出落入输入目录都必须非零。普通fetch无权建立新基线。

`profiles/infini_lm/inputs/lm-inventory.json`来自固定源码，包含53个被引用算子、53条配方、4种配置类型、
25模型目录。它是词法证据；不代表53项都有可执行provider，也不是完整AST调用图。
所有路径排序按相对POSIX字符串，Windows和Linux必须生成相同JSON对象。

## Linux基础实编

安装Python 3.12、CMake、Ninja和g++，在本仓库verification目录先fetch固定源，再执行：

```console
python tools/verify_foundation.py --sources .cache/sources --next-source .. --work /absolute/new-work-dir
```

脚本在新目录复制RT源码并真实构建；随后验证源码外安装消费者、安装后的
ProviderSDK消费者，以及外部单个 `.cc` 聚合后共享公共suite。RT来源、安装头和
动态库指纹分别记录；上层日志记录RT从固定源到安装前缀的构建链。
此测试只执行CPU float32 Add；即使在A100主机运行，也不是GPU算子或LM推理验证。

输出和报告不可覆盖；失败保留日志。A100预检单独运行，JSON内
`sdk_qualified=false`。性能模块的合成数据单测和构建器的替身runner测试不能
成为任何真实CUDA/模型/性能通过证据。

## 待完成

- 外部依赖按原文档归档hash及实际NCCL建立发布锁，运行旧SDK/LM构建及恢复。
- 固定权重/tokenizer、全部分支和支持域，冻结实际A/A协议及请求集合。
- 补齐完整兼容对象协议和全部LM依赖实现，保持原provider/精度/能力查询。
- 完成DSL、组合provider、新契约和新接口扩展验收。
- 新旧A100单/多卡、状态/服务、性能、24h/72h及故障恢复验收。

报告标记必须保持不同含义：source verified、inventory-only、host ready、
SDK BUILT、CPU foundation PASS和最终LM替换资格不能互相替代。
