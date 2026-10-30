# 实施状态

更新日期：2026-10-31。当前状态为开发基础，尚不可替代 InfiniLM。

| 工作 | 当前状态 |
| --- | --- |
| 仓库组织 | 单一实现仓库；验收代码与锁位于verification，原独立checkout已归档 |
| 五个固定源码归档及逐文件锁 | 已生成；独立完整性与恶意归档测试已执行 |
| LM静态清单 | 53算子、53配方条目、4配置类型、25模型目录；静态证据 |
| A100主机接入 | 已访问两台内网节点；26节点8×A100-SXM4-40GB、NVLink，初检无占用 |
| 旧SDK/LM构建、权重与完整恢复包 | 未完成 |
| A/A与A/B性能数据 | 未采集；统计分析器仅完成单测 |
| 新核心/CPU Add | GCC8.3首轮及Linux GCC13.3实编通过；仅CPU float32显式out受限域 |
| 安装消费/源码provider | Linux最终r6实测通过；单文件额外provider、外部新契约和多TU helper |
| 三文件新增算子 | 临时源码副本只增加Mul声明/实现/公共用例；37条SDK验证命令通过，核心修改0 |
| 自动发现/删除重配置 | 全局CMake/registry不再写死Add；删除provider/contract后同build重配无残留 |
| 验收工具单测 | Linux78项，SDK生成/证据边界16项通过，CTest5/5；不是模型性能测试 |
| Linux扩展与全局API混用 | 已实测修复ELF内部符号抢占；公开SDK仍导出，安装后混用通过 |
| 真实LM Handle协议 | 已修复Clone切片后丢allocator，非零workspace同步CPU回归通过 |
| 非默认坏实现门禁 | 错值/NaN/输入写入均按预期被公共suite拒绝，正常对照先通过 |
| 固定LM实际接入 | 安装SDK语法编译：Add submit通过；缺52个旧op入口及3个专用Config；原copy.cc失败 |
| 其余52项接口/实现与完整对象兼容 | 未完成 |
| 外部包、DSL、组合实现 | 未完成完整验收 |
| 零修改LM集成、单/多卡模型、24h/72h、恢复 | 未执行 |
| 首版资格 | 未取得 |

运行状态、工具单测和清单生成不能替代模型/性能证据。S0尚未整体完成；S1可独立
开发和测试的基础正在推进，任何生产切换仍受完整S0和之后门槛约束。

实际Linux证据已合入本仓库
`verification/evidence/2026-10-31/linux-foundation-r3/`。首轮r2排序错误的失败报告也保留。
测试制品与源码snapshot指纹在对应报告中；发行资格始终未取得。

当前修复及单仓库最终证据见`verification/evidence/unified-a100-26-r6/`。
三文件与源码插件结论限定CPU float32二元broadcast、0/1个double属性、disjoint输出。
Legacy Add仍不支持原完整dtype、in-place、returning和GPU域，不能作为原Add整体替代。
LM检查为fsyntax-only，链接、wheel、模型推理和GPU均未执行；没有空声明或旧库回退。
