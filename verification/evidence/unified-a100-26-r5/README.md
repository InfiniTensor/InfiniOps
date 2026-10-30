# 单仓库架构验证与 InfiniLM 首次接入

后续发现了同进程混用的ELF符号抢占问题；本目录保留r5当时的范围和原始证据，
当前修复后的最终验证见相邻`unified-a100-26-r6/`，不能用r5替代当前源码验证。

2026-10-31，固定A100-26主机，GCC13.3。RT和被测算子为CPU路径；不是A100 GPU推理通过。

- `foundation-report.json`及command日志：冻结源码检查、78个verification测试、16个
  SDK Python测试、RT真实构建，以及最新核心/SDK/消费者实际编译。
- `sdk-integration.json`：37条命令全部成功；单文件实现、临时副本只增3个文件接入
  Mul、外部新契约与无anchor helper多TU、共享suite、删除后同build重配与全新安装。
  `source_sha256`已与当前核心源码逐文件比对，无不匹配项。
- `adversarial.json`：正常组运行两个provider；非默认错值、NaN、输入写入分别被
  公共suite按预定原因拒绝。编译失败、一般崩溃或未运行非默认实现不能计作通过。
- `ctest.log`：5/5通过；包含同一批Python测试，不应重复累计成更多独立覆盖。
- `lm-audit/report.json`：真实安装SDK消费，固定LM源码不改。Add提交模板编译通过；
  完整清单缺52个旧op入口+3typed Config，原copy.cc缺Copy，总体NOT_COMPATIBLE。
  编译器坏语法负控正确失败，固定源/依赖/SDK完整性前后不变。链接、wheel、GPU、
  模型、性能与长稳均未执行。

上传源码包SHA256：
`f13afa99aacec79e6a2117bdc9ca4a4c6a3ff1ee19cf9af3e644c052676f4fd8`。
包中没有SSH配置/key或开发工具缓存。此前的LM r2/r3以及旧foundation证据保留原文，
本目录才对应当前单仓库与最新修复；旧成功报告不能替本轮修改背书。
