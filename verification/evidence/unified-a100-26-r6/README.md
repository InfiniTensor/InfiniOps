# 最终单仓库与安装SDK验证

2026-10-31，A100-26主机，实际执行的是CPU路径，GPU/模型/性能资格仍未取得。

本目录对应内部ELF符号隔离修复后的源码。源码包SHA256：
`5a8975a76494bfe99dae798a8006df91cca3801794ec20cb03a67d953afab73b`。
sdk-integration.json内所有核心源码指纹与本地工作树比对一致。

- foundation及command日志：固定RT真实编译，78个verification单测、16个SDK Python单测通过。
- sdk-integration.json：37条SDK构建/执行命令通过，含三文件新Mul、单文件实现、
  全外部契约包+helper多TU、安装消费、删除后同build重配置及许可证安装内容检查。
- provider_consumer还在同一进程执行custom registry→global functional→custom回归。
  原r5失败证据在相邻elf-r5-mixed-repro目录，原报告未修改。
- symbol-audit.json与dynamic-symbols.log：组装、默认与锚点内部函数不再导出，
  公共global_registry仍导出；没有全局隐藏RTTI或更改公共API。
- adversarial.json：正常对照通过，非默认错值/NaN/输入修改按指定失败原因被拒绝。
- ctest.log：5/5通过，包含同一批单测，不重复计数为更多硬件覆盖。
- lm-audit/report.json：安装SDK编译原LM Add提交模板通过；完整清单仍缺52个op入口
  与3个typed Config；原copy.cc失败。总体NOT_COMPATIBLE。坏语法负控正确拒绝，
  原LM/依赖/SDK前后未变；link/wheel/GPU/model均not-run。

三文件路径限定当前CPU float32二元广播规则（0/1 double属性、disjoint输出）。
旧Add完整dtype、in-place、returning与GPU域，厂商库、DSL、量化和组合尚未完成。
