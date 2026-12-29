# NOTICE · 来源与版本固定（赛道 1 · 九齿开发 · 赛题 1-1 子题 1）

参赛者 GitHub ID：yanggg1133 ｜ 提交日期：2026-12-26

本 PR 是**纯新增**文件（不改任何既有算子/接口/调用路径），不引入新的第三方代码。
凡依赖、对照或引用的上游/第三方项目逐项列于 `REFERENCE.md`，其版本固定如下：

| 上游组件 | 本 PR 使用的固定版本 |
|---|---|
| InfiniOps | `master` `b4ad71b`（本 PR 基线） |
| NineToothed | CI 锁定的 `bf8d7c4` |
| ntops.lab | CI 锁定的 `82cba6c` |
| InfiniLM | `main` `422b08c`（模型支持事实核对口径；2026-12-29 上游已推进到 `7299f5e`（含 mamba / MoE / GDN 图捕获等性能提交，均不涉及本 PR 算子）） |

- InfiniOps 的许可证为 Apache-2.0，沿用仓库根 `LICENSE` 与 `LICENSES/`；本 PR 不另设许可。
- 模型权重、数据集不属于本 PR 内容；本 PR 只含算子源码与验证脚本。
- 数据/结论口径：所有正确性数字均为本地 CPU 可复现项；GPU/NPU 相关结论一律标注
  `NOTE(verify-on-gpu)` 或"待实测"，未虚构任何性能数字。
