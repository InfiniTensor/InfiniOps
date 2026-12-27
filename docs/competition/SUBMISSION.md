# SUBMISSION · 交付清单与评审说明（赛道 1 · 九齿开发 · 赛题 1-1 子题 1）

> 参赛者 GitHub ID：yanggg1133 ｜ 分支：`2026-autumn-yanggg1133-1-1-1`
> 上游基线：`InfiniOps` master `b4ad71b` ｜ PR：**#1120**（`[2026秋季][1-1] yanggg1133 · 子题1 Qwen3-Next-80B-A3B`）

## 1. 交付件清单

| 类别 | 路径 | 说明 |
|---|---|---|
| 算子代码 | `src/ninetoothed/ops/silu/`（`build.py` + `silu.h`） | silu（仅配置路线，ntops premake，9 配置） |
| 算子代码 | `src/ninetoothed/ops/silu_and_mul/`（`build.py` + `silu_and_mul.h`） | **融合版 SwiGLU**：`[..., 2H] → [..., H]`，gate/up 指针偏移双视图 |
| 方案说明 | `docs/competition/track1-1-sub1-qwen3-next.md` | 模型可行性、热点排序（静态推断未 profile）、基线/计时协议 |
| 正确性报告 | `docs/competition/accuracy_report.md` | CPU 可复现项 + 待 GPU 项（诚实口径） |
| 对拍脚本 | `docs/competition/silu_n0_parity.py`、`silu_and_mul_n0_parity.py` | **silu 81/81 / silu_and_mul 99/99**（含 18 项融合不变式；numpy 自包含，可直接跑） |
| 验证证据 | `docs/competition/evidence/` | 真实 ninetoothed `driver.lower()` SSA 降级产物（9/9 配置） |
| 合规声明 | 仓库根 `HONOR_CODE.md`、`REFERENCE.md`、`NOTICE.md` | 模板/引用/版本固定 |

## 2. 复现方式（CPU，无需 GPU/NPU）
```bash
cd <repo-root>
python3 -m py_compile src/ninetoothed/ops/{silu,silu_and_mul}/build.py
python3 docs/competition/silu_n0_parity.py        # 期望 81/81 PASS
python3 docs/competition/silu_and_mul_n0_parity.py # 期望 99/99 PASS (含 18 融合不变式)
```
SSA 降级（需 ninetoothed 依赖）：`docs/competition/evidence/README.md` 说明口径。
真机（GPU/NPU）步骤见 `accuracy_report.md` §3（全部 `NOTE(verify-on-gpu)`，待算力）。

## 3. 规则与评审要点（对齐官方要求）
- **不改 InfiniOps 算子接口、不改变模型推理语义**：两个算子均**纯新增文件**，默认行为零影响。
- **正确性为门槛**：N0 81+99；真实 ninetoothed 编译器 9/9 配置 SSA 降级通过。
- **性能**：待算力到位后补 TTFT/TPOT/吞吐/显存对比表（注明 batch/warm-up/迭代数），不虚构数字。
- **诚信与引用**：仓库根 `HONOR_CODE.md`（**模板态——待参赛者签署**）、`REFERENCE.md`、`NOTICE.md`。

## 4. 待办（仅剩两类）
1. **GPU/NPU 实测**：kernel 编译/执行、数值对拍、端到端计时 —— 待官方算力（全部代码内已标 `NOTE(verify-on-gpu)`）。
2. **HONOR_CODE 签署**：当前为模板态，签署与小组名称需参赛者本人确认后重推。

## 一键复现脚本

```bash
bash docs/competition/reproduce.sh   # 依次跑 py_compile + N0 对拍（+ 可选 SSA lowering）
```

## 官方评测协议

- `docs/competition/evaluation-protocol.md`：官方 MMLU 正确性命令、bench.py 性能命令（8 测试点）、评分公式。

## 六平台适配状态

- `docs/competition/platform-matrix.md`：六平台（英伟达/昇腾/天数/沐曦/摩尔/海光）本 PR 的接入状态与缺口，全部标 `NOTE(verify-on-gpu)`。
