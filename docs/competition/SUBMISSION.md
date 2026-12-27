# SUBMISSION · 交付清单与评审说明（赛道 1 · 九齿开发 · 赛题 1-1 子题 2）

> 参赛者 GitHub ID：yanggg1133 ｜ 分支：`2026-autumn-yanggg1133-1-1-2`
> 上游基线：`InfiniOps` master `b4ad71b` ｜ PR：**#1119**（`[2026秋季][1-1] yanggg1133 · 子题2 MiniCPM-V-2_6`）

## 1. 交付件清单

| 类别 | 路径 | 说明 |
|---|---|---|
| 算子代码 | `src/ninetoothed/ops/layer_norm/`（`build.py` + `layer_norm.h`） | K1：ntops premake 适配 + slot-9 wrapper |
| 算子代码 | `src/ninetoothed/ops/gelu/`（`build.py` + `gelu.h`） | K2：erf/tanh 双变体拆两个 AOT kernel |
| 算子代码 | `src/base/fused_add_layer_norm.h` + `src/ninetoothed/ops/fused_add_layer_norm/`（`build.py` + `fused_add_layer_norm.h`） | K3：自研基类 + premake + wrapper |
| 方案说明 | `docs/competition/`（本目录） | 见下 §2 |
| 正确性报告 | `docs/competition/accuracy_report.md` | CPU 可复现项 + 待 GPU 项（诚实口径） |
| 对拍脚本 | `docs/competition/n0_parity.py`、`n0_reference.py`、`README.md` | N0 全量 **438/438**（可原地复跑） |
| 验证证据 | `docs/competition/evidence/` | SSA 降级产物 ×3 + dispatcher 真实签名 ×2 |
| 合规声明 | 仓库根 `HONOR_CODE.md`、`REFERENCE.md`、`NOTICE.md` | 模板/引用/版本固定 |

## 2. 子题目录内容（`docs/competition/`）
- `track1-1-sub2-minicpm.md` — 方案说明（模型事实、热点排序、改动、验证状态）
- `accuracy_report.md` — 正确性报告
- `n0_parity.py` / `n0_reference.py` / `README.md` — N0 自检骨架（numpy 自包含）
- `evidence/` — SSA / dispatcher 产物
- `SUBMISSION.md` — 本文件

## 3. 复现方式（CPU，无需 GPU/NPU）
```bash
cd <repo-root>
python3 -m py_compile src/ninetoothed/ops/{layer_norm,gelu,fused_add_layer_norm}/build.py
python3 docs/competition/n0_parity.py --selftest      # 期望：合计 438 项，通过 438 / 失败 0
```
真机（GPU/NPU）步骤见 `accuracy_report.md` §3（全部 `NOTE(verify-on-gpu)`，待算力）。

## 4. 规则与评审要点（对齐官方要求）
- **不改 InfiniOps 算子接口、不改变模型推理语义**：三个算子均**纯新增文件**，不改任何既有调用路径，默认行为零影响。
- **正确性为门槛**：N0 全量 438/438（含 residual_out 逐位断言、融合不变式、非对齐尾块）。
- **性能**：待算力到位后补 TTFT/TPOT/吞吐/显存对比表（注明 batch/warm-up/迭代数），不虚构数字。
- **诚信与引用**：仓库根 `HONOR_CODE.md`（**模板态——待参赛者签署**）、`REFERENCE.md`、`NOTICE.md`。

## 5. 待办（仅剩两类）
1. **GPU/NPU 实测**：kernel 编译/执行、数值对拍、端到端计时 —— 待官方算力（全部代码内已标 `NOTE(verify-on-gpu)`）。
2. **HONOR_CODE 签署**：当前为模板态，签署与小组名称需参赛者本人确认后重推（本文件不构成已签署承诺）。

## 一键复现脚本

```bash
bash docs/competition/reproduce.sh   # 依次跑 py_compile + N0 对拍（+ 可选 SSA lowering）
```

## 官方评测协议

- `docs/competition/evaluation-protocol.md`：官方 MMLU 正确性命令、bench.py 性能命令（8 测试点）、评分公式。

## 六平台适配状态

- `docs/competition/platform-matrix.md`：六平台（英伟达/昇腾/天数/沐曦/摩尔/海光）本 PR 的接入状态与缺口，全部标 `NOTE(verify-on-gpu)`。
