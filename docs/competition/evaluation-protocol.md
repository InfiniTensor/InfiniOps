# 官方评测协议（对齐飞书《赛题1-1 评分标准说明》）

> 本文件把官方评分标准落成可执行命令，命令依据指定版本 InfiniLM 仓库（`examples/bench.py`、
> `test/bench/test_benchmark.py`）实读核对：官方示例用到的参数在该版本 `BaseConfig` 中均存在。
> 所有数值在真机跑之前一律标 **待实测 / NOTE(verify-on-gpu)**。

## 1. 正确性（MMLU 总准确率，绝对差 ≤ 1 个百分点）

```bash
# baseline（未应用本 PR 优化的官方版本）与优化版各跑一次，同一 device/tp/配置
python test/bench/test_benchmark.py \
  --device <nvidia|ascend|metax|moore|iluvatar|cambricon|...> \
  --model <path/to/model_dir> \
  --bench mmlu --subject all \
  --backend cpp --tp <N> \
  --output-csv <mmlu_baseline|mmlu_opt>.csv
```

判定：`|opt_acc − baseline_acc| ≤ 1.0` 个百分点（用**原始准确率**比较，不提前舍入）。
六平台各测一次，填入 PR 描述的 MMLU 表；不得以"未参评"代替。

## 2. 性能（examples/bench.py 的 Prefill / Decode 吞吐，token/s）

官方示例（英伟达单测试点）：

```bash
python examples/bench.py \
  --model /path/to/model \
  --device nvidia --tp 1 --pp 1 \
  --enable-paged-attn --attn flash-attn --block-size 256 \
  --batch-size 1 --input-len 32 --output-len 32 \
  --top-k 1 --top-p 1.0 --temperature 1.0 \
  --warmup
```

- 每平台 **8 个测试点** = (Batch size × Input tokens × Output tokens) 组合（具体取值以官方隐藏表为准，待补）。
- 统一 Paged KV Cache + Flash Attention + 预热；PP 固定 1；TP 按模型；baseline 与优化版配置必须一致。

## 3. 评分公式

```
吞吐量变化比例 = (优化后吞吐量 ÷ baseline 吞吐量 − 1) × 100%
阶段得分 = 变化比例(%) ÷ 10          # 1% = 0.1 分
单测试点得分 = Prefill 得分 + Decode 得分
单平台得分   = 该平台 8 个测试点得分之和
总得分       = 六平台得分之和
```

- 得分展示保留 1 位小数（四舍五入），计算与汇总用未舍入原值。
- 六平台：英伟达 / 昇腾 / 天数智芯 / 沐曦 / 摩尔线程 / 海光，**均须实测**。
- 在得分基础上，评审另按方案合理性、实现质量、代码规范性、可维护性做技术质量评分。

## 4. 本 PR 当前状态

| 项 | 状态 |
|---|---|
| 正确性（MMLU） | ⏳ 待实测（六平台） |
| 性能（8 测试点 × 六平台） | ⏳ 待实测 |
| 得分汇总 | ⏳ 待实测 |
| CPU 可复现项 | ✅ 见 `accuracy_report.md`（N0 对拍 / SSA 降级 / dispatcher 签名 / 门禁） |

## 5. 得分计算器

`docs/competition/score_table.py`：读 baseline/optimized 两份 bench CSV，按官方公式算出得分表。

```bash
python3 docs/competition/score_table.py --selftest   # 公式自检（+20%=>2.0分, -10%=>-1.0分, +0.5%=>0.05分）
python3 docs/competition/score_table.py baseline.csv optimized.csv
```

CSV 表头：`platform,point,batch,input,output,prefill_tps,decode_tps`。

## 6. 批量跑点 + 解析吞吐

`docs/competition/bench_matrix.py`：按 `points.csv`（表头 `point,batch,input,output`）逐点调用 `examples/bench.py`，解析日志里的 Prefill / Decode 吞吐（格式来自 `python/infinilm/infer_engine.py:843/847`），输出 `score_table.py` 可读的 CSV。

```bash
python3 docs/competition/bench_matrix.py --selftest          # 解析器自检
python3 docs/competition/bench_matrix.py points.csv --model M --device nvidia --tp 1 --dry-run   # 只打印命令
python3 docs/competition/bench_matrix.py points.csv --model M --device nvidia --tp 1 --out bench_nvidia.csv
```
