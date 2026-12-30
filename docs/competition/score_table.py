#!/usr/bin/env python3
"""按官方评分规则把 bench 结果算成得分表（CPU 可自测）。

官方规则（飞书《赛题1-1 评分标准说明》第五节）：
    吞吐量变化比例 = (优化后吞吐量 ÷ baseline 吞吐量 − 1) × 100%
    阶段得分       = 变化比例(%) ÷ 10        # 1% 变化 = 0.1 分
    单测试点得分   = Prefill 得分 + Decode 得分
    单平台得分     = 该平台 8 个测试点得分之和
    总得分         = 六平台得分之和
    展示保留 1 位小数（四舍五入），计算与汇总用未舍入原值。

输入 CSV（两个文件：baseline / optimized），表头：
    platform,point,batch,input,output,prefill_tps,decode_tps

用法：
    python3 score_table.py baseline.csv optimized.csv
    python3 score_table.py --selftest        # 用合成数据自检评分公式

注意：本脚本只做算术，不含任何实测数据；真实数值须由 examples/bench.py 在真机产出。
"""

import csv
import sys

PLATFORMS = ("nvidia", "ascend", "metax", "moore", "iluvatar", "hygon")
POINTS_PER_PLATFORM = 8


def _load(path):
    rows = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (r["platform"], r["point"])
            rows[key] = {
                "batch": r.get("batch", ""),
                "input": r.get("input", ""),
                "output": r.get("output", ""),
                "prefill": float(r["prefill_tps"]),
                "decode": float(r["decode_tps"]),
            }
    return rows


def _score(opt, base):
    """阶段得分 = (opt/base - 1) * 100 / 10 = (opt/base - 1) * 10"""
    return (opt / base - 1.0) * 10.0


def score(base_rows, opt_rows):
    per_platform = {}
    detail = []
    for key in sorted(base_rows, key=lambda k: (k[0], int(k[1]))):
        if key not in opt_rows:
            continue
        b, o = base_rows[key], opt_rows[key]
        p = _score(o["prefill"], b["prefill"])
        d = _score(o["decode"], b["decode"])
        per_platform.setdefault(key[0], 0.0)
        per_platform[key[0]] += p + d
        detail.append(
            (
                key[0],
                key[1],
                b["batch"],
                b["input"],
                b["output"],
                b["prefill"],
                o["prefill"],
                p,
                b["decode"],
                o["decode"],
                d,
                p + d,
            )
        )
    return per_platform, detail


def render(per_platform, detail):
    out = []
    out.append(
        "| 平台 | 测试点 | Batch | Input | Output | baseline Prefill | 优化 Prefill | Prefill 得分 "
        "| baseline Decode | 优化 Decode | Decode 得分 | 合计 |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for row in detail:
        plat, pt, b_, i_, o_, bp, op, ps, bd, od, ds, tot = row
        out.append(
            f"| {plat} | {pt} | {b_} | {i_} | {o_} | {bp:.2f} | {op:.2f} | {ps:.1f} "
            f"| {bd:.2f} | {od:.2f} | {ds:.1f} | {tot:.1f} |"
        )
    out.append("")
    out.append("| 平台 | 单平台得分（8 测试点之和） |")
    out.append("|---|---|")
    total = 0.0
    for plat in PLATFORMS:
        if plat in per_platform:
            total += per_platform[plat]
            out.append(f"| {plat} | {per_platform[plat]:.1f} |")
        else:
            out.append(f"| {plat} | 待实测 |")
    out.append(f"| **总分（六平台之和）** | **{total:.1f}** |")
    return "\n".join(out)


def selftest():
    """合成数据自检：验证 1% = 0.1 分、单点/单平台/总分加总与示例一致。"""
    base = {
        ("nvidia", "1"): {
            "batch": 1,
            "input": 32,
            "output": 32,
            "prefill": 1000.0,
            "decode": 100.0,
        },
    }
    opt = {
        # Prefill +20% -> 2 分；Decode -10% -> -1 分；单点合计 1 分（官方示例）
        ("nvidia", "1"): {
            "batch": 1,
            "input": 32,
            "output": 32,
            "prefill": 1200.0,
            "decode": 90.0,
        },
    }
    pp, detail = score(base, opt)
    tot = detail[0][-1]
    assert abs(detail[0][7] - 2.0) < 1e-9, detail[0][7]
    assert abs(detail[0][10] - (-1.0)) < 1e-9, detail[0][10]
    assert abs(tot - 1.0) < 1e-9, tot
    assert abs(pp["nvidia"] - 1.0) < 1e-9

    # 0.5% -> 0.05 分（官方示例：不足 1% 按比例计）
    base2 = {
        ("nvidia", "2"): {
            "batch": 1,
            "input": 32,
            "output": 32,
            "prefill": 1000.0,
            "decode": 100.0,
        }
    }
    opt2 = {
        ("nvidia", "2"): {
            "batch": 1,
            "input": 32,
            "output": 32,
            "prefill": 1005.0,
            "decode": 100.0,
        }
    }
    pp2, detail2 = score(base2, opt2)
    assert abs(detail2[0][7] - 0.05) < 1e-9, detail2[0][7]

    print("selftest OK: +20% => 2.0 分, -10% => -1.0 分, +0.5% => 0.05 分")


def main(argv):
    if len(argv) == 2 and argv[1] == "--selftest":
        selftest()
        return 0
    if len(argv) != 3:
        print(__doc__)
        return 2
    base_rows, opt_rows = _load(argv[1]), _load(argv[2])
    per_platform, detail = score(base_rows, opt_rows)
    print(render(per_platform, detail))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
