#!/usr/bin/env python3
"""按官方测试点矩阵跑 examples/bench.py，并解析 Prefill / Decode 吞吐。

官方日志格式（InfiniLM `python/infinilm/infer_engine.py:843/847` 实读）：
    Prefill TTFT: 123.45 ms  Throughput: 4567.89 tok/s
    Decode  Avg ITL: 12.34 ms   Throughput: 567.89 tok/s

用法：
    # 只打印将执行的命令（无 GPU 也能看）
    python3 bench_matrix.py points.csv --model /path/to/model --device nvidia --tp 1 --dry-run
    # 实际执行并产出 CSV（供 score_table.py 计算得分）
    python3 bench_matrix.py points.csv --model ... --device nvidia --tp 1 --out bench_nvidia.csv
    # 解析器自检
    python3 bench_matrix.py --selftest

points.csv 表头：point,batch,input,output（每行一个官方测试点）

注意：本脚本不产生任何性能数字，吞吐来自 bench.py 的真实日志；无 GPU 时请用 --dry-run。
"""

import csv
import re
import subprocess
import sys

_PREFILL = re.compile(r"Prefill\b.*?Throughput:\s*([0-9.]+)\s*tok/s", re.S)
_DECODE = re.compile(r"Decode\b.*?Throughput:\s*([0-9.]+)\s*tok/s", re.S)

BENCH_CMD = (
    "python examples/bench.py --model {model} --device {device} --tp {tp} --pp 1 "
    "--enable-paged-attn --attn flash-attn --block-size 256 "
    "--batch-size {batch} --input-len {input} --output-len {output} "
    "--top-k 1 --top-p 1.0 --temperature 1.0 --warmup"
)


def parse_throughput(log_text):
    """返回 (prefill_tps, decode_tps)；缺失时为 None。"""
    pre = _PREFILL.search(log_text)
    dec = _DECODE.search(log_text)
    return (float(pre.group(1)) if pre else None, float(dec.group(1)) if dec else None)


def load_points(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [
            {
                "point": r["point"],
                "batch": r["batch"],
                "input": r["input"],
                "output": r["output"],
            }
            for r in csv.DictReader(f)
        ]


def main(argv):
    if "--selftest" in argv:
        sample = (
            "=================== start generate ====================\n"
            " Prefill TTFT: 123.45 ms  Throughput: 4567.89 tok/s\n"
            " Decode  Avg ITL: 12.34 ms   Throughput: 567.89 tok/s\n"
            "total_time: 1000.00 ms\n"
        )
        pre, dec = parse_throughput(sample)
        assert pre == 4567.89, pre
        assert dec == 567.89, dec
        assert parse_throughput("no metrics here") == (None, None)
        print("selftest OK: parsed Prefill=4567.89, Decode=567.89 tok/s")
        return 0

    args = dict(model=None, device="nvidia", tp="1", out=None, dry_run=False)
    rest = []
    i = 1
    while i < len(argv):
        a = argv[i]
        if a == "--dry-run":
            args["dry_run"] = True
        elif a in ("--model", "--device", "--tp", "--out"):
            args[a.lstrip("-")] = argv[i + 1]
            i += 1
        else:
            rest.append(a)
        i += 1
    if not rest or not args["model"]:
        print(__doc__)
        return 2

    points = load_points(rest[0])
    rows = []
    for p in points:
        cmd = BENCH_CMD.format(
            model=args["model"],
            device=args["device"],
            tp=args["tp"],
            batch=p["batch"],
            input=p["input"],
            output=p["output"],
        )
        print(f"[point {p['point']}] {cmd}", flush=True)
        if args["dry_run"]:
            continue
        log = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
        pre, dec = parse_throughput(log)
        if pre is None or dec is None:
            print(
                f"  !! 未能解析吞吐（point {p['point']}），原始日志尾部：\n{log[-400:]}"
            )
        rows.append(
            [args["device"], p["point"], p["batch"], p["input"], p["output"], pre, dec]
        )

    if args["dry_run"]:
        print(f"dry-run: {len(points)} 个测试点命令已生成（未执行、未产生任何数字）")
        return 0

    out = args["out"] or f"bench_{args['device']}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "platform",
                "point",
                "batch",
                "input",
                "output",
                "prefill_tps",
                "decode_tps",
            ]
        )
        for r in rows:
            w.writerow(r)
    print(
        f"written {out}（{len(rows)} 行；请用 score_table.py 与 baseline CSV 一起算分）"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
