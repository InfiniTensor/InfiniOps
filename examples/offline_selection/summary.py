"""Read run.py's captured text and report per-profile ABBA results, in microseconds."""
import statistics
from pathlib import Path
import sys


def pair(row):
    a, b, c, d = map(float, row[-4:])
    return (a + d) / 2, (b + c) / 2


def median(values):
    return statistics.median(values)


def report(log):
    bench = False
    for line in log.splitlines():
        fields = line.split()
        if not fields:
            continue
        tag = fields[0]
        if tag in {"bench", "audit"}:
            bench = tag == "bench"
        elif bench and tag == "profile":
            name, shape, mode = fields[1].split("@")[0], fields[2], fields[3]
            default = fields[5].split("=")[1]
            confirm, same, trials, reuse = [], [], [], []
        elif bench and tag == "confirm":
            confirm.append(pair(fields))
        elif bench and tag == "same":
            same.append(pair(fields))
        elif bench and tag == "reuse":
            reuse.append(pair(fields))
        elif bench and tag == "search":
            trials.append((fields[1], pair(fields)))
        elif bench and tag == "selected":
            chosen = fields[1]
            if len(same) != 5 or len(confirm) not in (0, 5):
                raise ValueError("incomplete comparison")
            if chosen != default:
                best = min(trials, key=lambda x: (x[1][1] / x[1][0], x[0]))
                if best[0] != chosen or not confirm or any(b/a >= .97 for a,b in confirm):
                    raise ValueError("decision lacks confirmation")
            if reuse:
                if len(reuse) != 5 or mode != "retained":
                    raise ValueError("invalid retained-site comparison")
                cold, bound = (median(x) for x in zip(*reuse))
                print(name, shape, "site", chosen, f"{cold:.3f}", f"{bound:.3f}",
                      f"{median(b/a - 1 for a,b in reuse):+.2%}")
            pairs = same if chosen == default else confirm
            base, auto = (median(x) for x in zip(*pairs))
            cost = median(b/a - 1 for a,b in same)
            print(name, shape, mode, chosen, f"{base:.3f}", f"{auto:.3f}",
                  f"{median(b/a - 1 for a,b in pairs):+.2%}", f"{cost:+.2%}")


if __name__ == "__main__":
    report(Path(sys.argv[1]).read_text())
