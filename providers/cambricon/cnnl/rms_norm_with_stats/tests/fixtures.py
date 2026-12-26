"""Serialize the existing public tensor cases without changing their thresholds."""
import json
import sys
from pathlib import Path

suite = json.loads(Path(sys.argv[1]).read_text())
assert suite["contract"] == "infini.rms_norm_with_stats@1:Tensor.out"
cases = suite["cases"] + suite["shared_cases"]
print(len(cases))
for c in cases:
    print(c["name"], *c["x"]["shape"], c["attributes"]["mode"],
          c["attributes"]["eps"], int("expect_reject" in c))
    print(*c["x"]["values"], *c["w"]["values"])
    if "expect_reject" not in c:
        for name in ("y", "r"):
            print(c[name]["atol"], *c[name]["expected"])
