"""Export the checked-in v1 tensor cases as a stream for consumer.cc."""
import json
from pathlib import Path
import sys

for op, keys in (("scaled_masked_softmax", ("score", "mask", "prob", "p32")),
                 ("scaled_masked_softmax_backward", ("dprob", "p32", "dscore"))):
    suite = json.loads((Path(sys.argv[1]) / (op + ".json")).read_text())
    for c in suite["cases"] + suite["shared_cases"]:
        reject = c.get("expect_reject") == "contract"
        print(c["name"], int(len(keys) == 3), int(reject), c["attributes"]["scale"])
        for key in keys:
            t = c[key]
            print(*t["shape"], t["dtype"])
            if not reject:
                print(*(t["expected"] if "expected" in t else t["values"]))
