"""Time existing fixed InfiniTensor eager fixtures on one visible C500."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import probe_infinitensor_metax_aten as fixture

sdk, build, rt, torch = map(Path, sys.argv[1:])
maca = ctypes.CDLL("/opt/maca/lib/libmcruntime.so")
assert maca.mcSetDevice(0) == 0
runtime = fixture.backend.runtime("metax", 0, 1)
result = {"visible": os.environ["MACA_VISIBLE_DEVICES"], "warmup": 32, "timed": 512}
for name, factory in (("compute", fixture.make_compute), ("normalize_pool", fixture.make_pool)):
    graph, outputs, bind = factory(runtime, 2)
    graph.data_malloc(False)
    expected = bind(0)
    samples = []
    for i in range(544):
        start = time.monotonic_ns()
        graph.run()
        assert maca.mcDeviceSynchronize() == 0
        elapsed = time.monotonic_ns() - start
        if i >= 32:
            samples.append(elapsed)
    digest = hashlib.sha256()
    for tensor, reference in expected:
        fixture.check_tensor(tensor, reference, digest)
    result[name] = dict(output_sha256=digest.hexdigest(), median_ns=statistics.median(samples), samples_ns=samples)
    del graph, outputs, bind, expected
result["mapped"] = fixture.mapped_libraries([
    sdk / "lib/libinfiniops.so", rt / "lib/libinfinirt.so", build / "libInfiniTensor.so",
    next(build.glob("backend.*.so")), torch / "lib/libtorch_cuda.so", Path("/opt/maca/lib/libmcruntime.so")])
print(json.dumps(result), flush=True)
