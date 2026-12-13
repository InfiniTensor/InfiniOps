#!/usr/bin/env python3
"""Check fixed InfiniTensor ATen paths on MetaX."""

import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import struct

import backend


def mapped_libraries(expected):
    mapped = {
        Path(columns[-1]).resolve()
        for line in Path("/proc/self/maps").read_text().splitlines()
        if len(columns := line.split(maxsplit=5)) == 6 and columns[-1].startswith("/")
    }
    result = {}
    for path in expected:
        resolved = path.resolve(strict=True)
        assert {file for file in mapped if file.name == resolved.name} == {resolved}
        digest = hashlib.sha256()
        with resolved.open("rb") as library:
            for block in iter(lambda: library.read(1024 * 1024), b""):
                digest.update(block)
        result[str(resolved)] = digest.hexdigest()
    return result


def check_tensor(tensor, expected, digest):
    actual = tensor.copyout_float()
    assert len(actual) == len(expected)
    assert all(math.isclose(value, reference, rel_tol=1e-5, abs_tol=1e-5)
               for value, reference in zip(actual, expected)), (actual, expected)
    digest.update(struct.pack(f"<{len(actual)}f", *actual))


def make_normalize_pool(runtime, channels):
    graph = backend.GraphHandler(runtime)
    source = graph.tensor([1, channels, 4, 4], 1)
    source.set_input()
    parameters = [graph.tensor([channels], 1) for _ in range(4)]
    for tensor in parameters:
        tensor.set_input()
    normalized = graph.batchNormalization(source, None, *parameters, 0.9, 1e-5, False)
    normalized.set_output()
    copied = graph.identity(normalized, None)
    pooled = graph.maxPool(copied, None, 2, 2, 1, 1, 0, 0, 2, 2, 0)
    pooled.set_output()
    return graph, source, parameters, normalized, pooled


def bind_normalize_pool(source, parameters, channels, iteration):
    data = [float(i - 10 + iteration) for i in range(channels * 16)]
    scale = 2 + iteration
    source.copyin_float(data)
    for tensor, value in zip(parameters, (iteration, 4, scale, -1)):
        tensor.copyin_float([float(value)] * channels)
    normalized = [(value - iteration) / math.sqrt(4 + 1e-5) * scale - 1 for value in data]
    pooled = [max(normalized[c * 16 + h * 4 + w]
                  for h in (row, row + 1) for w in (col, col + 1))
              for c in range(channels) for row in (0, 2) for col in (0, 2)]
    return normalized, pooled


def exercise(device, naive):
    runtime = backend.runtime("metax", device, 1)
    graph, source, parameters, normalized, result = make_normalize_pool(runtime, 2)
    invocations = 0
    digest = hashlib.sha256()
    for channels in (2, 3, 2):
        graph.change_shape([1, channels, 4, 4], source.fuid())
        for tensor in parameters:
            graph.change_shape([channels], tensor.fuid())
        graph.shape_infer()
        graph.data_malloc(naive)
        for iteration in range(3):
            expected, pooled = bind_normalize_pool(source, parameters, channels, iteration)
            graph.run()
            check_tensor(normalized, expected, digest)
            check_tensor(result, pooled, digest)
            invocations += 1
    try:
        graph.run_with_graph()
    except RuntimeError as error:
        assert "Graph capture is not supported by this runtime" in str(error), str(error)
        graph_error = str(error)
    else:
        raise AssertionError("The fixed MetaX RT unexpectedly accepted device capture")
    graph.run()
    check_tensor(result, pooled, digest)
    return {"naive": naive, "eager_invocations": invocations, "fp32_sha256": digest.hexdigest(),
            "graph_error": graph_error, "eager_after_rejection": True}


def exercise_runtime_isolation(device):
    runtimes = {name: backend.runtime("metax", device, 1) for name in ("A", "B")}
    channels = {"A": 2, "B": 3}
    fixtures = {name: make_normalize_pool(runtime, channels[name]) for name, runtime in runtimes.items()}
    assert runtimes["A"] is not runtimes["B"]
    steps = []
    rejections = {}

    def check_caches():
        for runtime in runtimes.values():
            assert runtime.graph_capture_count() == runtime.graph_cache_size() == 0

    def snapshot(name):
        values = [tensor.copyout_float() for tensor in fixtures[name][3:]]
        return tuple(struct.pack(f"<{len(output)}f", *output) for output in values)

    def eager(name, iteration):
        graph, source, params, normalized, pooled = fixtures[name]
        expected, pool = bind_normalize_pool(source, params, channels[name], iteration)
        before = {other: snapshot(other) for other in fixtures if other != name}
        graph.run()
        digest = hashlib.sha256()
        check_tensor(normalized, expected, digest)
        check_tensor(pooled, pool, digest)
        assert all(snapshot(other) == saved for other, saved in before.items())
        check_caches()
        steps.append({"runtime": name, "iteration": iteration, "sha256": digest.hexdigest()})

    def reject(name, iteration):
        graph, source, params, _, _ = fixtures[name]
        bind_normalize_pool(source, params, channels[name], iteration)
        before = {other: snapshot(other) for other in fixtures}
        try:
            graph.run_with_graph()
        except RuntimeError as error:
            assert str(error).endswith("Assertion failed (false): Graph capture is not supported by this runtime"), str(error)
            rejections[name] = str(error)
        else:
            raise AssertionError("The fixed MetaX runtime unexpectedly accepted device capture")
        assert all(snapshot(other) == saved for other, saved in before.items())
        check_caches()

    def initialize(name):
        graph, source, params, _, _ = fixtures[name]
        graph.data_malloc(name == "B")
        bind_normalize_pool(source, params, channels[name], 0)
        graph.run()

    initialize("A")
    initialize("B")
    eager("A", 1)
    eager("B", 2)
    reject("A", 3)
    eager("B", 4)
    eager("A", 3)
    reject("B", 5)
    eager("A", 6)
    eager("B", 5)
    del fixtures["A"], runtimes["A"]
    eager("B", 7)
    return {"scenario": "dual_runtime_eager", "eager_steps": steps, "graph_rejections": rejections,
            "storage_preserved_on_rejection": True, "surviving_runtime_eager_after_peer_destroyed": True}


def exercise_expanded(device):
    runtime = backend.runtime("metax", device, 1)
    graph = backend.GraphHandler(runtime)
    pixels = graph.tensor([1, 1, 4, 4], 1)
    lhs = graph.tensor([2, 3], 1)
    row = graph.tensor([1, 3], 1)
    for tensor in (pixels, lhs, row):
        tensor.set_input()

    pooled = graph.avgPool(pixels, None, 2, 2, 1, 1, 0, 0, 2, 2, 0)
    clipped = graph.clip(pooled, None, -4.0, 4.0)
    gated = graph.hardSigmoid(clipped, None)
    expanded = graph.expand(row, None, [2, 3])
    transposed = graph.transpose(expanded, None, [1, 0])
    product = graph.matmul(lhs, transposed, None, False, False, None, backend.ActType.Linear, "default")
    concatenated = graph.concat([lhs, expanded], None, 1)
    sliced = graph.slice(concatenated, None, [1], [5], [1], [2])
    reduced = graph.reduceMean(sliced, None, [1], True)
    outputs = {
        "AvgPool2d": pooled, "Clip": clipped, "Hardsigmoid": gated,
        "ExpandCopy": expanded, "PermuteCopy": transposed, "Matmul": product,
        "Cat": concatenated, "SliceCopy": sliced, "Mean": reduced,
    }
    for tensor in outputs.values():
        tensor.set_output()
    graph.data_malloc()
    digests = {name: hashlib.sha256() for name in outputs}
    for shift in (0, 2, -3):
        image = [float(i - 8 + shift) for i in range(16)]
        a = [float(i + shift) for i in (-6, 2, 4, 1, -2, 3)]
        b = [float(i - shift) for i in (3, -2, 1)]
        pixels.copyin_float(image)
        lhs.copyin_float(a)
        row.copyin_float(b)
        averages = [sum(image[(h + dh) * 4 + w + dw] for dh in (0, 1) for dw in (0, 1)) / 4
                    for h in (0, 2) for w in (0, 2)]
        bounds = [max(-4, min(4, value)) for value in averages]
        matrix_rows = [a[:3], a[3:]]
        slices = [value for data in matrix_rows for value in (data[1], b[0])]
        expected = {
            "AvgPool2d": averages,
            "Clip": bounds,
            "Hardsigmoid": [max(0, min(1, value / 6 + 0.5)) for value in bounds],
            "ExpandCopy": b + b,
            "PermuteCopy": [element for value in b for element in (value, value)],
            "Matmul": [sum(x * y for x, y in zip(data, b)) for data in matrix_rows for _ in range(2)],
            "Cat": [element for data in matrix_rows for element in data + b],
            "SliceCopy": slices,
            "Mean": [(slices[i] + slices[i + 1]) / 2 for i in (0, 2)],
        }
        graph.run()
        for name, tensor in outputs.items():
            check_tensor(tensor, expected[name], digests[name])
    return {"scenario": "expanded_aten", "eager_invocations": 3,
            "fp32_sha256_by_op": {name: digest.hexdigest() for name, digest in digests.items()}}


def exercise_low_precision(device, device_type="metax", capture_supported=False):
    def words(values, dtype):
        # Both fixed Python bindings use uint16 host storage for either dtype.
        if dtype == "fp16":
            return struct.unpack(f"<{len(values)}H", struct.pack(f"<{len(values)}e", *values))
        bits = struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
        return tuple(word >> 16 for word in bits)

    runtime = backend.runtime(device_type, device, 1)
    results = []
    for dtype, type_id in (("fp16", 10), ("bf16", 16)):
        for scenario in ("batch_norm_same", "batch_norm_fp32", "avg_pool", "max_pool", "chain"):
            stage = "construct"
            row = {"dtype": dtype, "path": scenario}
            try:
                graph = backend.GraphHandler(runtime)
                source = graph.tensor([1, 2, 4, 4], type_id)
                source.set_input()
                normalized = output = source
                params = []
                if scenario in ("batch_norm_same", "batch_norm_fp32", "chain"):
                    param_type = type_id if scenario == "batch_norm_same" else 1
                    params = [graph.tensor([2], param_type) for _ in range(4)]
                    for param in params:
                        param.set_input()
                    normalized = output = graph.batchNormalization(source, None, *params, 0.9, 1e-5, False)
                    normalized.set_output()
                if scenario in ("max_pool", "chain"):
                    output = graph.maxPool(normalized, None, 2, 2, 1, 1, 0, 0, 2, 2, 0)
                if scenario == "avg_pool":
                    output = graph.avgPool(source, None, 2, 2, 1, 1, 0, 0, 2, 2, 0)
                output.set_output()
                stage = "allocate"
                graph.data_malloc(False)

                def bind(step):
                    values = [float(i - 10 + 3 * step) for i in range(32)]
                    source.copyin_float16(words(values, dtype))
                    for param, value in zip(params, (0, 4, 2, 0)):
                        data = [float(value)] * 2
                        if scenario == "batch_norm_same":
                            param.copyin_float16(words(data, dtype))
                        else:
                            param.copyin_float(data)
                    expected = [(source, values)]
                    if params:
                        expected.append((normalized, values))
                    if scenario in ("avg_pool", "max_pool", "chain"):
                        offset = 2.5 if scenario == "avg_pool" else 5.0
                        expected.append((output, [values[c + row + col] + offset
                                                  for c in (0, 16) for row in (0, 8) for col in (0, 2)]))
                    return expected

                def verify(expected):
                    digest = hashlib.sha256()
                    for tensor, values in expected:
                        actual = tensor.copyout_float16()
                        reference = words(values, dtype)
                        assert len(actual) == len(reference)
                        assert all(a == b or (a == 0x8000 and b == 0)
                                   for a, b in zip(actual, reference)), (actual, reference)
                        digest.update(struct.pack(f"<{len(actual)}H", *actual))
                    return digest.hexdigest()

                digests = []
                for step in range(3):
                    stage = f"bind_{step}"
                    expected = bind(step)
                    stage = f"eager_{step}"
                    graph.run()
                    stage = f"verify_{step}"
                    digests.append(verify(expected))
                row["eager_output_sha256"] = digests
                if capture_supported:
                    captures = runtime.graph_capture_count()
                    graph_digests = []
                    for step in range(3):
                        stage = f"bind_graph_{step}"
                        expected = bind(step)
                        stage = f"graph_{step}"
                        graph.run_with_graph()
                        assert runtime.graph_capture_count() == captures + 1
                        assert runtime.graph_cache_size() == 1
                        graph_digests.append(verify(expected))
                    assert graph_digests == digests
                    row["graph_output_sha256"] = graph_digests
                    row["captures"] = 1
                    row["replays"] = 2
                else:
                    stage = "graph_rejection"
                    try:
                        graph.run_with_graph()
                    except RuntimeError as error:
                        assert "Graph capture is not supported by this runtime" in str(error), str(error)
                        row["graph_rejection"] = str(error)
                    else:
                        raise AssertionError("The fixed runtime unexpectedly accepted device capture")
                    assert verify(expected) == digests[-1]
                    stage = "eager_after_graph_rejection"
                    expected = bind(3)
                    graph.run()
                    digests.append(verify(expected))
            except RuntimeError as error:
                row["rejection"] = {"stage": stage, "message": str(error)}
            finally:
                if capture_supported:
                    runtime.clear_graph_cache()
                    assert runtime.graph_cache_size() == 0
            results.append(row)
    return {"scenario": "low_precision_aten", "results": results}


def make_compute(runtime, rows):
    graph = backend.GraphHandler(runtime)
    source = graph.tensor([rows, 2, 2], 1)
    weight = graph.tensor([4, 3], 1)
    for tensor in (source, weight):
        tensor.set_input()
    copy = graph.identity(source, None)
    layout = graph.reshape(copy, None, [rows, 4])
    product = graph.matmul(layout, weight, None, False, False, None, backend.ActType.Linear, "default")
    activated = graph.relu(product, None)
    for tensor in (layout, product, activated):
        tensor.set_output()

    def bind(step):
        inp = [float((i + step) % 17 - 8) for i in range(4 * rows)]
        rhs = [float((2 * i + step) % 7 - 3) for i in range(12)]
        source.copyin_float(inp)
        weight.copyin_float(rhs)
        matmul = [sum(inp[4 * row + k] * rhs[3 * k + col] for k in range(4))
                  for row in range(rows) for col in range(3)]
        return ((source, inp), (weight, rhs), (layout, inp), (product, matmul),
                (activated, [max(0.0, value) for value in matmul]))

    return graph, (layout, product, activated), bind


def make_pool(runtime, channels):
    graph, source, params, normalized, pooled = make_normalize_pool(runtime, channels)

    def bind(step):
        before, after = bind_normalize_pool(source, params, channels, step % 13)
        values = [float(i - 10 + step % 13) for i in range(channels * 16)]
        return ((source, values), (normalized, before), (pooled, after))

    return graph, (normalized, pooled), bind


def exercise_cycles(device, mcruntime):
    library = ctypes.CDLL(str(mcruntime))
    library.mcMemGetInfo.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    runtime = backend.runtime("metax", device, 1)
    assert library.mcSetDevice(device) == 0

    def memory():
        free, total = ctypes.c_size_t(), ctypes.c_size_t()
        assert library.mcMemGetInfo(ctypes.byref(free), ctypes.byref(total)) == 0
        assert 0 < free.value <= total.value
        return total.value - free.value

    def storage(outputs):
        return tuple(tuple(tensor.copyout_float()) for tensor in outputs)

    def cycle(factory):
        initial = memory()
        fixtures = [factory(runtime, rows) for rows in (2, 3)]
        for index, (graph, _, bind) in enumerate(fixtures):
            graph.data_malloc(index == 1)
            inputs = bind(0)
            graph.run()
            for tensor, expected in inputs:
                check_tensor(tensor, expected, hashlib.sha256())
        digests, checkpoints, rejections = [], [], []
        for block in range(20):
            index = block % 2
            graph, outputs, bind = fixtures[index]
            peer_outputs = fixtures[1 - index][1]
            peer = storage(peer_outputs)
            digest = hashlib.sha256()
            for step in range(block * 5, block * 5 + 5):
                expected = bind(step)
                if step in (0, 51):
                    before = storage(outputs)
                    try:
                        graph.run_with_graph()
                    except RuntimeError as error:
                        assert str(error).endswith("Graph capture is not supported by this runtime"), str(error)
                        rejections.append({"request": step, "error": str(error)})
                    else:
                        raise AssertionError("The fixed runtime unexpectedly accepted device capture")
                    assert storage(outputs) == before and storage(peer_outputs) == peer
                graph.run()
                for tensor, values in expected:
                    check_tensor(tensor, values, digest)
                assert storage(peer_outputs) == peer
                assert runtime.graph_capture_count() == runtime.graph_cache_size() == 0
            digests.append(digest.hexdigest())
            checkpoints.append(memory())
        runtime.clear_graph_cache()
        return {"positive_runs": 100, "live_allocations": 2, "shape_switches": 19,
                "modes": ["pooled", "naive"], "output_block_sha256": digests,
                "initial_used_bytes": initial, "block_used_bytes": checkpoints,
                "device_graph_rejections": rejections, "graph_cache_after_clear": runtime.graph_cache_size()}

    result = {}
    for name, factory in (("compute", make_compute), ("normalize_pool", make_pool)):
        result[name] = cycle(factory)
        result[name]["after_destroy_used_bytes"] = memory()
    return {"scenario": "two_graph_eager_cycles", "graphs": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--ops", required=True, type=Path)
    parser.add_argument("--rt", required=True, type=Path)
    parser.add_argument("--tensor", required=True, type=Path)
    parser.add_argument("--torch-cuda", required=True, type=Path)
    parser.add_argument("--expanded", action="store_true")
    parser.add_argument("--runtime-isolation", action="store_true")
    parser.add_argument("--low-precision", action="store_true")
    parser.add_argument("--cycle-mcruntime", type=Path, help="Run the frozen two-graph functional cycles")
    parser.add_argument("--mapped-library", type=Path, action="append", default=[])
    args = parser.parse_args()
    products = [args.ops, args.rt, args.tensor, args.torch_cuda, *args.mapped_library]
    maps = mapped_libraries(products)
    print(json.dumps({"mapped_libraries": maps}, sort_keys=True), flush=True)
    if args.cycle_mcruntime:
        print(json.dumps(exercise_cycles(args.device, args.cycle_mcruntime), sort_keys=True), flush=True)
        return
    if args.low_precision:
        print(json.dumps(exercise_low_precision(args.device), sort_keys=True), flush=True)
        return
    if args.runtime_isolation:
        print(json.dumps(exercise_runtime_isolation(args.device), sort_keys=True), flush=True)
        return
    for naive in (False, True):
        print(json.dumps(exercise(args.device, naive), sort_keys=True), flush=True)
    if args.expanded:
        print(json.dumps(exercise_expanded(args.device), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
