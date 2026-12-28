# Routing and sampling contracts

This optional C++ ATen package shares the SDK qualification procedure of the
[functional package](ATEN-FUNCTIONAL-PACK.md). Python runs offline. No model
registry, implicit random generator, or host reference runs in the call path.

## Semantics

* `routed_sum` accumulates routes in FP32. Optional IDs and a local map mask
  missing routes. A map requires IDs.
* `grouped_matmul_plan` produces counts as prefix offsets, gather and scatter
  permutations, and both problem-size tables. Callers specify transposition,
  alignment and whether the first projection is gated. In-group order can vary.
* `routed_quantized_linear` expands selected rows of unsigned byte weights.
  Four-bit values store the low nibble first. Zero points and scales must match
  the declared packing. Products and accumulation use FP32 tensors. Repeated
  destinations accumulate. Peak workspace includes a full FP32 output and
  at least one unpacked matrix. Externally permuted weights require a separate
  layout contract.
* `sample_from_uniform` accepts one logits vector and one explicit draw.
  It uses a descending FP32 CDF and clips the cumulative mass by top-p and
  top-k. Zero temperature selects the maximum. Ties follow the backend sort.

All buffers belong to the caller. InfiniRT retains storage and stream
responsibilities. The rules check dimensions, dtypes and write isolation.
The adapter executes on the requested stream. A backend may allocate temporary
tensors. Test the actual input distribution before choosing this composition
for performance.

## Trial and admission

Probe the target SDK and generate into a new directory.

```sh
python3 tools/aten_pack/probe.py nvidia target.json
python3 tools/aten_routing/generate.py trial --dispatch target.json
```

Select `common/aten/operators` before the absolute trial directory in
`INFINIOPS_PACKAGE_PATHS`. Build the library and its matching test runner. Use
the functional package protocol with both entry points, explicit stream,
native-only mode, repeated direct timings, and the complete log including
backend warnings. Probe metadata identifies the target. It does not establish
support for nested ATen operations.

```sh
python3 tools/aten_pack/qualify.py trial run.jsonl evidence.json \
  --device nvidia --torch "$TARGET_VERSION" --sha256 "$LOADED_LIBRARY_SHA256"
python3 tools/aten_routing/generate.py selected --dispatch target.json --evidence evidence.json
```

Only use trusted evidence collected for the exact trial package. Missing cases,
changed sources, incomplete precision coverage and mismatched SDK identities
block admission. Omit this optional package on unsupported targets. Requalify
after changing the target or the combined build.

Greedy sampling selects the first maximum. When CUDA compilation is available,
a block reduction writes short contiguous vectors' int32 or int64 results
directly into caller storage on the current stream. This path needs no
temporary tensor or host read. Longer vectors and builds without the
optional CUDA source use ATen argmax. A launch error propagates to the caller.
The sampling distribution and the non-greedy path are unchanged.

Keep the
contract's float32 reduction for multi-step sums of reduced-precision
inputs, then convert once. A low-precision output reduction can round
partial sums and lose small residuals under cancellation. Check both index
widths and cancellation cases when qualifying a target.

For qualification, follow the [common build and runtime protocol](ATEN-FUNCTIONAL-PACK.md).
Call `verify_loaded` inside the Linux host after loading both images, collect
both timing paths and retain the entire transcript including the identity line.
