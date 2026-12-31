# Packed routed linear

The Marlin layout is an overload of routed quantized linear. Its identity is
`infini.routed_quantized_linear@1:Marlin.out`. The C++ binding is
`functional::routed_quantized_linear_marlin`. The ordinary byte-packed overload
has different storage and its own public binding.

## ABI and arithmetic

Let M be the input rows, K the input width, E the number of matrices, G the
number of quantization groups and N the output width. R is the routes
attribute. All buffers must be nonempty and contiguous. The caller owns an
exclusive destination. Offsets, ownership and stream lifetime remain in
InfiniRT. InfiniOps handles the mathematics of the physical layout.

* Input is [M,K] FP16 or BF16. The optional INT8 domain requires FP32
  input_scales [M,1] and G = 1.
* Packed weights are little-endian INT32 [E,K/16,N×16/(32/bits)] for bits 4 or
  8. K must be divisible by 16 for floating inputs and 32 for INT8 inputs.
  N must be divisible by 64. Each 1024-element tile is stored in lane order.
* Scales are FP16 or BF16 [E,G,N]. They determine the output dtype and match
  floating activations. G divides K. An optional integer zero point array is
  packed into INT32 [E,G,N/(32/bits)]. Without it, subtract 2^(bits−1).
  Bias [E,N] is optional and uses the same dtype as scales. Scale, zero-point
  and bias columns use their respective Marlin permutations.
* For floating activations optional paired INT32 tables perm and group_index
  [E,K] supply the logical source column and scale group for each packed
  column. Validation of these device values synchronizes before any gather or
  output write. Otherwise consecutive groups partition K.
* INT32 order [capacity] stores flat destination row IDs. Each consecutive
  block_rows slots belong to the corresponding INT32 groups entry. There
  must be ceil(capacity / block_rows) entries. The INT32 count [1] is an
  exclusive upper bound on live slots. A slot contributes when its index is
  below count and both its row and group ID are in range. This also defines
  padding for partial blocks and nonlocal groups.
* Each live row i reads input row floor(i/R). Multiply it by its selected
  dequantized matrix, add optional bias, then multiply by the optional weight
  at i. Weights may be flat or [M,R], FP32 or the output dtype. Repeated rows
  accumulate. Unselected rows are zero. FP32 intermediates are written to
  [M×R,N] in the declared output dtype. Parallel additions can differ in the
  last bits.

The provider uses ATen operations on the active device. It materializes
selected matrices in batches and reuses a decoded matrix across one routing
block. Each batch contains at least one matrix. The staging budget of 2^20
elements applies separately to batched weights, inputs and outputs subject to
that one-block minimum. The result accumulator requires 4×M×R×N bytes.
Unpacking, permutations, indices and ATen workspaces consume additional
memory. A partial single block uses its actual capacity. Paths requiring
opaque workspaces, floating zero points, nonstandard scale encodings and
partial reductions across devices fall outside this contract.

## Trial and validation

Use the [functional package procedure](ATEN-FUNCTIONAL-PACK.md). Select
`common/aten/operators` before the generated absolute directory in
`INFINIOPS_PACKAGE_PATHS`. Compile the shared library and matching runner.
Capture the full native-only run with explicit device stream, both entry
points, complete positive and rejection cases, and direct-call timings.

```sh
python3 tools/aten_pack/probe.py nvidia target.json
python3 tools/aten_marlin_pack/generate.py trial --dispatch target.json
# Build and test the trial before qualifying it.
python3 tools/aten_pack/qualify.py trial run.jsonl evidence.json \
  --device nvidia --torch "$TARGET_VERSION" --sha256 "$LOADED_LIBRARY_SHA256"
python3 tools/aten_marlin_pack/generate.py selected --dispatch target.json --evidence evidence.json
```

The provider has no runtime dependency on vLLM. The layout follows the
[Marlin packing test](https://github.com/vllm-project/vllm/blob/ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab/vllm/model_executor/layers/quantization/utils/marlin_utils_test.py)
and the [column permutations](https://github.com/vllm-project/vllm/blob/ffc4f08c8ee130d4ea6347c1bf31ffd4f8af28ab/vllm/model_executor/layers/quantization/utils/marlin_utils.py)
of the pinned format. Requalify the generated package for each target and SDK.

For qualification, follow the [common build and runtime protocol](ATEN-FUNCTIONAL-PACK.md).
Call `verify_loaded` inside the Linux host after loading both images, collect
both timing paths and retain the entire transcript including the identity line.
