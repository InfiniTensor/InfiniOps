# Optional FlashInfer integration

The [header adapter](../../providers/nvidia/flashinfer/generated/README.md)
adds NVIDIA implementations to existing InfiniOps contracts. This directory
adds a separate C++ contract package and an optional Python SDK binding.
Neither is enabled by a default build. All three mechanisms require CUDA.
A non-NVIDIA device can continue to use its own providers for overlapping
operations.

## C++ extension package

Generate against the same FlashInfer include directory used at configure
time. The package records SDK header digests and rejects stale generated
sources. Use a fresh output directory per SDK. Add the resulting directory
to the ordinary InfiniOps package paths alongside the desired providers.

```sh
python3 -B tools/flashinfer_pack/generate.py --sdk "$FLASHINFER_INCLUDE" \
  --output "$BUILD/fi-ext"
cmake -S . -B "$BUILD/ops" -DCMAKE_PREFIX_PATH="$INFINIRT" \
  -DINFINIOPS_PACKAGE_PATHS="$BUILD/fi-ext" \
  -DINFINIOPS_PLATFORM_PACKAGES=nvidia/flashinfer/generated \
  -DINFINIOPS_FLASHINFER_INCLUDE="$FLASHINFER_INCLUDE" \
  -DINFINIOPS_ENABLE_PORTABLE=OFF
```

The generated package includes contracts, validators, implementations and
positive and rejection cases for the standard tensor runner. Select an
implementation by its `nvidia.flashinfer.<name>` ID to measure its own
direct cost on an explicit stream. Generated files stay in the build tree.

| Name | Domain |
| --- | --- |
| `gelu_and_mul` | Packed gate and value. The `approximate_tanh` attribute selects the cubic approximation. Each output row spans a multiple of 16 bytes. |
| `rms_norm_offset` | Scale by one plus the supplied weight. One matching weight per last-axis element. |
| `merge_attention_state` | Combine two partial attention results and their FP32 base-two log sums. |
| `merge_attention_states` | Reduce the state axis of an [N,S,H,D] tensor. FP16/BF16 values with FP32 base-two log sums. |
| `pack_bits` | Nonempty bool vector to bytes. The `little_endian` attribute selects bit order within each byte. |
| `top_k_renorm_probs` | Dense FP32 [batch, vocabulary] probability rows, scalar k in [1, vocabulary]. Ties at the cutoff are retained. |
| `top_p_renorm_probs` | Dense FP32 probability rows, scalar p in (0, 1]. Retains ties at the nucleus cutoff. |
| `rotary_embedding_from_positions` | Cache-free Q/K rotation, FP16 or BF16 [tokens, heads, width], Int32 positions. Supports adjacent and split-half pairing. |
| `scaled_dot_product_attention_state` | Dense [length, heads, width] queries, keys and values. Returns weighted values and FP32 log2 normalization factors. The provider calls decode for one query, prefill otherwise. |
| `paged_decode_attention_state` | One query per nonempty CSR row with shared, read-only prefix pages. Both outputs use the same conventions as dense attention. |
| `paged_prefill_attention_state` | Multiple queries per request with CSR KV pages, explicit query offsets and optional causal masking. |
| `ragged_prefill_attention_state` | Multiple queries per request with independently concatenated Q and KV rows. |
| `group_quantize_i8` | Dynamic group-wise quantization of FP16/BF16 rows with FP32 scales. The register kernel requires groups of 128. |
| `segment_pack_bits` | Boolean segments delimited by host bit and byte offsets. Empty segments preserve the previous byte offset. |
| `sample_from_logits` | Draw one Int32 categorical index per finite FP32 logits row. |
| `scatter_paged_kv` | Write independent tokens to allocated pages by batch and logical position. The cache updates are in-place. No sequence length changes. |
| `sample_from_probs` | FP32 unit-mass rows with unfiltered, top-k, nucleus, joint top-k plus nucleus, or relative minimum probability sampling. Returns Int32 IDs and boolean validity. |
| `chain_speculative_sampling` | Compare draft and target distributions, emit accepted prefix and one more token, return total accepted and emitted counts. Unused tokens are -1. |

The optional mappings require compatible SDK entry points. Inspect
`manifest.json` for each skipped signature. The probability operators expect
finite nonnegative unit-mass rows. The validator checks shape, type, storage
and scalar thresholds without reading device values. Top-k reserves one
SDK radix state per row in caller-provided scratch. The common adapter
checks scratch capacity, alignment and disjointness at execution and never
stores the supplied address. RoPE uses full heads of width 64, 128, 256 or
512 and writes new Q/K buffers. It is distinct from the existing in-place
rotation with a supplied cosine/sine table.

The floating-point providers require nonempty dense 16-byte-aligned storage
and signed 32-bit element counts. The merge providers support head widths
64, 128, 256 and 512 within the SDK block limit. All outputs must be disjoint.
The package checks for source contract collisions. SDK signature changes
fail generation so the corresponding mapping can be reviewed.

## Attention, paging and sampling contracts

The attention providers take FP16 or BF16 of width 64 or 128, with matching
Q/K/V element types. Choose a positive scale or zero for the reciprocal square
root of the head width. Causal masks align to the bottom right. Decode needs
a query/KV head ratio supported by the CUDA SDK. The page table uses host
Int32 offsets, page IDs and last-page lengths. Empty decode rows are rejected.
All CUDA launches, including the unsplit per-request schedule, inherit the
caller stream. The paged result includes log2 sums, unlike the independent
widths and dense block table of the existing paged causal decode contract.
There is no implicit KV write. Dense attention uses the SDK's unpartitioned
launch without a quadratic scratch tensor.

Batched prefill uses one shared query scheduler for paged and ragged data.
The launcher checks query and KV spans before submission. An unsplit query
grid reserves at most one masked tile per request in addition to active
tiles. Scratch holds the input offsets, page metadata where applicable,
three Int32 indices and a validity flag per launch slot, and one Int32
chunk size. No attention probability matrix is materialized. Offset
vectors are host Int32 tensors and follow the lifetime rules below.

For group quantization, the scale is the greater of the group absolute
maximum and epsilon divided by 127. The input is divided by the scale,
clipped to the symmetric range [-127,127], and rounded to nearest with
halfway values rounded towards positive infinity. Epsilon must allow
a normal FP32 scale. Segment bit packing starts a new byte at each
segment and pads the final byte with zeroes.

Page offsets must start at zero and end at the number of indices. Positioned
writes reject unallocated pages and duplicate physical destinations. All
host control arrays, including speculative draft IDs, must remain immutable
until stream completion. The caller supplies scratch for staging these arrays.
This is an eager interface. It does not promise capture support for pageable
host storage. No device metadata is read back to make dispatch decisions.
Sampling seed and offset are invocation arguments, defaulting to zero.
Repeatability applies to the chosen algorithm and SDK. The caller advances
the counter and supplies valid probability rows.

The ordinary tensor runner checks metadata rejection during prepare. For
host-content errors use the additional execution test generated below.
It uses the same tensor fixtures, an explicit stream, the named provider
and public dispatch. It requires successful preparation, checks the precise
execution-stage rejection and verifies storage and guard bytes after each call.

```sh
python3 -B tools/flashinfer_pack/execution_tests.py "$BUILD/fi-ext" "$BUILD/negative.cc"
```

Compile that source with the same build includes and libraries as the runner,
plus `benchmarks/portable` for its InfiniRT session header and
`-DBASELINE_DEVICE=kNvidia`. The session uses device memory and an explicit
stream. No Portable implementation is required.

## Python SDK API

The SDK binding uses the installed wheel's original signatures, tensors,
mutation semantics and wrapper classes. This is an optional development API,
independent of the installed C++ ABI. It does not install Python callbacks
into the C++ dispatcher. Its signatures and probes are reported separately.
The SDK itself controls JIT, workspace allocation and supported architectures.

Generate a catalog offline from an unpacked wheel without importing it.

```sh
python3 -B tools/flashinfer_pack/catalog.py "$WHEEL/flashinfer" "$BUILD/api.json"
```

The catalog includes root re-exports, first-level package exports, explicit
public lists, submodule functions marked with `flashinfer_api` and public
methods of exported wrappers. Aliases, constants, utility functions and
unavailable optional dependencies can appear. Names do not count as verified
implementations. Some SDK methods are available only on an initialized
instance. An inherited or re-exported public method can also be resolved
from that instance without a static declaration.

```python
from tools.flashinfer_pack.sdk import FlashInfer, Unsupported

sdk = FlashInfer(device_index=0, platform="nvidia", version="0.7.8")
op = sdk.bind("rmsnorm")
y = op.invoke((x, weight), {"eps": 1e-6}, stream=stream)
wrapper = sdk.bind("BatchDecodeWithPagedKVCacheWrapper")(workspace)
sdk.bind("BatchDecodeWithPagedKVCacheWrapper.plan", owner=wrapper)(*plan_args)
run = sdk.bind("BatchDecodeWithPagedKVCacheWrapper.run", owner=wrapper)
out = run(q, cache)
```

Reuse a bound operator. For repeated calls, only the last successful
positional arity and keyword names are cached. Tensor and stream membership
are checked each time. No input tensor is cached. An optional `signature` string pins the runtime
signature returned by `str(inspect.signature(op))` for the exact SDK.
Unknown symbols, wrong targets and missing SDK dependencies raise
`Unsupported`. Invalid calls and backend execution errors propagate.
CPU tensors are permitted for SDK metadata such as plan controls. Keep
tensor storage and the owner alive until the stream completes. No device
copy or cross-platform substitution is performed by the binding.

## Qualification

Expose only one idle NVIDIA device, isolate the JIT directory and limit
compiler parallelism. Use an external card lease when machines are shared.
For a runtime signature inventory alone, use `--bindings-only`.

```sh
export FLASHINFER_WORKSPACE_BASE="$BUILD/fi-cache" MAX_JOBS=2
python3 -B -m tools.flashinfer_pack.qualify --version 0.7.8 --wrappers
```

The probe reports direct synchronized wall times in microseconds. The
two paths use the same callable with and without argument and device
checks. Each uses two rounds in ABBA order after JIT and three warmup
iterations per round. Mutable arguments are restored before timing.
Inputs are small numerical probes. One-hot sampling checks deterministic
outcomes only. It cannot establish distributional or RNG equivalence.
Attention LSE uses the FA2 precision schedule on the tested A100 tile,
and reports the independent FP32 oracle discrepancy. A bound signature,
an unsupported input, an execution error and a numerical pass are distinct
outcomes. A pass applies only to the reported device, SDK and fixture.
