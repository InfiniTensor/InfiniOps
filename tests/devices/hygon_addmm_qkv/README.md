# gfx936 BF16 projection check

Use an isolated modern InfiniOps build with the Hygon InfiniRT SDK, DTK 26.04,
the fixed inputs required by Add, and these platform packages.

```
hygon/dtk/addmm;hygon/dtk/gemm;hygon/dtk/add;hygon/dtk/ops/linear_algebra/addmm/strided.cc;hygon/dtk/ops/linear_algebra/gemm/strided.cc;hygon/dtk/addmm_qkv
```

The optional addmm_qkv package extends the ordinary Addmm selection domain without
changing the FP32 default or intercepting pinned providers. It accepts only
M in {256,396,748}, K=1152, N=3456, contiguous BF16 input and output, weight
strides [1,1152], and contiguous [3456] bias with unit coefficients. Matrices
must be 16-byte aligned. The last 12 rows at M=396 retain the original DTK
submission because changing their reduction changes BF16 results.

Configure this directory against the installed SDK and build qkv_pair.
Run on one visible idle gfx936 device. Both arms use the same SDK and
arguments. The baseline follows the Gemm precision retry and broadcast Add
used after the original Addmm rejects this binding. Each PAIR records two
synchronized wall times in microseconds, using balanced AB/BA order over 128 pairs. Copies,
allocation and plan preparation are outside this measurement.

EXACT compares whole outputs to a staged integer oracle. The old_diff column
counts outputs that would change if the bias were added before rounding the
dot. REBIND compares raw BF16 words with the actual fallback on another stream
and allocation, including a tie at the final cell. No tolerance or NaN
normalization is applied. Device execution errors and any mismatch fail the run.

## InternVL vision linears

Build the separate target `intern_projection` and run it with one visible
gfx936 device. It checks the BF16 domain in `hygon/dtk/addmm`. The optional
`addmm_qkv` extension is unnecessary for this target. M is 1025 and (N, K)
is (1024, 1024), (4096, 1024) or (1024, 4096). The weight stride is [1, K].
Inputs, row bias and output must be compact and 16-byte aligned.

The reference materializes the GEMM product in BF16 before the bias add.
The first pass independently checks tie cancellation at every element,
including the final DTK row. Other passes compare raw words for exceptional
values and wide dynamic ranges. Uploads are synchronized before changing
streams. The plan is rebound to different addresses and tested for rejected
aliases (including shared read operands), attributes and offsets. No timing threshold is imposed by this test.

## Split projections for vision rotary inputs

Assemble `hygon/dtk/addmm_qkv;hygon/dtk/addmm;hygon/dtk/gemm;hygon/dtk/ops`
with the implementation tree selecting `conversion/cast/strided.cc`,
`linear_algebra/gemm/strided.cc` and `linear_algebra/addmm/strided.cc`.
Enable `INFINIOPS_HYGON_CAST_PLANES` to compare against the tiled Cast.
Configure this directory with the DTK CUDA frontend, then build
`split_projection` explicitly. Run on a single visible, idle gfx936 card.
An optional directory argument supplies little-endian BF16 `weight.bin`
(3456x1152, row-major physical storage) and `bias.bin` (3456).
Otherwise all operands are generated locally. A second argument runs just
one trace sample of each implementation path.

`AddmmQkv` is a distinct inference primitive. To use it, preserve the
source storage dtype for the post-rotary conversion. Q and K are already
FP32 after the two BF16 roundings. V is compact BF16. A caller needing
only unbind views should keep ordinary Addmm. Unsupported shapes or bindings
must use the existing projection, views and explicit casts. There is no
automatic interception or added backward rule.

Each PAIR row is T,H,D,iteration, then synchronized host microseconds for
projection with two tiled casts (V view), projection with a single vector
pack (compact V), the split provider, projection alone, DTK Gemm followed by a
single fused bias/pack kernel, and DTK Gemm alone. The two standalone
projections are controls omitting the casts. Where the old Addmm domain is unavailable,
the reference uses the existing DTK Gemm followed by a BF16 row-bias kernel
in the test executable. All plans, allocations and transfers are outside
the measurement. Each test uses eight warmups and 96 balanced repetitions.


For depth and output width 1152, T=256/576/748 use only direct stores.
T=280/288/468/616 keep the final partial tile in the DTK library. Its
BF16 workspace is 2 * (T % 64) * 3456 bytes. The 512-wide T=256 check
and compact short projections (T up to 64, depth and width up to 512)
use DTK for the whole product. These need 2 * T * 3 * H * D bytes.
All scratch allocations must be 16-byte aligned and disjoint from inputs
and outputs. Unqualified bindings stay on the caller's existing path.
