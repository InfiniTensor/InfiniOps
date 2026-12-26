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
