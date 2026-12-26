# gfx936 BF16 projection check

Use an isolated modern InfiniOps build with the Hygon InfiniRT SDK, DTK 26.04,
the fixed inputs required by Add, and these platform packages.

```
hygon/dtk/addmm;hygon/dtk/gemm;hygon/dtk/add;hygon/dtk/ops/linear_algebra/addmm/strided.cc;hygon/dtk/ops/linear_algebra/gemm/strided.cc;hygon/dtk/addmm_qkv
```

Configure this directory against the installed SDK and build qkv_pair.
Run on one visible idle gfx936 device. Both arms use the same SDK and
arguments. The baseline follows the Gemm precision retry and broadcast Add
used after the original Addmm rejects this binding. Each PAIR records two
synchronized wall times in microseconds, reversing order every pair. Copies,
allocation and plan preparation are outside this measurement.

EXACT compares whole outputs to a staged integer oracle. The old_diff column
counts outputs that would change if the bias were added before rounding the
dot. REBIND compares raw BF16 words with the actual fallback on another stream
and allocation, including a tie at the final cell. No tolerance or NaN
normalization is applied. Device execution errors and any mismatch fail the run.
