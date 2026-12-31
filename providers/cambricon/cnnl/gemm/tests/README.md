# BF16 projection regression

Build the next `cambricon/cnnl/gemm` package with
`INFINIOPS_CAMBRICON_GEMM_BIAS=ON` and include `linear_algebra/gemm`,
`linear_algebra/addmm` and `arithmetic/add` in the public contracts.
The last contract is only needed to exercise the split control. The
test uses the prepared Gemm and the same CNNL OpTensor implementation
selected by Add for these inputs, bypassing Add plan validation.

Compile `consumer.cc` with C++17, `-O3 -ffp-contract=off`, the installed
Ops, RT and Neuware headers, and the source tree's
`tests/devices/cambricon_common` include path. Link infiniops, infinirt,
cnrt and cnnl. Build a second executable with `-DTRACE_BIAS -Wl,-E`,
`trace.cc` and `-ldl` to check the actual CNNL calls.

Isolate one authorized MLU590-M9D and set
`INFINIOPS_TEST_CAMBRICON_PCI` and `INFINIOPS_TEST_CAMBRICON_UUID`
(32 lowercase hex digits without hyphens for the UUID). Run the traced
binary without arguments first. Run the untraced binary with `--bench`
for synchronized times in microseconds. Pair columns after the iteration
number give split, explicit Addmm, and direct CNNL with prebound bias,
respectively. The timings exclude descriptor preparation.

The bias epilogue permits a single BF16 store. In particular
`(1 + 2^-8) + (-1)` yields `2^-8` here, while a separate BF16 Gemm
followed by Add yields zero. Keep the split path for consumers that
require that intermediate rounding. The build option enables a Cambricon
Addmm primary. The scalar BANG variant remains available by explicit ID.
A miss returns control to the caller's fallback. Explicit selection by
`Policy{"cambricon.cnnl.addmm.bias"}` remains available. The domain
requires dense BF16 NT, aligned row lengths, a column bias, unit
coefficients and a successful CNNL descriptor probe. The scratch budget
is bounded by the size of the eliminated BF16 product.
