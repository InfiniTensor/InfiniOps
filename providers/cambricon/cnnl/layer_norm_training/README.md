# CNNL LayerNormTraining

The optional package `cambricon/cnnl/layer_norm_training` adds a variant of
`infini.layer_norm_training@1`. Keep `cambricon/bang/layer_norm_training`
as the primary. Use `cambricon/cnnl/layer_norm_backward` for the paired test.
The new package does not change any shared recipe. It requires matching CNRT
and InfiniRT, the pinned Neuware CNNL 2.2.14 header and library, and MLU590-M9D.

The explicit ID is `cambricon.cnnl.layer_norm_training.two_pass`.
The implementation uses cnnlLayerNormForward_v2 with two-pass variance,
reduced precision disabled, and FP32 mean and reciprocal standard deviation.
Two-pass reductions may round differently from ordered BANG LN2. Never
assume bitwise compatibility across these implementations. Keep the CMake
option `INFINIOPS_CAMBRICON_CNNL_LN_AUTO` OFF unless separately validated.
There is no graph capture guarantee. Unsupported bindings fall through during
automatic selection. A submitted invocation is never retried.

Build the standalone test with this package's test directory as the CMake
source and the installed next Ops and RT prefixes on CMAKE_PREFIX_PATH.
TRACE_CNNL_LN=ON verifies actual vendor calls and reuse of statistics and queue.
Limit visibility to one device and set INFINIOPS_TEST_CAMBRICON_PCI and
INFINIOPS_TEST_CAMBRICON_UUID (32 lowercase hex digits) to its approved
identities. Run check_ln with no arguments for AUTO or --off with AUTO disabled.

AUTO is restricted to full affine BF16, positive epsilon, and 1024, 1152 or
4096 columns, with all supported row counts. The explicit variant also
accepts optional affine parameters and widths up to 8192. The v1 contract
rejects non-contiguous tensors and overlapping outputs before selection.
Fixed-ID and default-off sessions keep their original choice. These changes
do not extend CNNL backward to missing weights.

For a CNNL-only forward package alongside CNNL backward use check_ln --only.
Run check_affine separately to exercise the four possible affine bindings
and exceptional values. The test-only trace is linked only into check_ln.
