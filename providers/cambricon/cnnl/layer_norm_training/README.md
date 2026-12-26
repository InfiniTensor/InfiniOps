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
