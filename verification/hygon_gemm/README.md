# Hygon public GEMM conformance

The fixture runs the short legacy `Call`, the full legacy `Make` with a short invocation, and then
reuses the same prepared object with live alpha, a new output address and a different stream.
It checks the frozen default slot, the legacy `FullFp32` configuration rejection, zero external
workspace, input immutability and output padding. The candidate also runs the typed default and
`FullFp32` plans. The independent reference uses exactly representable low bits that disappear
in TF32. Both legacy arms must agree byte for byte. The typed default must match the old arm,
and typed `FullFp32` must retain the low bits and the guard bytes.

Configure the fixture against an independently installed SDK for each arm, using the fixed DTK
compiler, `CMAKE_PREFIX_PATH` with the corresponding SDK and fixed RT, and the
`HYGON_DTK_CUDA_ROOT` and `CUDAToolkit_ROOT` paths to the same DTK installation. Build the
`hygon_gemm_public_probe` target. Set `-DHYGON_GEMM_MODERN=OFF` for the original SDK and
`-DHYGON_GEMM_MODERN=ON` for the candidate SDK with both APIs enabled.

Use the same artifact manifest, fixed runtime arguments, shared per-PCI lock and occupancy
threshold as the [Embedding pair](../hygon_embedding/README.md). Pass them to
`python3 -B verification/hygon_gemm/run_pair.py`. The runner emits `gemm-pair.json` after both
arms finish on the same admitted card and the loader and output checks pass. The result covers
this eager precision fixture. Device Graph, unrelated GEMM shapes and model performance each
require separate evidence.

The host precision verifier is included in the regular `verification/tests` suite.
