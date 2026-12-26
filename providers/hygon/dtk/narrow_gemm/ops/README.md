# Batched FP32 narrow NN candidate

Include `hygon/dtk/narrow_gemm/ops` alongside `hygon/dtk/gemm` in
`INFINIOPS_PLATFORM_PACKAGES` on the qualified gfx936 DTK installation.
The optional package checks the rocBLAS library and SS NN Tensile artifacts
at configure time. Keep those exact artifacts and the same search paths
at runtime. Solution indices are installation-specific.

The candidate ID is `hygon_narrow.hygon.linear_algebra.gemm.tile128`.
For packed operands, ordinary immediate calls can compare this candidate
with DTK through the SDK's online policy on an explicit noncapturing stream.
Existing prepared plans keep their provider. An interleaved right operand
with strides (N, batch*N, 1) requires an explicit ID because the DTK default
does not accept that batch stride. This package does not extend its domain.

The kernel consumes full 128-row blocks, one partial or full column tile
(64 < N <= 128, multiple of eight) and pairs of 16-deep reduction tiles.
Small grids and longer reductions are excluded to avoid crossing into
differently ordered reductions. Each invocation uses the caller's stream
and rechecks addresses, strides, active device and precision policy.
The thread-local rocBLAS handle is separate from the default provider.
Errors after submission propagate without a retry.

Compile `tests/devices/hygon_gemm/narrow_nn.cc` as a standalone C++17
executable against the installed next InfiniOps, InfiniRT and DTK cudart.
Run with one visible device and its PCI address as the sole argument.
It checks packed and interleaved layouts, rebindings, output alias
rejection, numeric results and guards on two nonblocking streams.
