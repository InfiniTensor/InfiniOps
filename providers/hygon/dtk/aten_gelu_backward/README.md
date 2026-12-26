# Hygon linked ATen GELU backward

Build this optional variant with the native DTK default in a Linux Hygon
InfiniRT SDK. Select the following settings in addition to the DTK compiler,
architecture and pinned InfiniRT inputs.

```
-DINFINIOPS_PLATFORM_PACKAGES="hygon/dtk/gelu_backward;hygon/dtk/aten_gelu_backward"
-DINFINIOPS_PUBLIC_CONTRACTS=activation/gelu_backward
-DHYGON_LINKED_TORCH_ROOT=/usr/local/lib/python3.11/site-packages/torch
-DHYGON_LINKED_TORCH_PYTHON=/usr/local/bin/python3
-DHYGON_LINKED_HIP_INCLUDE_DIR=/opt/dtk/hip/include
-DHYGON_LINKED_DEPENDENCY_LOCK=$PWD/providers/hygon/dtk/aten_gelu_backward/dtk-26.04.sha256
```

The lock targets DTK 26.04 and Torch 2.9.0+das.opt1.dtk2604, C++ ABI 1.
Use the matching runtime libraries in the consumer. Avoid loading two
incompatible Torch builds into one process. The package checks the generated
dispatch header separately. It calls the HIP implementation of
`at::cuda::gelu_backward_out` under a HIP stream guard.
The output is preallocated. The operation is asynchronous and uses no caller
workspace. Capture is unsupported.

Select `Policy{std::string("hygon.aten.gelu_backward:") + contracts::GeluBackward::hash}`.
Without a policy the co-installed native DTK provider remains the default.
The variant requires contiguous equal floating tensors with disjoint output,
at most INT_MAX elements and an explicit stream owned by the current device.
A fixed policy rejects unsupported bindings. Use a preference for pre-submit
fallback where the native provider qualifies. Errors after dispatch propagate.

For contiguous BF16 with at least 2^20 elements, a multiple of eight and
all three pointers aligned to 16 bytes, ATen evaluates 8192 FP32 derivatives
with unit upstream gradient. The variant uses 96 KiB of temporary ATen storage
per invocation on the guarded stream. A DTK kernel indexes the derivative by
the BF16 encoding, multiplies by the FP32 upstream value and converts once.
The magnitude partition follows the native DTK implementation, with separate
Inf and NaN slots. Allocation and dispatch overhead can outweigh the savings
on shapes already optimized in the native provider. Benchmark before selection.

Other bindings use the direct ATen out kernel on borrowed views.
The linked library can return NaN on tanh gradients for finite BF16 and FP32
inputs whose square overflows FP32. A same-stream kernel replaces those entries
with the saturated derivative times the upstream gradient. Exact GELU and
FP16 tanh need no correction. Floating point results can differ from the DTK
implementation within the reference tolerance.

Build tests/check.cc with the DTK compiler in C++17 mode against the installed
SDKs, with the InfiniOps source root on the include path for the fixture.
Link infiniops, infinirt, cudart and amdhip64. On one isolated device run the
test without arguments for the FP64 oracle, binding and fallback checks, then
with `bench` for paired samples. Each PAIR row contains rows, columns, dtype,
tanh flag, sample number, native microseconds and variant microseconds.
