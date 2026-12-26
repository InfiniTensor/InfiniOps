# Optional Hygon ATen LayerNorm backward

This package implements the existing LayerNormBackward v1 contract. Keep
`hygon/dtk/layer_norm_training` as the default. Select the variant through
`Policy{std::string("hygon.aten.layer_norm_backward:") + contracts::LayerNormBackward::hash}`.
A pinned request rejects unsupported calls. A preference may fall back to DTK
before submission. Execution errors propagate. No graph capture is supported.

Use the co-installation instructions in [the forward package](../aten_layer_norm_training/README.md)
with an independent SDK prefix, the intended InfiniRT revision and
`hygon/dtk/aten_layer_norm_backward` appended to INFINIOPS_PLATFORM_PACKAGES.
Use this directory's dtk-26.04.sha256 for HYGON_LINKED_DEPENDENCY_LOCK.
Compile this directory's tests/check.cc against the installed SDK with the
same DTK flags and the SDK, InfiniRT and DTK libraries. Include both the
wheel's torch/lib and adjacent torch.libs in the runtime library search path.
Run the test and bench modes on a single reserved device.

This adapter targets Hygon Torch 2.9.0+das.opt1.dtk2604, HIP 6.3.26093,
ABI 1. Its device dispatch declaration and linked libraries are checked at
configure time. Use a separate process and matching runtime library search
path for this wheel. Do not load an unrelated libtorch in the same process.

The v1 rule checks contiguous layouts, optional outputs and storage. The
variant requires an explicit stream on the active device, at most INT_MAX
elements and a final dimension of at most 65535. BF16 inputs and gradients use
their original storage dtype. Vendor work and output copies run under the
caller's HIP stream guard. Statistics
are consumed as FP32 without recomputation. Temporary tensors are allocated
by Torch. Vendor reduction order can differ from DTK's ordered implementation.
