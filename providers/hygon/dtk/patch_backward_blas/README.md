# Hygon RGB patch filter and bias gradients

Assemble the optional `hygon/dtk/patch_backward_blas` package alongside
`hygon/dtk/convolution_backward` with the DTK 26.04 CUDA compatibility
frontend. Both use `spatial/convolution_backward` v1. Explicitly request
`Policy{"hygon.dtk.patch_backward_blas"}` after checking eligibility.
The original MIOpen package retains its default. No new API is needed.

Only compact FP32, one RGB image, groups 1, dilation 1, 14×14 stride and
kernel, zero padding, and exactly dW and db are eligible. The tested grid
and channel pairs are 24×24/1024, 32×32/1024 and 64×64/1152. BLAS may
reassociate FP32 products. Deterministic requests must use the original
path. Use the original provider on an eligibility miss, before submission.
Never retry an execution failure.

Use an explicit stream owned by the current device. X, dY, dW and the
caller-provided scratch require 16-byte alignment. Scratch is disjoint
from every operand and has the same size in bytes as X. Recheck bindings
at each submission. The plan does not advertise graph capture. One device
launch packs X and computes db, followed by one DTK FP32 SGEMM writing dW
directly. The handle pool is per host thread and device.

Compile `tests/check.cc` as C++17 with the installed SDK, InfiniRT, DTK
and source root on the include path. Link infiniops, infinirt and cudart.
Expose one idle DCU and pass its PCI address as the sole argument. The
regression checks every gradient against exact CPU data, a low mantissa
bit, guards, rebindings on two streams, and rejection before submission.
