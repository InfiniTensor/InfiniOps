# Hygon GELU prepared plan regression

Use a typed DTK SDK with the native GELU and GELU backward providers.
Configure this directory with the DTK C++ compiler, both installed SDK
prefixes (InfiniOps and InfiniRT) in CMAKE_PREFIX_PATH, and CUDAToolkit_ROOT
and HYGON_DTK_CUDA_ROOT pointing at the same DTK CUDA compatibility toolkit.
Build the hygon_gelu_probe target and check that it resolves the intended
libraries. Isolate a single idle device and pass its PCI BDF to the executable.

The probe checks BF16 and FP32 results against FP64 for both GELU modes and
both directions. It includes the 1025 by 4096 vision MLP, empty outputs and
partial blocks. Each plan runs on the original bindings, on a second stream
with each tensor shifted by one element, and again on the original bindings.
It also checks the default provider, guards and input immutability.

For exact BF16 backward the probe also compares the vision shape against
a flat binding bit for bit across all 65,536 input encodings. This includes
non-finite gradients, signed zero, a misaligned output and a second aligned
output on the other stream.
