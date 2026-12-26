# Opt-in BF16 residual RMSNorm training

The ordinary NVIDIA native assembly registers both leaves as variants. A direct
next SDK caller can select their IDs with an explicit Policy. To enable the pair
for capability-based clients in a **separate** native build, run the following
after profiles/native/configure.py and before building or installing that SDK.

```sh
cmake -S "$OPS" -B "$BUILD" \
  -DINFINIOPS_PACKAGE_PATHS="$OPS/profiles/native/optional/nvidia_residual_rms_norm"
cmake --build "$BUILD" -j2
cmake --install "$BUILD"
```

Use a dedicated install prefix and rebuild the client against that installation.
Retain other package paths if configured. Do not include a competing device
default for either contract. Re-running configure.py resets package paths.

Require both v1 Tensor.out contracts, an explicit CUDA stream, and contiguous
BF16 matrices with 1–8192 rows and 1–5120 columns. Keep the rounded sum and
FP32 inverse RMS for backward. Recheck the actual gradient bindings before
submission. The weight gradient reduces FP32 products, including in STD mode.
FP32 residual accumulation, in-place updates, and gradients of a BF16 product
rounded **before** reduction are different operations. Do not substitute this
pair for those graphs. No retry after submission.
