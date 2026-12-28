# Ordered OFFSET RMSNorm training on MLU590-M9D

These two opt-in next contracts preserve the FP32 operations in an
expanded BF16 OFFSET norm. Select them explicitly when the frontend
requires this order. The compact projection in RmsNormBackward v1 is a
different rounding contract. No existing contract or default is redirected.

Configure with a matching InfiniRT installation and NEUWARE_HOME.

```sh
cmake -S . -B build-ordered -DCMAKE_PREFIX_PATH="$RT" \
  -DCMAKE_INSTALL_PREFIX="$OPS" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_SUITES=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_TUNING=OFF \
  '-DINFINIOPS_PLATFORM_PACKAGES=cambricon/bang/ordered_rms_training;cambricon/cnnl/sum;cambricon/cnnl/adamw_pointwise;cambricon/cnnl/div_tensor' \
  '-DINFINIOPS_PUBLIC_CONTRACTS=normalization/ordered_rms_norm;normalization/ordered_rms_norm_backward;arithmetic/sqrt;arithmetic/addcmul_scalar;arithmetic/addcdiv_scalar;arithmetic/div_tensor;reduction/sum'
cmake --build build-ordered -j2
cmake --install build-ordered
cmake -S tests/devices/cambricon_ordered_rms_training -B test-ordered \
  -DCMAKE_PREFIX_PATH="$OPS;$RT"
cmake --build test-ordered -j2
test-ordered/ordered_rms_metadata
```

Run `test-ordered/cambricon_ordered_rms_training` with one visible card.
Set INFINIOPS_TEST_CAMBRICON_PCI and INFINIOPS_TEST_CAMBRICON_UUID to the
assigned physical PCI address and 32 lowercase hexadecimal UUID digits.
The metadata executable needs the SDK libraries but does not submit work.

## Binding

The public contracts accept positive [T,C] shapes. The MLU590-M9D
provider accepts contiguous tensors for C = 2560 with 1 <= T <= 1024
and non-residual C = 256 with 1 <= T <= 4096. For head projections
with a weight gradient, pack logical [batch, head, token, channel]
order before flattening to [T,256]. Flattening token-major storage
directly changes the order of the column sum. Frozen weights omit
that reduction, so matching token-major x and dy can be used.
Rebuild the SDK, provider and consumers together in a fresh prefix when
upgrading from a prototype with different contract fingerprints.

Use a native owned stream. Flatten dense [1,T,2560] to [T,2560].
Only pass skip with a separate sum output. Save x or the rounded sum,
the original BF16 w and the FP32 r. In backward, pass that saved matrix
as x, request dskip for the residual pair, and omit dsum if its edge
is unused. A loss using only sum has no norm backward and no weight
gradient. Optional dw controls whether column products are materialized.
There is no graph capture support. Check both contracts before choosing
the pair and recheck the actual gradients before submission.
The backward contract requires dy and dx, and dsum requires dskip.
If the requested combination cannot be bound, keep the expanded expression
with its original order. Never retry after a partial submission. Keep the
plan, tensors and workspace alive until all submitted work has completed,
including on error.

The provider pins the existing CNNL Sum package on the same logical
axes as the expanded chain, and the CNNL Sqrt and DivTensor providers.
Use the same reduction package configuration and libraries as the reference.
A change to the reduction tree or math library requires requalification.
A retained plan owns child plans and no input pointers. Supply a disjoint
256-byte aligned workspace sized by the plan and retain it through completion.
The forward path stores one FP32 matrix and backward stores one or two.
Child scratch is reused in submission order. Synchronize before moving the
plan between queues.

The consumer checks exact residual ties, both queues, rebinding and scratch
rejections. Its cancellation case distinguishes the ordered adjoint from the
compact formula with a saved FP32 r and a two-term exact sum.
