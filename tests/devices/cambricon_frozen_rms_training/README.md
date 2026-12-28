# Frozen standard RMSNorm training

Use the two next contracts together for a frozen BF16 weight. Flatten
contiguous inputs to [T,C], save x, w and the FP32 [T] inverse RMS r,
and pass contiguous dy to backward. The adjoint rounds dy*w to BF16 and
sums its FP32 product with x. The selected Sum reduction tree, Sqrt and
DivTensor implementations must match those of the expanded expression.

The MLU590-M9D package accepts C of 128 or 4096 and 1 through 65536 rows.
Require 128-byte aligned data, an owned native stream and a disjoint
256-byte aligned workspace. Each plan needs one FP32 matrix, row vectors
padded to 64 elements and the largest child scratch allocation. Use the
reported workspace size, query both plans before choosing this path and
recheck real bindings. Keep operands, scratch and plans alive through
completion, including on errors. Synchronize before switching queues.
Do not retry after partial submission. No capture, residual or dw.

Configure the device SDK with matching InfiniRT and NEUWARE_HOME.

```sh
cmake -S . -B build-frozen -DCMAKE_PREFIX_PATH="$RT" \
  -DCMAKE_INSTALL_PREFIX="$OPS" -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_SUITES=ON \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  '-DINFINIOPS_PLATFORM_PACKAGES=cambricon/bang/frozen_rms_training;cambricon/cnnl/sum;cambricon/cnnl/adamw_pointwise;cambricon/cnnl/div_tensor' \
  '-DINFINIOPS_PUBLIC_CONTRACTS=normalization/frozen_rms_norm;normalization/frozen_rms_norm_backward;arithmetic/sqrt;arithmetic/addcmul_scalar;arithmetic/addcdiv_scalar;arithmetic/div_tensor;reduction/sum'
cmake --build build-frozen -j2
cmake --install build-frozen
```

The metadata test also works with a CPU SDK exposing both public contracts.
It verifies the CPU registry declines the pair without an implementation.

```sh
cmake -S tests/devices/cambricon_frozen_rms_training -B test-frozen \
  -DCMAKE_PREFIX_PATH="$OPS;$RT"
cmake --build test-frozen -j2
ctest --test-dir test-frozen --output-on-failure
```

Run `test-frozen/cambricon_frozen_rms_training` on one visible card with
INFINIOPS_TEST_CAMBRICON_PCI and INFINIOPS_TEST_CAMBRICON_UUID set to the
assigned PCI address and 32 lowercase hexadecimal UUID digits. It checks
both widths, partial tiles, binding rejection, workspace rebinding,
rounding and two cancellation examples. The public suites contain their
exact values and contract-level rejection cases.
