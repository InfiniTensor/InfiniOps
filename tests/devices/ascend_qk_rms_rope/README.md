# Ascend Q/K normalization and rotary embedding

Build the existing v1 contracts as an optional pair. A compatible CANN
8.2 compiler root, 9.1 runtime root, and modern Ascend InfiniRT are
required. Use the standard ATen implementation as the default.

```sh
cmake -S . -B out/qkr -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$SDK" -DBUILD_TESTING=OFF \
  -DINFINIOPS_ENABLE_SUITES=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ATEN_DEVICE=ascend \
  -DINFINIOPS_ATEN_TORCH="$TORCH" -DINFINIOPS_ATEN_NPU="$TORCH_NPU" \
  -DINFINIOPS_QKR_TOOLKIT="$TOOLKIT" -DINFINIOPS_QKR_RUNTIME="$CANN" \
  '-DINFINIOPS_PLATFORM_PACKAGES=common/aten/operators;ascend/ascendc/qk_rms_rope' \
  -DCMAKE_CXX_FLAGS="-ffp-contract=off -fno-fast-math -isystem $TORCH_NPU/include/third_party/acl/inc"
cmake --build out/qkr -j2
cmake --install out/qkr
cmake -S tests/devices/ascend_qk_rms_rope -B out/consumer \
  -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$SDK;$RT"
cmake --build out/consumer -j2
TASK_QUEUE_ENABLE=0 python3 tests/devices/ascend_qk_rms_rope/check.py out/consumer/libqkr_test.so
```

Use the runtime library path ahead of the compiler libraries. Keep the
pinned generated kernel library beside libinfiniops. The tests require
one visible device, logical 0, and use a synchronized torch_npu stream.

Select the two explicit policies `ascend.ascendc.qk_rms_rope` and
`ascend.ascendc.qk_rms_rope_backward` after capability checks. The
forward emits dense BF16 values and FP32 inverse RMS per head. Keep
the original gate-split or dense inputs, selected tables and weights
alive through backward. Use the same attributes and a distinct
32-byte aligned workspace of the size returned by the backward plan.
Both plans bind to their original worker, context and noncapturing stream.
Keep the normal route for unsupported layouts before submission.

The kernel accepts head widths 128/256, rotary widths divisible by 64,
1–24 heads per side and independently packed or gate-split projections.
It uses ordered FP32 sums for both the mean square and gradient dot.
Changing the addition order can cross a BF16 midpoint despite small
absolute errors in the saved statistic. The reference checks complete
outputs against independent FP32 arithmetic, then separately requires
exact BF16 rounding given the actual statistic. The comparison uses
zero relative tolerance, 0.004 for BF16 and 1e-5 for FP32 statistics.
