# Hygon patch convolution regression

Use an installed Hygon SDK with `hygon/dtk/convolution`, its matching InfiniRT,
and the DTK runtime library path from the native profile. Set `DTK_CUDA` to
the DTK CUDA compatibility toolkit. Expose one idle device and pass its
lowercase PCI bus address in `PCI_BDF`.

```sh
cmake -S tests/devices/hygon_convolution -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$DTK_CUDA/bin/nvcc" -DCUDAToolkit_ROOT="$DTK_CUDA" \
  -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA" "-DCMAKE_PREFIX_PATH=$SDK;$RT"
cmake --build "$BUILD" --parallel 2
LD_LIBRARY_PATH="$SDK/lib:$RT/lib:$LD_LIBRARY_PATH" "$BUILD/hygon_convolution_probe" "$PCI_BDF"
```

The probe checks all FP32 outputs against sparse filters at 336, 448 and 896
with 1024 output channels and at 896 with 1152 output channels. It checks
bias-first FP32 rounding, a rebound output on a second stream and untouched
operands. Fallback cases include overlapping patches, strided bias, 1151
output channels at 896 and 1152 output channels at 448.

For BF16 the probe checks 448 with 1024 output channels and 896 with 1152,
each with and without bias. It compares every output bit with a bias-first
FP32 reference rounded once to BF16, including cases sensitive to cancellation
and intermediate rounding. It also exercises strided bias and the remaining
FP32-only shapes through the generic BF16 path.
