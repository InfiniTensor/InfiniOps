# Ordered RGB patch projection on Hygon

Build the optional `hygon/dtk/patch_projection` package with the matching
`spatial/patch_projection` public contract. Select it explicitly with
`Policy{"hygon.dtk.patch_projection.rgb896"}` for compact BF16 tensors
of shapes [1,3,896,896], [1152,3,14,14], optional [1152] and [4096,1152].
The provider is a variant with no default registration.

Use the installed SDK, the matching Hygon InfiniRT and one visible idle
device. Supply its lowercase PCI address in `PCI_BDF`.

```sh
cmake -S tests/devices/hygon_patch_projection -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER="$DTK_CUDA/bin/nvcc" -DCUDAToolkit_ROOT="$DTK_CUDA" \
  -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA" "-DCMAKE_PREFIX_PATH=$SDK;$RT"
cmake --build "$BUILD" --parallel 2
LD_LIBRARY_PATH="$SDK/lib:$RT/lib:$LD_LIBRARY_PATH" "$BUILD/hygon_patch_projection_probe" "$PCI_BDF"
```

The probe compares all output bits against a bias-first ordered FP32 FMA
reference. It exercises a stream change and binding offsets, guard elements,
optional bias, disallowed aliases, misalignment, incomplete patches, packed
inputs and alternate layouts. Nonmatching layouts must decline this variant.
