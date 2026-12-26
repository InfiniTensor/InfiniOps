# Hygon tensor Mul regression

Use the installed modern Hygon SDK containing the candidate and its matching
InfiniRT. Point CMAKE_PREFIX_PATH and LD_LIBRARY_PATH at those installations.
From the repository root, with the DTK compatibility toolkit in DTK_CUDA, run

```sh
cmake -S tests/devices/hygon_mul -B build-mul-test \
  -DCMAKE_CXX_COMPILER="$DTK_CUDA/bin/nvcc" \
  -DCUDAToolkit_ROOT="$DTK_CUDA" -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA"
cmake --build build-mul-test --parallel 1
HIP_VISIBLE_DEVICES="$CARD" CUDA_VISIBLE_DEVICES="$CARD" build-mul-test/hygon_mul 0
```

The test selects the fixed Mul provider explicitly. It compares FP32 and BF16
with an independent FP32 multiply and ties-to-even rounding, including the
sign of zero. NaN payloads may vary. Each prepared plan runs on two streams
with distinct storage and alignment. The provider rejects exact output alias
even though the public contract allows other providers to support it.

For isolated incremental builds, compile main.cc with LOCAL_MUL defined and
link the candidate mul.cc object with its registration symbol renamed via
`-Dregister_hygon_dtk_mul=register_probe_mul`. This uses a local registry and
leaves the installed SDK unchanged.
