# Native Hygon LoRA pair

Use a next InfiniRT build for Hygon and the matching DTK 26.04 toolchain.
Explicitly include `hygon/dtk/lora_linear` in INFINIOPS_PLATFORM_PACKAGES
when building the next SDK with DTK nvcc, gfx936 and legacy disabled.
The existing GEMM package can coexist. A mixed SDK should keep its prior
default and select both rank-eight IDs explicitly before either call.
Use a single native context per device, as required by GemmHandlePool.
No automatic plugin selection is provided.

With one idle gfx936 isolated and the SDK and runtime on the loader path:

```sh
cmake -S tests/devices/hygon_lora_pair -B pair-test \
  -DCMAKE_PREFIX_PATH="$OPS;$RT" -DCMAKE_CXX_COMPILER="$DTK/bin/nvcc" \
  -DCUDAToolkit_ROOT="$DTK" -DHYGON_DTK_CUDA_ROOT="$DTK"
cmake --build pair-test -j2
ctest --test-dir pair-test -V
```

The host oracle uses sparse one-hot rows to make the BLAS products exact.
It checks input bits, output bits, guards, NaN locations, optional dx,
rounding after projection and scaling, invalid bindings and stream changes.
The test also destroys both borrowed streams between shapes.
