# InfiniLM compatibility build

The fixed LM product is a separate Legacy SDK. Build it in its own directory
and prefix. A native-only training SDK does not enable these descriptors.

For the InfiniLM post-load linear-layer tests with a CPU + NVIDIA InfiniRT
installation, enable the small CUDA subset. The following configuration was
tested on an A100 with InfiniRT from the indicated revision. Set RT_PREFIX to
the installed SDK. Set the CUDA compiler and toolkit paths for the target host.

```sh
cmake -S . -B build-lm -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT_PREFIX" -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DINFINIOPS_PINNED_RT_REVISION=ae83a0ce092add678776ef9399c9f7794e3069aa \
  -DINFINIOPS_PINNED_RT_SHA256="$(sha256sum "$RT_PREFIX/lib/libinfinirt.so" | cut -d' ' -f1)" \
  -DINFINIOPS_ENABLE_PORTABLE=OFF -DINFINIOPS_ENABLE_LEGACY=ON \
  -DINFINIOPS_LEGACY_ADDITIONS=ON -DINFINIOPS_ENABLE_LM_COMPAT=ON \
  -DINFINIOPS_LM_USE_MIGRATED_PROVIDERS=ON -DINFINIOPS_LM_NVIDIA_LINEAR=ON
cmake --build build-lm --parallel 2
cmake --install build-lm --prefix "$PWD/install-lm"
```

`INFINIOPS_LM_NVIDIA_LINEAR` defaults to OFF. It adds the migrated NVIDIA Add,
Copy and GEMM bindings to the CPU recipe for weight conversion and linear
forward execution. It is mutually exclusive with the complete pinned
`INFINIOPS_ENABLE_NVIDIA` recipe. Choose the full product when the model
requires additional NVIDIA operators. Load the matching RT and Ops libraries
together and verify the loaded paths before testing.
