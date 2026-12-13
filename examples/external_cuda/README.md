# Installed CUDA source package example

This package implements the canonical RMSNorm contract for NVIDIA float32 input,
weight and output. It supports rank 2/3, padded rows and exact input/output alias.
It is an independent demonstration kernel, not a performance-qualified provider.

Configure its `consumer/` against an installed SDK with a default NVIDIA RMSNorm
provider, matching InfiniRT, CUDA compiler and C++ toolchain. The standalone
`nvidia/cuda/rms_norm` package and the LM recipe both supply this contract.

```sh
cmake -S consumer -B build -G Ninja -DCMAKE_PREFIX_PATH=/path/to/sdk
cmake --build build --parallel 4
ctest --test-dir build --no-tests=error --output-on-failure
CUDA_VISIBLE_DEVICES=1,2 build/external_cuda_consumer
```

`provider-package.cmake` declares CUDA and a private dependency target once.
Additional `.cc`, `.cpp`, `.cxx` or `.cu` files under `providers/` are discovered
on the next build. Helper translation units need no registration macro. The
consumer assembles providers explicitly into a local registry; host global
defaults and legacy implementation slots remain unchanged. The same package can
be selected during a source build with `INFINIOPS_PACKAGE_PATHS`.

The consumer uses the installed public suite's four independent goldens and
shared oracle/checker. CTest verifies the registered provider's metadata and
unsupported dtypes without a CUDA device. On hardware, each provider executes
all float32 cases in eager mode and during Graph replay, including address
rebinding and exact alias. The shared consumer captures
the selected provider and the installed native default on one CUDA stream and
checks both outputs after replay. Unsupported mixed dtypes are outside this
example's declared domain.
The consumer checks explicit rejection for f16, bf16 and f64. Passing `1 host`
also executes the host-aggregated external provider through an explicit Policy.
Two additional empty-batch/head cases verify no writes or kernel launches,
including eager execution, Graph capture/replay, rebinding and alias.
`tools/verify_cuda_package.py` uses a disposable package copy to add exactly one
new `.cu` implementation containing its own kernel, launcher and registration,
build it without editing CMake or tests, execute all four shared cases, and
remove it with automatic reconfiguration. The original multi-TU path is still
built and tested; the derived one-file source and its input hashes are recorded.
This is a source SDK for a matching toolchain/runtime, not a binary plugin ABI.
