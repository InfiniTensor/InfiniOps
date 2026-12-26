# Optional FlashInfer packed SiLU

Select `nvidia/flashinfer/silu_and_mul` and request provider ID
`nvidia.flashinfer.silu_and_mul` for `infini.silu_and_mul@1:PackedTensor.out`.
It registers as a binding-limited variant. An ordinary retained preference
keeps the original provider so that a later element-aligned offset remains
valid. Immediate selection or a projection with its own fallback may use
the aligned variant. Explicit plans still recheck alignment on every call. An explicit ID is required even when installed alone.
No changes to product defaults, other activation contracts or the framework
dispatcher are required.

## Source and arithmetic

The dependency is the installed **flashinfer-python 0.6.12** wheel, Apache-2.0,
build revision [d768c14e7cf5dd5df45a8a1de78ae815879f108a](https://github.com/flashinfer-ai/flashinfer/tree/d768c14e7cf5dd5df45a8a1de78ae815879f108a).
Set the root to the directory containing its `_build_meta.py`. Configuration
checks [flashinfer.sha256](flashinfer.sha256) against the metadata, JIT source
and five headers. These digests were checked against the installed wheel's
RECORD. Upgrade only after rechecking the complete include closure, launch
geometry and numerical tests.

The CUDA translation unit instantiates FlashInfer's
[`act_and_mul_kernel`](https://github.com/flashinfer-ai/flashinfer/blob/d768c14e7cf5dd5df45a8a1de78ae815879f108a/include/flashinfer/activation.cuh).
The header needs a device function template argument. CMake reads the upstream
[`silu_def_cu_str`](https://github.com/flashinfer-ai/flashinfer/blob/d768c14e7cf5dd5df45a8a1de78ae815879f108a/flashinfer/jit/activation.py)
literal via Python AST into a private build-only include. No wheel code is
executed at configure time. No external source, generated include or vendor DSO
is installed with the SDK. The compiled SDK contains instantiated FlashInfer
code. Include the upstream Apache license and applicable notices when
redistributing a binary.

Both halves are loaded into FP32. The upstream SiLU callback uses CUDA
`__expf`. Its FP32 result is multiplied by the FP32 value before conversion
to output storage. There is no intermediate storage rounding, so neither
`silu_and_mul_staged` version nor the separate-input `gated_activation`
contract is selected. The exponential approximation can affect final bits
near rounding boundaries.

## Build and run the coexistence test

Tested on SM80 with CUDA 12.9.86 and the NVIDIA InfiniRT SDK. Use the normal
InfiniRT provenance settings for your installation. From the InfiniOps root,
with `RT` pointing to the SDK prefix and `FI` to the installed flashinfer directory:

```sh
cmake -S . -B build-fi -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$PWD/sdk-fi" \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DINFINIOPS_FLASHINFER_SILU_ROOT="$FI" \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_LM_COMPAT=OFF -DBUILD_TESTING=OFF \
  '-DINFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/ops/activation/silu_and_mul/strided.cu;nvidia/flashinfer/silu_and_mul'
cmake --build build-fi -j2
cmake --install build-fi
cmake -S tests/devices/nvidia_flashinfer_silu_and_mul -B check-fi \
  -DCMAKE_PREFIX_PATH="$PWD/sdk-fi;$RT"
cmake --build check-fi -j2
LD_LIBRARY_PATH="$PWD/sdk-fi/lib:$RT/lib:$LD_LIBRARY_PATH" check-fi/nvidia_flashinfer_silu_and_mul
```

Run the test with one idle authorized GPU visible. It checks the installed SDK
against independent FP16 and BF16 bit patterns, including examples that change
under double rounding. It also exercises metadata-only preparation, two streams,
rebinding, guard words, empty shapes, aliasing, alignment and padded-row fallback.

## Calling the provider

```cpp
using namespace infini::ops;
Policy flash{"nvidia.flashinfer.silu_and_mul"};
contracts::SiluAndMul::Args args{input, out};
if (functional::can_prepare_silu_and_mul(ctx, args, {}, flash))
  functional::silu_and_mul_args(ctx, args, {}, flash);
else
  functional::silu_and_mul_args(ctx, args);  // co-installed default
```

Use an explicit stream owned by the current NVIDIA device. For nonempty
contiguous FP16/BF16 tensors the two addresses must be 16-byte aligned,
the output width a multiple of eight, and width and flattened row count
each at most INT_MAX. The common contract enforces disjoint input/output
storage. Empty outputs submit no kernel. The launch uses one block per row.
In this revision a partial final block could cause the scalar loop to revisit
vector stores. The provider picks a divisor of the row's vector count up to
1024 threads, so that loop has zero iterations. Large prime vector counts
can have low parallelism.

A prepared plan uses the live addresses and stream after each eligibility
check. Order work on the previous stream before moving the plan. No workspace
or graph capture guarantee is required. A failed preflight can select the
co-installed default independently. Never retry an execution exception.
