# Optional Hygon Copy V1 providers

Both variants accept an explicit stream owned by the active Hygon device.
Neither sets a default, widens the contract, retries a submitted operation
or advertises graph capture. Select a provider using a next SDK policy.

```cpp
using Copy = infini::ops::contracts::Copy;
const infini::ops::Policy linked{std::string("hygon.aten.copy:") + Copy::hash};
const infini::ops::Policy grouped{"hygon.dtk.copy.repeat_heads"};
auto plan = infini::ops::sdk::global_registry().prepare<Copy>(ctx, args, {}, grouped);
plan.run(ctx, args);
```

* The linked provider uses the Hygon Torch 2.9.0+das.opt1.dtk2604 build
  (git 4e3c1e79303a0774d61d4d7efa36c8f27dac7dc6, HIP 6.3.26093, C++11
  ABI 1). It borrows the views on the caller's stream and invokes ATen
  copy_ for BF16 or FP32, equal shapes up to rank eight, nonempty contiguous
  output and at most INT_MAX elements. Exact alias is a no-op. The common
  dependency check verifies five DSOs and the HIP headers. The package
  pins the generated copy_ops.h dispatch declaration separately.
* The independent DTK leaf in ops/movement/copy/repeat_heads.cc requires
  BF16 [1,H,4,T,128] with H in {4,8,16}, 256 through 2048 tokens and a
  zero-stride group dimension over dense HTD or THD storage. Both pointers
  must be 16-byte aligned. Output must be contiguous. This leaf requires
  no Torch libraries. A plan revalidates eligibility on every binding.

With a default installed, retained and cached preferences skip RepeatHeads.
For an immediate call only, use `try_prepare_preferred` with `allow_limited=true`
and run the default on a miss, before any submission.
An explicit policy is strict. A changed address can invalidate alignment,
so use run_if_supported and handle a false result before any submission.

## Standalone check

Use a DTK 26.04 shell, an installed Hygon InfiniRT SDK and a single idle
visible device. Configure InfiniOps with the usual RT revision and library
digest pins. For an isolated co-installation use the following options
from the repository root. Set TORCH to the directory containing lib and
include, and select its matching Python interpreter.

```sh
P=providers/hygon/dtk/aten_copy
cmake -S . -B build-copy \
  -DCMAKE_CXX_COMPILER="$DTK_CUDA/bin/nvcc" \
  -DCUDAToolkit_ROOT="$DTK_CUDA" -DHYGON_DTK_CUDA_ROOT="$DTK_CUDA" \
  -DCMAKE_INSTALL_PREFIX="$SDK" -DCMAKE_INSTALL_LIBDIR=lib \
  -DInfiniRT_DIR="$RT/lib/cmake/InfiniRT" \
  -DINFINIOPS_PINNED_RT_REVISION="$REV" \
  -DINFINIOPS_PINNED_RT_SHA256="$(sha256sum "$RT/lib/libinfinirt.so" | cut -d' ' -f1)" \
  -DINFINIOPS_HYGON_ARCH=gfx936 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_ENABLE_PORTABLE=OFF -DINFINIOPS_PUBLIC_CONTRACTS=movement/copy \
  '-DINFINIOPS_PLATFORM_PACKAGES=hygon/dtk/ops;hygon/dtk/aten_copy' \
  '-DINFINIOPS_FILES_hygon_dtk=movement/copy/repeat_heads.cc;movement/copy/storage.cc' \
  -DHYGON_LINKED_TORCH_ROOT="$TORCH" -DHYGON_LINKED_TORCH_PYTHON="$PYTHON" \
  -DHYGON_LINKED_HIP_INCLUDE_DIR=/opt/dtk/hip/include \
  -DHYGON_LINKED_DEPENDENCY_LOCK="$PWD/$P/dtk-26.04.sha256"
cmake --build build-copy --parallel 2
cmake --install build-copy
export LD_LIBRARY_PATH="$SDK/lib:$RT/lib:$TORCH/lib:$DTK_CUDA/lib64:/opt/dtk/lib:$LD_LIBRARY_PATH"
"$DTK_CUDA/bin/nvcc" -std=c++17 -O2 -arch=gfx936 -x cu \
  -DINFINIOPS_REQUIRE_ABI_CONFIG=1 -I"$PWD" -I"$SDK/include" -I"$RT/include" \
  -c "$P/tests/check.cc" -o build-copy/check.o
"$DTK_CUDA/bin/nvcc" -arch=gfx936 build-copy/check.o \
  -L"$SDK/lib" -L"$RT/lib" -L"$DTK_CUDA/lib64" -L/opt/dtk/lib \
  -linfiniops -linfinirt -lcudart -lamdhip64 -o build-copy/check
build-copy/check test
```

The check compares all input and output bytes including guards. It covers
two nonblocking streams, aligned rebinding, misalignment, partial aliases,
exact self-copy, excluded layouts and types, a padded FP32 source and a
four-dimensional D128 transpose. Initialization completes before submission.
