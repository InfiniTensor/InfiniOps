# Native MetaX ATen GELU

Optional next provider for `infini.gelu@1:Tensor.out`. The ID is
`metax.aten.gelu`. It registers a variant only. Applications select it with
`Policy{"metax.aten.gelu"}`. Retain the existing MACA provider for the
default and for unsupported views. Check eligibility before dispatch.
Do not retry on an exception after submission.

This package calls the installed MetaX PyTorch 2.8.0+metax3.5.3.9
`at::cuda::gelu_out` C++ entry point. The distribution reports git revision
`016d0a82133a58f06f34fa2b7aecbf29a9218a20`. The CUDA names are the
vendor's compatibility interface on MACA 3.5.3.18. No framework or vendor
sources are bundled. CMake verifies the InfiniRT runtime location and hashes
the dispatch, borrowed-tensor and stream headers and four DSOs. Keep this
build in a process using that single native Torch installation and verify the
loaded library paths. Loading a different Torch with the same SONAME is unsafe.

The original contract validates matching floating types, equal shapes and
disjoint storage. The provider additionally requires contiguous views or pitched
matrices with unit column stride, at most INT32_MAX elements of addressable
span, and execution on an explicit current primary-context stream.
FP16, BF16, FP32 and FP64 support both modes. The bound flag selects
`"none"` (erf) or `"tanh"`. The plan borrows each invocation's buffers and
writes the supplied output directly, with zero caller workspace. Empty
outputs are untouched. Keep storage live until stream completion, order
previous work before rebinding on another stream and avoid concurrent plan
use. No graph capability is declared. Rounding may differ from MACA.

## Build and test

Use an absolute native Torch directory containing include and lib. Pass
`-DINFINIOPS_METAX_ATEN_ROOT="$TORCH"` and add `metax/aten/gelu` to
`INFINIOPS_PLATFORM_PACKAGES`. Use mxcc, the matching MetaX InfiniRT, ABI 1
and `INFINIOPS_ENABLE_LEGACY=OFF`. A standalone build has no implicit
GELU provider. No default recipe changes are needed.

From this directory, for an installed SDK containing the variant:

```sh
cmake -S tests -B build-check -DCMAKE_PREFIX_PATH="$OPS;$RT" \
  -DInfiniRT_METAX_ROOT=/opt/maca -DCMAKE_CXX_COMPILER=mxcc -DCMAKE_BUILD_TYPE=Release
cmake --build build-check -j2
ctest --test-dir build-check --output-on-failure
```

For an existing MACA SDK without the variant, additionally set
`-DGELU_ATTACH=ON -DINFINIOPS_METAX_ATEN_ROOT="$TORCH"` to attach it in a
local test registry alongside the SDK’s MACA default and verify strided fallback. Run with one
authorized visible device. Tests compare both modes to FP64 formulas, sweep
all 16-bit encodings, check empty writes, guards, aliasing, mode changes,
stream and offset rebinding, and reject unsupported layouts.
