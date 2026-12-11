# Hygon BW / DTK 26.04 source-provider pilot

This machine-specific example registers Add, RMSNorm and vendor BLAS Gemm
through the host's sole Registry. It is not a complete Hygon LM recipe.
The outer recipe explicitly selects DTK's CUDA-compatible nvcc as CXX,
ABI 0, Release, and gfx936. It does not enable the NVIDIA provider recipe.

The [fixed LM smoke procedure](LM-SMOKE.md) covers building and installing
an independent Hygon SDK and comparing unmodified LM wheels.
The native compatibility package is under `legacy/providers/hygon`.
Use that directory through `INFINIOPS_PACKAGE_PATHS` when staging a build
without examples. The example package entry point forwards to the same recipe.
Set `HYGON_DTK_CUDA_ROOT` in the provider and consumer CMake configurations
when the selected DTK toolkit lives outside `/opt/dtk/cuda/cuda`. The recipe
selects the compiler from the same toolkit before configuring CMake. Pass
`CUDAToolkit_ROOT` with that location so the fixed InfiniRT package also
resolves the DTK runtime there. The native package, linked Attention package
and standalone consumers check that `CUDA::cudart` resolves to the same
runtime and CUDA runtime headers as the selected DTK installation.
Device source packages check the compiler path at configure time. Use
`-DCMAKE_CXX_COMPILER="$DTK_CUDA/bin/nvcc"` for these packages and set
`CMAKE_CXX_COMPILER_LAUNCHER` for a compiler cache. Host-only packages such
as `hygon/dtk/gemm` can use the host C++ compiler with the same DTK runtime.
Use a compiler path without spaces with DTK 26.04, whose frontend splits
the library search path during CMake's compiler probe.

For the typed KV-cache Attention provider, select
`-DINFINIOPS_PLATFORM_PACKAGES=hygon/dtk/linked_kv_attention`. It requires
the DTK InfiniRT SDK, ABI 0, `HYGON_LINKED_FLASH_ATTENTION_LIBRARY` with
`HYGON_LINKED_FLASH_ATTENTION_SHA256`, and the locked
`HYGON_LINKED_TORCH_ROOT`, `HYGON_LINKED_HIP_INCLUDE_DIR` and
`HYGON_LINKED_DEPENDENCY_LOCK` inputs. A dual-interface build using the
linked Attention recipe selects this provider automatically and retains legacy
slot 16. The typed provider reports device graph capture as unsupported
pending qualification.

`-DINFINIOPS_PLATFORM_PACKAGES=hygon/dtk/linked_varlen_attention` selects
the typed packed and paged Varlen Attention provider with the same locked
dependency inputs. It checks the frozen `mha_varlen_fwd` export and remaps
logical KV blocks to 64-token physical pages. Both packages can be selected
together. The dual-interface recipe keeps Varlen slot 16, and the typed
Varlen provider also leaves device graph capture disabled pending qualification.

The typed Torch HIP alternatives are `hygon/dtk/aten_add`,
`hygon/dtk/aten_gemm`, and `hygon/dtk/aten_rotary_embedding`. Each selects
its public contract and pins the same Torch and DTK inputs. The ATen packages
can be selected without either linked Attention package or the FlashAttention
library. The dual-interface recipe selects the corresponding typed package
for each entry in `HYGON_ATEN_ROUTES` and retains the original ATen slots
for Add (1), Gemm (2), and RotaryEmbedding (1). The alternatives keep the
explicitly configured native defaults. Device graph capture is unqualified.

Select `hygon/dtk/aten_mul` to add the modern tensor and scalar Mul
implementations. The package supplies both public contracts for FP32 and FP64,
uses the caller's DTK stream, and reports graph capture as unsupported.
It can be installed with the legacy component disabled. The legacy ATen slot 8
still belongs to the optional fixed compatibility package.

Select `hygon/dtk/aten_cat` for the modern Cat implementation on DTK.
The installed consumer can generate its checks from the public Cat suite with
`verification/tools/generate_hygon_tensor_suite.py`. The same fixtures exercise
FP32, FP16, BF16 and bool under the DTK runtime.

`legacy/providers/hygon/prepare_source.py` imports the hash-verified closure of the auxiliary headers
named by the selected compatibility sources. Add and RMSNorm obtain their
Kernel from their independent DTK packages, which verify their own native
inputs from InfiniOps `1ca4777610d77e9063fffdb975ab35da8466104d`. Public operator declarations
come from the compatibility SDK. The retained `dispatcher.h` performs dtype
template dispatch; no old OperatorFactory, execution Registry or RT is copied.
DTK supplies `cublas_v2.h`, libcublas and libcudart. Both SDKs use one fixed RT.

The package reuses the host RMS contract. The modern RMS view supports FP32,
FP16 and BF16 input/output with each of those three weight dtypes, and exact
input aliasing. It requires nonempty rows within the native grid limit.
Legacy slot 0 and capture_safe=false remain. The fixed native LM object uses
the shared submission's compile-time native policy, preserving its original
block-size query, layout and alias kernel without changing modern qualification.
The standalone `tests/test_rms_metadata.cc` consumes installed contract
headers and runs without a device. It checks alias qualification and row-grid
limits in addition to a padded rank-three view.

`INFINIOPS_HYGON_LM_PRIMITIVES=ON` selects fourteen additional slot 0 routes for
Copy, Embedding, RotaryEmbedding, FusedAddRmsNorm, SiluAndMul, Softmax,
ReshapeAndCacheFlash, Argmax, Gelu, Relu, Sigmoid, Silu, TopkSoftmax and
Convolution. All fourteen also expose installed typed contracts.
The LM recipe also assembles the shared fixed CPU sampling provider. It
preserves the old CPU `TopKTopPSamplingFromLogits` slot 0 and its typed view.
The base recipe selects both independent typed AddV2 and RMSNorm packages
alongside their legacy slot 0 adapters. Add's two old overloads are registered
explicitly in both configurations; the independent package is the sole owner
of the modern AddV2 view.
To build the AddV2 Plan independently of the legacy SDK, select
`hygon/dtk/add_v2` with `INFINIOPS_PLATFORM_PACKAGES` and set
`INFINIOPS_HYGON_ADD_PINNED_OPS` to the frozen source snapshot.
The dual profile keeps the slot 0 overloads and selects the same modern
provider ID.
The typed Add domain covers the public contract's 12 numeric dtypes, empty
outputs and exact in-place input aliasing. Partial overlap and broadcast aliases
are rejected. The owning device must be current; device Graph capture remains
unqualified. Use `hygon_pilot --check-modern-add` to check broadcast, padded
output, address rebinding and exact in-place execution. Legacy Add is unchanged when the
option is disabled or enabled.
It also selects the typed DTK GEMM provider. Select `hygon/dtk/gemm` directly
to build it with the modern SDK and the DTK InfiniRT. The provider calls
DTK BLAS and uses one handle per worker and device. It obtains its public
contract and layout checks from the shared directories.
It supports matching FP16, BF16, or FP32 storage and BLAS-compatible leading
dimensions and batch strides. FullFp32 uses the original DTK FP32 compute
mapping. The owning device must be current before preparation or submission.
Workers must keep the DTK runtime contexts alive until their handle pools
are destroyed and outstanding work completes. Device capture remains disabled.
The dual recipe retains the existing dedicated legacy GEMM slot. The extended consumer
reuses the legacy GEMM fixture for a prepared invocation on another stream
with a rebound output address.
Argmax preserves the original CUB reduction at legacy slot 0. Its typed
provider reuses the frozen block reduction with first-NaN and first-tie
semantics, and supports contiguous flattened and last-axis matrix reductions.
Select `hygon/dtk/argmax` and supply `INFINIOPS_HYGON_ARGMAX_PINNED_OPS` to
build the modern reduction independently. The compatibility recipe selects
the same package and compiles a private CUB submission for legacy slot 0.
Wide reductions receive workspace from the caller. Run
`hygon_pilot --check-modern-argmax` on an admitted device to check ties across
workspace chunks. `hygon_pilot --check-legacy-argmax` checks FP64 values that
would tie in FP32, output guards, the default workspace and an explicit
workspace on another stream.
The compatibility importer follows locked native includes from the pilot,
`legacy/providers/hygon/`, and the private CUB submission. Standalone typed
providers stage their native inputs from the manifest in each provider package.

Select `hygon/dtk/softmax` through `INFINIOPS_PLATFORM_PACKAGES` and point
`INFINIOPS_HYGON_SOFTMAX_PINNED_OPS` at the fixed source. The LM primitives
recipe reuses the package with the old slot 0 adapter. Typed Softmax requires
the owning device to be current before both preparation and execution.
`tests/test_softmax_ownership.cc` checks the axis, launch grid and device
ownership using simulated device responses.

The typed Copy package can be selected with `INFINIOPS_PLATFORM_PACKAGES=hygon/dtk/copy`
and `INFINIOPS_HYGON_COPY_PINNED_OPS` pointing at the fixed source. The LM primitives
recipe reuses this package and keeps slot 0 in `legacy/providers/hygon/copy.cc`.
The typed Plan checks the current device before preparation and submission.
Preparation checks launch limits before allocating shape and stride metadata.
`tests/test_copy_ownership.cc` checks both gates and reuses a prepared Plan
with rebound storage after its device is restored.

Select `hygon/dtk/fused_add_rms_norm` through `INFINIOPS_PLATFORM_PACKAGES`
and point `INFINIOPS_HYGON_FUSED_RMS_PINNED_OPS` at the fixed source. The
modern package shares the CUDA-style layout checks and kernel submission.
The LM primitives recipe reuses this package and keeps the dedicated slot 0
adapter in `legacy/providers/hygon/fused_add_rms_norm.cc`. The typed plan
reports device capture as unsupported until its capture and replay behavior
has been verified on DCU. `tests/test_fused_add_rms_norm_qualification.cc`
checks the input layout and current-device admission without a device.

Select `hygon/dtk/rotary_embedding` through `INFINIOPS_PLATFORM_PACKAGES`
and point `INFINIOPS_HYGON_ROTARY_PINNED_OPS` at the fixed source. The typed
plan submits the pinned device kernel using shared CUDA-style geometry.
The LM primitives recipe reuses the package and keeps the slot 0 adapter
in `legacy/providers/hygon/rotary_embedding.cc`. Empty keyless calls remain
eligible. With a key present, empty positions are rejected. The installed SDK
test `tests/test_rotary_qualification.cc` uses a simulated submission to
check qualification, the geometry of padded heads, and plan execution.

Select `hygon/dtk/embedding` through `INFINIOPS_PLATFORM_PACKAGES` and
point `INFINIOPS_HYGON_EMBEDDING_PINNED_OPS` at the fixed source. The typed
plan shares CUDA-style gather and renormalization submission. It prepares
strided-view metadata and optional renormalization state on the owning
device. The LM primitives recipe reuses the package and preserves all three
legacy overloads in slot 0. `tests/test_embedding_domain.cc` checks the
signed index and launch limits for gather and renormalization.

Select `hygon/dtk/gelu`, `hygon/dtk/sigmoid`, or `hygon/dtk/silu` for the
independent unary providers. For the selected package, set the corresponding
`INFINIOPS_HYGON_GELU_PINNED_OPS`, `INFINIOPS_HYGON_SIGMOID_PINNED_OPS`, or
`INFINIOPS_HYGON_UNARY_SILU_PINNED_OPS` to the fixed source. The dual profile
preserves slot 0 and selects the same modern providers. The typed SiLU plan
uses the frozen value function with one pointer for exact in-place views.
GELU and Sigmoid require disjoint storage. All three retain unqualified
device capture on Hygon. `tests/test_unary_activation_qualification.cc`
checks the shared registration, launch boundary, and device and alias
qualification using simulated submissions.

Select `hygon/dtk/relu` with `INFINIOPS_HYGON_RELU_PINNED_OPS` pointing at
the fixed source to build ReLU independently. A prepared plan checks the
current addresses on each run. For partially overlapping views it takes a
snapshot before writing the output. Exact in-place and disjoint views need
no snapshot. The typed plan reports capture as unqualified on Hygon.
`tests/test_relu_overlap.cc` checks the snapshot decision without a device.

Select `hygon/dtk/reshape_and_cache_flash` and pass
`INFINIOPS_HYGON_KV_WRITE_PINNED_OPS` for the standalone typed KV cache
write. It reuses the frozen device kernel and keeps the layout metadata in
the Plan. Slot values stay live on every submission. The legacy recipe
preserves slot 0 and the original auto-mode behavior. Device capture stays
unqualified on Hygon. The host geometry test simulates the pinned kernel
with pitched pages and live slot values. On an admitted device, the pilot's
`--check-cache-write` mode checks both APIs, current-device admission and
rebinding the prepared Plan on another stream.

Select `hygon/dtk/convolution` with `INFINIOPS_HYGON_CONVOLUTION_PINNED_OPS`
for standalone typed grouped convolution. It shares shape, stride and
axis-attribute packing with NVIDIA while submitting the frozen DTK kernel.
The Plan owns the metadata it uploads during preparation. Slot 0 keeps the
original legacy invocation. The modern contract covers non-transposed
spatial cross-correlation. Use `--check-convolution` to compare both APIs
on an admitted DCU. The host fixture checks the packed metadata and
simulates the fixed FP32 kernel for a strided grouped case.

Select `hygon/dtk/topk_softmax` and pass
`INFINIOPS_HYGON_TOPK_SOFTMAX_PINNED_OPS` for the standalone MoE routing
provider. The Plan submits the frozen kernel with the typed renormalization,
softcap and minimum-sum attributes. The legacy slot retains the original
overload. The host test checks the index limits, rebound addresses, and
rejection of changed prepared attributes. Run `--check-topk-softmax` for
the configured numerical test on an admitted DCU.

Enable `INFINIOPS_HYGON_STATIC_ATTENTION=ON` together with the LM primitives
to add the scalar Fill, Triu and Tril routes used by multi-token static
prefill. This opt-in profile selects the independent modern mask provider
and the legacy mask adapter. By default the adapter uses the pinned native
implementation. `INFINIOPS_HYGON_SHARED_TRIANGULAR=ON` selects the shared
device source for the legacy adapter. Explicit selection of
`hygon/dtk/triangular` uses the same modern package in either profile.
Capture remains unqualified on Hygon.

The same package can build a modern-only SDK with
`INFINIOPS_ENABLE_LEGACY=OFF` and `INFINIOPS_ENABLE_BUILTIN_CPU=OFF`.
It uses the matching DTK InfiniRT and compiler and does not require pinned Ops
input. It shares the mask metadata and device kernel with MACA. DTK owns its
stream, launch and error query. Set `HYGON_TRIANGULAR_SHARED_ROOT` when packaging
the private headers outside this checkout.

For both installed SDKs, configure the pilot consumer with
`PILOT_OLD_REFERENCE=OFF` and `PILOT_SHARED_TRIANGULAR_CASES=ON`. Include the
repository's `verification/triangular_common` directory and the shared movement
suites in the test inputs. On the admitted device, `--check-static-attention`
runs the same six public mask cases as the [MACA consumer](../platform_metax_triangular/README.md).
They cover the legacy query, immediate and prepared calls, the typed Plan,
address rebinding, and preservation of inputs and padding. The causal mask
scenario also exercises Fill followed by in-place Triu.

Run `hygon_pilot --check-native-routes` with the LM primitives enabled and static
attention disabled. It checks all 17 native legacy slots and typed providers,
and verifies that the linked Attention and experimental mask routes are
unavailable. With static attention enabled, use `--check-extended-routes` to
check the same native routes plus the three mask providers. Both checks run
before device initialization. Run `hygon_pilot --check-static-attention` on the
admitted device to exercise the FP32 causal-mask operations through both APIs.
The test checks in-place writes, negative infinity, diagonal offsets and
padding guards. On DTK 26.04, the shared-mask build passed the installed
consumer test and ran the unmodified InfiniLM with P17 and P124 prompts.
The P17 Graph request used the eager fallback. [Device results](../../verification/evidence/contract-progress-20261117/hygon-target-jammy-shared-static-opt-in-device-20261127.json)

For the cumulative native and mask recipe with all three ATen alternates and
both linked Attention providers enabled, run `hygon_pilot --check-combined-routes`.
It reports legacy indices, legacy defaults, typed IDs and the five affected
typed defaults from the installed SDK. The probe uses metadata and host-side
Plans. Native GEMM qualification queries the current device ordinal. The probe
requires no device buffers or kernel execution. Device Graph and numerical
execution have separate acceptance tests.

The inventory matching logic can be tested on a C++17 host with
`cmake -S examples/platform_hygon_pilot -B build/routes -DPILOT_ROUTE_FIXTURE_ONLY=ON`,
followed by `cmake --build build/routes` and `ctest --test-dir build/routes`.
This test uses synthetic slot and provider lists.

### Standalone GEMM resource diagnostic

Build `tests/gemm_dtk_probe.cc` with the same fixed InfiniOps source,
InfiniRT prefix and DTK used by the pilot. Set `FIXED_OPS_SRC` and
`INFINIRT_PREFIX` to those inputs. From this package directory, set
`RUN_DIR` to an existing isolated output directory.

```sh
DTK_CUDA=${DTK_CUDA:-/opt/dtk/cuda/cuda}
"$DTK_CUDA/bin/nvcc" -x cu -arch=gfx936 -std=c++17 -O3 \
    -DWITH_HYGON=1 -D_GLIBCXX_USE_CXX11_ABI=0 \
    -I"$FIXED_OPS_SRC/src" -I"$INFINIRT_PREFIX/include" \
    tests/gemm_dtk_probe.cc -L"$INFINIRT_PREFIX/lib" -linfinirt \
    -L"$DTK_CUDA/lib64" -lcublas -lcudart -o "$RUN_DIR/hygon_gemm_dtk_probe"
```

Use the matching DTK and InfiniRT loader paths. Run
`"$RUN_DIR/hygon_gemm_dtk_probe" --mapping-only` for the host-only storage and
compute-type checks. The two-device run takes two distinct visible indices
selected for the task. It observes the original thread-local handle before
and after a device switch. It then creates separate handles on each device,
checks wrong-current-device rejection before submission, and verifies
two-stream event ordering and exact FP32, FP16 and BF16 results. The FP32
input has a low mantissa bit that distinguishes the expected result from
TF32-style rounding for this shape. The diagnostic links the fixed native
headers and RT and never registers an Ops provider. Only run it on two
admitted idle cards.

For two contexts on **one physical DCU**, use
[`probe_dtk_gemm_context.py`](../../verification/tools/probe_dtk_gemm_context.py).
Its `--libraries-lock` JSON maps `driver`, `runtime` and `blas` to each fixed
DTK library's absolute `path` and `sha256`. Run once with only the lock to
inventory symbols, their defining ELF files and the mapped libraries. The
standalone probe exposes its hash-verified DTK runtime to the BLAS loader
because the fixed DTK cuBLAS sends runtime calls to the process link scope.
When a fixed DTK library re-exports a tested symbol from a separate ELF, add that
symbol under the role's `symbol_providers` with the defining file's absolute
`path` and `sha256`. Device execution requires the observed symbol providers
to match the lock. On an admitted idle DCU, add
`--ordinal INDEX --pci-bdf DOMAIN:BUS:SLOT.FUNCTION`. The probe compares the
retained primary context with a second native context on that device. It
checks the runtime-created stream owner and BLAS binding in each, then
releases resources under their respective owners. Numerical execution and
Graph capture are covered by separate probes.

`hygon_pilot --check-activations` uses the same FP32 input and independent
references for legacy and typed Gelu, Relu, Sigmoid and Silu. It checks both
GELU modes, output padding and input preservation. For legacy ReLU it also
reuses a plan prepared with a reverse input view. The same plan executes
on disjoint buffers first, then on partially overlapping buffers through
another stream, with exact output and guard checks.

`hygon_pilot --check-modern-add` checks broadcast and output padding with
the typed plan and legacy slot 0. It reuses a legacy object prepared with
alpha 2, then changes both inputs, the output and the stream. The short
call uses alpha 1 and the full call uses alpha −2.

`hygon_pilot --check-topk-softmax` exercises the typed plan with nonzero
`softcap` and `min_sum`, selection bias, and padding. Both routes use the
same DTK submission function and frozen reduction kernel. Legacy slot 0
rejects the nonzero configuration. A legacy prepared object is run again
with new logits, bias, padding and three output addresses, and checks the
expert indices and renormalized weights. The typed view passes both
attributes into the launcher and retains the contiguous provider domain.

`hygon_pilot --check-convolution` checks grouped one-dimensional
cross-correlation with bias, dilation and output guards through both APIs.
It then rebinds two legacy plans to new inputs, weights, bias, output and
stream. One plan was prepared without a bias and the other with a strided bias.
Both use the prepared convolution parameters. The typed provider checks the
current device and its launch limits.

`hygon_pilot --check-cache-write` compares legacy and typed paged KV writes
with the same locked kernel. It checks empty and negative slots, untouched
cache values, padding, and a new slot mapping and cache address on a second
stream. The typed route validates the owning device and retains the original
capture declaration.

`hygon_pilot --check-rotary` checks both interfaces of the candidate SDK against
exact inverse NeoX results. It changes positions, query, key and cache storage
after preparation, checks padding and original buffers, and verifies that the
old object continues using the prepared rotation parameters. A second old
invocation omits the live key.

The old/new consumer shares the public RMS data and independent reference
component. It tests installed global Call/CanMake/Make, full-to-short prepared
execution, modern functional/prepare, and explicit unsupported-domain queries.
Device 7 must resolve to PCI BDF 0000:f5:00.0 before initialization. The driver
checks two idle samples and uses only that card, with nice 10 and build jobs 2.

Explicit RMS Graph captures check poison before replay, a nonempty graph and
two real replays. This experiment does not promote the unchanged legacy Graph
declaration. It does not qualify mixed libraries, concurrent streams, dynamic
states, all dtypes/shapes, full InfiniLM, or production performance.
