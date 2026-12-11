# Cambricon native source package

This is a bounded source-SDK integration example, not a complete Cambricon replacement SDK or a model/performance qualification.

The host enables `INFINIOPS_ENABLE_LM_COMPAT=ON` and keeps NVIDIA disabled. The LM package supplies the public contracts. The canonical [compatibility source package](../../legacy/providers/cambricon) owns the legacy adapters and their recipe. `INFINIOPS_PACKAGE_PATHS` accepts the original example directory through `provider-package.alias`, the canonical directory, or both. Each provider uses `INFINIOPS_REGISTER_PROVIDER_SET` to register its views in the host Registry. Imported BANG kernels use unchanged, hash-locked source. The compatibility package also compiles the shared [BANG activation kernels](../../providers/cambricon/bang/activations). The resulting SDK links the installed InfiniRT and the vendor runtime.

When staging the source tree for a build, preserve the relative path from the example alias to `legacy/providers/cambricon`, or configure with the canonical package path.

The compatibility package's `prepare_source.py` verifies its native header closure against the supplied stack lock. The original `operator.h`, `config.h`, `handle.h`, and public base declarations are supplied by the compatibility SDK. The legacy slot remains 0, and the fixed class's `capture_safe=false` remains false. Full-prepared short execution retains the original constructor epsilon.

`INFINIOPS_PLATFORM_PACKAGES=cambricon/cnnl/gemm` selects the independent typed GEMM provider.
It shares CNNL descriptor preparation and submission with the two old overloads under
`legacy/providers/cambricon/`. `CAMBRICON_PILOT_CACHE_GEMM_WORKSPACE=ON` retains a successful
legacy preparation query. A failed preparation query preserves the original retry path.
The option defaults to `OFF` and applies only to the compatibility source file. The typed
provider caches its preparation result and uses caller-supplied workspace.

The [installed GEMM workspace consumer](../../verification/cambricon_common/gemm_workspace_reuse.cc) exercises the legacy and typed interfaces against each SDK. Its five shapes cover zero and nonzero workspace, caller-owned workspace, input and output rebinding, stream changes, and the original capture eligibility.

The compatibility recipe checks its declared native source closure and
compiles the pinned BANG kernels. Argmax has its own
[BANG provider package](../../providers/cambricon/bang/argmax). The pilot selects
this package and adds the legacy slot from `legacy/providers/cambricon/`.
Both entries share support checks and the same frozen BANG launch. Slot 0
accepts nonempty contiguous FP32 input and a scalar I64 output with no axis,
`keepdim=false`, zero workspace and `capture_safe=false`. The
[installed SDK consumer](../../verification/cambricon_argmax) exercises legacy
`Call`, prepared rebinding and the typed `Plan`. Configure the consumer with
`TEST_MODERN_ONLY=ON` to run it against the independently installed modern SDK.

Softmax also keeps legacy slot 0. Its source closure shares the frozen CNNL utilities, and the package links CNNL when those headers are selected. The typed view accepts FP16, BF16 and FP32 with disjoint input and output storage and the supported CNNL descriptor layout. The legacy entry retains the original dtype argument, exact-alias behavior and workspace protocol. The [CNNL unary consumer](../../verification/cambricon_cnnl_unary) runs the common fixtures against independently installed SDKs and checks raw outputs, workspace, capture metadata, and prepared address rebinding on two queues.

Copy uses the same CNNL package configuration. It retains legacy slot 0 and the original broadcasting and workspace protocol. The typed view treats an identical input and output view as a no-op at execution, including when a plan was prepared with distinct addresses. The same CNNL unary consumer runs Copy with `TEST_COPY_API=ON` and reads the shared Copy suite. The recorded device comparison includes FP16, BF16, FP32, I32 and I64, pitched output and the identical-view case.

Add and Mul each use a fixed BANG kernel and keep legacy slot 0. Add also keeps both the explicit-alpha and default-alpha legacy overloads. The typed Add v2 view rejects I64, and the typed Mul view rejects I64 and U64. Fixed SDK comparisons found signed I64 outputs that differ from the mathematical oracle, so the legacy fixtures record their exact raw words. The [BANG binary consumer](../../verification/cambricon_bang_binary) and the CNNL unary consumer share the [device helpers and fixture runner](../../verification/cambricon_common).

Select `cambricon/bang/add` in `INFINIOPS_PLATFORM_PACKAGES` and set
`INFINIOPS_CAMBRICON_ADD_PINNED_OPS` to build Add v2 with only the public SDK.
The legacy adapter supplies the original workspace fallback and both slot 0
overloads. Build the installed SDK binary consumer with `TEST_MODERN_ONLY=ON`
to run the same Add suite without the legacy headers.

The independent Mul package uses `cambricon/bang/mul` and
`INFINIOPS_CAMBRICON_MUL_PINNED_OPS`. Add and Mul share the modern broadcast
geometry. The Mul legacy adapter owns its original workspace allocation and
uses the same frozen launch as the modern provider. The shared Mul suite also
exercises empty output, contiguous tensors, and the unsigned dtype boundary.

Fill keeps both legacy scalar overloads at slot 0. `Fill` binds a host scalar at preparation. `FillFromTensor` reads the device scalar at execution so a prepared plan can be rebound to a different scalar. Embedding keeps the three legacy overloads and the fixed CNNL contiguous and BANG strided paths. The typed view qualifies signed indices and preserves the original `max_norm` table updates. The [tensor consumer](../../verification/cambricon_tensor) runs both operators from installed shared suites and checks output and weight bits, workspace, capture metadata, and prepared address rebinding.

RotaryEmbedding reuses the same consumer and the installed shared RoPE suite. The typed view accepts padded batch, token, head and cache row strides. The fixed kernel requires contiguous position coordinates and unit coordinate strides within a head or cache row. Slot 0 keeps zero workspace and `capture_safe=false`. On MLU590-M9D, the consumer verifies both rotary conventions, optional key mutation, inverse rotation, mixed query/cache dtypes and new position values on the second execution of a prepared plan.

Select `cambricon/bang/rotary_embedding` in `INFINIOPS_PLATFORM_PACKAGES` and
set `INFINIOPS_CAMBRICON_ROTARY_PINNED_OPS` for the standalone modern SDK.
Use `TEST_MODERN_ROTARY_ONLY=ON` to reuse the tensor consumer without the
legacy API. The dual-interface recipe adds the slot 0 adapter from
`legacy/providers/cambricon/`.

GEMM keeps both legacy overloads and the fixed CNNL slot 0. The typed view uses physical strides for transposed storage and rejects semantic transpose flags and `FullFp32`. Fused SiLU keeps the original slot 0 and workspace behavior for legacy consumers. Its typed view uses a package-owned BANG kernel with FP32 intermediate arithmetic and rounds FP16 and BF16 on the final store. The shared consumer separately checks the frozen legacy outputs and the modern mathematical oracle, including an input whose intermediate product would overflow if multiplication came before SiLU.

Triu and Tril share the frozen BANG launcher. The installed SDK checks reproduce the original slot 0 domain of contiguous FP32 input and output, including exact aliasing. The consumer also checks partial-alias, strided-output and FP16 rejection, bitwise retention of negative zero and NaN, and the full signed 64-bit diagonal range.

Select `cambricon/bang/triangular` and supply
`INFINIOPS_CAMBRICON_TRIANGULAR_PINNED_OPS` for the standalone SDK.
The existing tensor consumer reuses both public suites with
`TEST_MODERN_TRIANGULAR_ONLY=ON`. The dual-interface recipe adds the
slot 0 adapters from `legacy/providers/cambricon/`.

Select `cambricon/bang/fused_add_rms_norm` in `INFINIOPS_PLATFORM_PACKAGES`
and set `INFINIOPS_CAMBRICON_FUSED_RMS_PINNED_OPS` to the locked source root
to build the typed provider independently. The dual-interface recipe adds
the legacy slot 0 adapter. Both entries share the frozen BANG submission.
The typed entry checks uniform row strides and a contiguous optional weight.
The [SDK consumer](../../verification/cambricon_common/fused_rms_conformance.cc)
uses the [shared suite](../../suites/normalization/fused_add_rms_norm.json)
through [verify.py](../../verification/cambricon_common/verify.py).
Build the consumer with `TEST_MODERN_ONLY` when linking the modern-only SDK.
The runner checks both updated tensors, unchanged weights, padding, zero
workspace, and prepared address and stream rebinding in FP32, FP16 and BF16.

ReshapeAndCacheFlash keeps native slot 0 and the original `auto` storage mode. The shared suites cover live slot updates, skipped negative slots, zero work and padded caches. Build the separate CNRT diagnostic with `TEST_NATIVE_KV_GRAPH=ON` to check the prepared CNNL Copy and BANG KV kernel in the same native device graph. It checks unchanged outputs during capture and two replays with different contents at the original input addresses. The default capture metadata remains the value reported by the frozen SDK.

GELU, ReLU, Sigmoid, SiLU and TopKTopPSamplingFromLogits use the existing contracts and keep slot 0 for the native compatibility recipe. The modern activation views use BANG for the supported strided layouts and preserve the full signed I64 ReLU values, including on overlapping views. The shared consumer checks the old output bits separately from the modern mathematical oracle. For sampling, it checks deterministic filtering order and replaces the seed and offset independently after preparation. The same installed candidate passed all 53 legacy route queries for the fixed CPU/Cambricon native recipe. InfiniLM wheels built with the original scripts reproduced all five greedy and all five non-greedy tokens and their logits hashes. [Device and model evidence](../../verification/evidence/contract-progress-20261117/cambricon-native-end-20261121.json)

The Cambricon release recipe includes the fixed CPU sampling slot through
`legacy/providers/cpu/sampling` in the InfiniOps source tree. It compiles as a separate C++ provider without
BANG or CNNL dependencies. The typed CPU view supports deterministic
top-k-first sampling without row selection. Device requests use the Cambricon
provider.

Select `cambricon/bang/rms_norm` and set `INFINIOPS_CAMBRICON_RMS_PINNED_OPS`
to the locked source root to build the typed RMSNorm provider independently.
The verified typed domain covers FP32 input, weight and output, nonempty rank
2 or 3, normalized width up to 2048, up to 65536 elements, and bounded
strides. The public contract validates shape, layout, storage, aliasing and
epsilon. The legacy adapter retains the fixed native query and execution
protocol across its original dtype and shape domain.

Configure against a verified fixed Ops source and a single shared, installed InfiniRT artifact:

```sh
env NEUWARE_HOME=/usr/local/neuware PYTHONDONTWRITEBYTECODE=1 \
  cmake -S "$COMMON_SOURCE" -B "$NEW_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_CXX_FLAGS=-D_GLIBCXX_USE_CXX11_ABI=0 \
  -DCMAKE_PREFIX_PATH="$SHARED_RT_PREFIX" \
  -DCMAKE_INSTALL_PREFIX="$NEW_PREFIX" \
  -DINFINIOPS_ENABLE_LM_COMPAT=ON -DINFINIOPS_ENABLE_NVIDIA=OFF \
  -DINFINIOPS_PACKAGE_PATHS="$PILOT_PACKAGE" \
  -DCAMBRICON_PILOT_FIXED_OPS="$FIXED_OPS_SOURCE" \
  -DCAMBRICON_PILOT_RT_PREFIX="$SHARED_RT_PREFIX"
cmake --build "$NEW_BUILD" --parallel 2
cmake --install "$NEW_BUILD"
```

The consumer uses `find_package(InfiniOps)` and public APIs. Supply `PILOT_PUBLIC_SUITE_INCLUDE` only as a directory containing the shared testing header; pointing it at a different SDK's full include tree can shadow installed public headers. The fixed old SDK needs `PILOT_OLD_SDK=ON`. The new build creates a legacy-global consumer and a modern explicit-provider consumer from the same source. The new installed SDK exports its ABI setting to consumers.

Run the RMSNorm consumer with the expected PCI BDF and a fresh output path.
Before allocating memory it checks that one logical device is visible and
that its PCI identity matches the given BDF. The recorded original run used
`0000:f1:00.0`. The later independent package run used `0000:ec:00.0`.

Observed result: all three consumers passed 11 shared float32 fixtures with two executions each, including full-prepared short execution, separate streams/workspace, address rebinding, 2D/3D, row padding/transposition, exact input alias, epsilon zero and widths through 2048. The modern consumer also rejected missing workspace. All three raw outputs were byte-identical, 37,896 bytes each. The 66 numerical checks are operator fixtures, not LM requests. Caller-buffer destruction, all mixed dtypes, arbitrary shapes, hardware Graph capture, model execution and performance are not qualified by this run.

Evidence and preserved failures: `verification/evidence/domestic-cambricon-pilot-r1`. The 402 common source files stayed byte-identical, but configuration created one Python cache file; the evidence does not claim zero source-tree writes. Future drivers should set `PYTHONDONTWRITEBYTECODE=1` before CMake launches Python tools.
