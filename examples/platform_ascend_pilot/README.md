# Ascend source-package pilot

The Ascend compatibility package in `legacy/providers/ascend/locked_native`
registers Ascend operations at legacy slot 0 through the host Registry.
The historical package path in this directory forwards to that package.
The host enables LM compatibility and disables NVIDIA. Read-only cached
attention, Cast, Cat, Argmax, RMSNorm, Embedding,
Fill, GEMM, Mul, Softmax, Triu, Tril, FusedAddRmsNorm and SiluAndMul also expose
typed interfaces through the public contracts installed by the SDK. The
CANN 8.2 profile can also add RotaryEmbedding and the paged KV writer.
The stage-two validation builder selects the compatibility package in the
staged host source tree and accepts the original standalone package in archived
validation inputs.

The compatibility package importer checks every file in its `native-inputs.json` against the original
InfiniOps commit `1ca4777610d77e9063fffdb975ab35da8466104d` before making the
headers available in the build directory. The pinned manifest also supplies
CMake's input dependencies. An implementation from the pinned source adds its
provider file and one manifest entry.

Modern entry points require an explicit Ascend stream. Most of this pilot
uses contiguous float32 data. Cast qualifies float16/float32 conversions.
The modern cached attention route qualifies float16 dense, read-only
single-token decode. RMSNorm requires nonempty rank-two input. GEMM uses the
default precision and transpose settings on rank-two matrices. Embedding
supports signed indices for gather. Mul supports broadcast inputs and disjoint
output. Argmax supports flattened, nonempty one-dimensional logits and a scalar
I64 result. Softmax supports disjoint contiguous input and output. Legacy access
keeps the original slot and native support behavior, including Argmax automatic
selection.

Configure the host with these inputs.

```text
INFINIOPS_ENABLE_LM_COMPAT=ON
INFINIOPS_ENABLE_NVIDIA=OFF
INFINIOPS_PACKAGE_PATHS=<InfiniOps source>/legacy/providers/ascend/locked_native
ASCEND_PILOT_FIXED_OPS_SOURCE=<verified original InfiniOps source>
ASCEND_PILOT_CANN=<explicit matching CANN toolkit directory>
InfiniRT_DIR=<the single fixed Ascend-enabled RT prefix>/lib/cmake/InfiniRT
```

The pilot's legacy Fill overloads keep the original slot 0. On an Ascend RT
build the pilot also selects the separate typed Fill package. For a build with
only the modern interfaces, select `providers/ascend/aclnn/fill` in
`INFINIOPS_PACKAGE_PATHS` and disable legacy and built-in CPU. The package
declares both Fill contracts.
Set `INFINIOPS_ASCEND_FILL_PINNED_OPS` and `INFINIOPS_ASCEND_FILL_CANN` to the
fixed source and matching toolkit. The package verifies its private source
closure before building. The installed `fill_consumer` exercises the same
typed contracts on either product and can also check the legacy slot.

To include typed Cast and Mul in a standalone build, add
`providers/ascend/aclnn/pointwise` to `INFINIOPS_PACKAGE_PATHS` and
`conversion/cast;arithmetic/mul` to `INFINIOPS_PUBLIC_CONTRACTS`. Set
`INFINIOPS_ASCEND_POINTWISE_PINNED_OPS` and `INFINIOPS_ASCEND_POINTWISE_CANN`
to the same fixed helper snapshot and CANN runtime as Fill. Both packages
use `providers/ascend/aclnn/common` for the pinned headers and runtime checks.
Enable `INFINIOPS_TEST_ASCEND_POINTWISE` when building the installed fixture
to test FP16/FP32 conversion, FP32 broadcast multiplication and plan rebinding.
When both fixture options are enabled, run `ascend_fill <device>` and then
`ascend_fill <device> prepared-pointwise` as separate processes. The second
checks legacy prepared Cast and Mul with fresh input and output addresses.
In the fixed CANN 8.2 environment, the combined fixture hit an ACLNN cache
crash with both the prior and current SDKs. Both modes pass separately.

The standalone Embedding package uses `providers/ascend/aclnn/embedding` and
`indexing/embedding`. Set `INFINIOPS_ASCEND_EMBEDDING_PINNED_OPS` and
`INFINIOPS_ASCEND_EMBEDDING_CANN` to the fixed source and toolkit. Configure
`verification/ascend_embedding` against the installed SDK. Run
`ascend_embedding <device> modern <fp32|fp16|bf16> <i32|i64>` in an admitted
device process. With `INFINIOPS_TEST_LEGACY_EMBEDDING=ON`, the same executable
can run the old prepared protocol and the `legacy renorm i32` test in
separate processes.

The standalone Cat package uses `providers/ascend/aclnn/cat` and
`movement/cat`. Configure it with `INFINIOPS_ASCEND_CAT_PINNED_OPS`
and `INFINIOPS_ASCEND_CAT_CANN`. Build `verification/ascend_cat` against
the installed SDK. Run `ascend_cat <device> modern <fp32|fp16|bf16>`.
The dual-interface fixture also supports `legacy-call` and `legacy-plan`
as separate processes. The device fixture shared with Embedding verifies
output bytes and confirms that the input buffers retain their values.

`ASCEND_PILOT_COALESCE_RMS_ROWS=ON` enables packed RMSNorm staging for
validation. The importer verifies the original header and records the generated
header hash. The provider uses one copy on the existing stream when the staged
rows are contiguous and the source and destination ranges are disjoint. Pitched
or overlapping views use the original row-wise path. The option defaults to
`OFF`. The ACLNN computation, staging buffers and provider route are the same.

The optional CANN 8.2 RoPE profile is selected by passing the full path of
`aclnn_rotary_position_embedding.h` from the verified CANN 8.5 declarations
as `ASCEND_PILOT_CANN82_ROPE_HEADER`. The importer verifies that header, the
CANN 8.2 runtime's `libopapi.so`, and the original kernel source. It adds the
size-one batch dimension to BSND descriptors in the build directory. The
header is a build input and execution uses the locked CANN 8.2 libraries.

Legacy RoPE uses its original cache snapshot and slot. The typed float32
64-wide RoPE plan reads the current cache on every run and completes before
returning, so temporary plans can safely release their expanded tables.
It reports `capture_safe=false`. Both views use the same on-device ACLNN
computation.

On 910B2C with the locked CANN 8.2 toolkit, set
`ASCEND_PILOT_CANN82_PAGED_KV=ON` to compile the original AscendC strided KV
kernel and aggregate its launcher into the SDK. The build checks the source
hash and uses the toolkit compiler in a dedicated build directory. This
profile adds `ReshapeAndCacheFlash` at legacy slot 0 and exposes the current
typed contract. It handles same-precision FP16, BF16, and FP32 cache writes,
unit-stride head coordinates and slot indices, and head widths through 1024.
Plans use zero caller workspace and report `capture_safe=false`.
The fixed Ascend InfiniLM build uses libstdc++ ABI 0. Configure the host SDK
compiler with `-D_GLIBCXX_USE_CXX11_ABI=0` for that build and verify that the
installed `infini/ops/abi_config.h` records the same value.

Set `ASCEND_PILOT_CANN82_VARLEN_BSH=ON` to include the CANN 8.2 variable-length
attention provider at slot 0. The package verifies the V3 declaration and
runtime library against the lock. The provider reads the live sequence
prefixes from the device on the supplied stream. Uniform batches with compact
token rows view the original storage. Ragged batches pack input rows and unpack
output rows on the device. Pitched Q or dense K/V uses ACLNN `InplaceCopy` once
per sequence or once for a uniform batch. Paged K/V uses the existing physical
page allocation.
The current recipe admits FP16 and BF16 heads aligned to 16 elements through
width 256, positive sequence lengths, 256-token pages, full attention, and causal attention with
an optional left window. The plan reports `capture_safe=false` and owns its
scratch through a provider-private, event-tracked device pool.

Both CANN 8.2 expansion options default to `OFF`. Keep them disabled to
reproduce the legacy static attention path in the locked CANN 8.2 reference
recipe. When enabled, the new providers also affect the unchanged InfiniLM
static backend: the dense Varlen route can qualify fused prefill, and adding
the KV writer can qualify fused decode. Use the expanded recipe for paged
validation and measure its static attention path separately.

The experimental `ASCEND_PILOT_CANN82_LEGACY_PAGED_ONLY` option requires both
extensions. Its legacy Varlen route requires an explicit block table. Its
legacy KV writer accepts contiguous 256-token cache pages, so the fixed LM's
strided static cache remains on the frozen static path. Modern contracts
retain access to dense attention and valid strided KV views. The flag is
disabled by default and has its own installed SDK and model acceptance.
Enable the same flag in the installed consumer, together with
`ASCEND_PILOT_MODERN`, `ASCEND_PILOT_PAGED_KV` and `ASCEND_PILOT_VARLEN_BSH`.
The existing cases then cover legacy paging with 256-token pages, typed
dense and strided execution, and rejection before output writes through the
legacy dense and strided entries. The typed KV writer checks start with a
fresh cache on the replay stream in both profiles. The prepared plan writes
two successive slot mappings to the rebound cache and checks the accumulated
values, padding, and unwritten slots.

The BSH extension synchronizes the caller's stream to read sequence lengths.
Scratch and its completion events are allocated in a provider-owned context
for the physical device. Each submission records an event after the last
output copy. A completed arena can serve another stream, and the next borrow
releases completed surplus arenas. Mask initialization belongs to the
allocation. If event recording fails, the provider attempts to drain that
stream and returns the recording error. A failed drain quarantines the arena.
The 17-family compatibility recipe retains its separate static path.
[Profile and resource audit](../../verification/evidence/contract-progress-20261117/ascend-provider-boundaries-20261122.json)

The locked CANN 8.2 runtime accepts `aclrtStreamQuery` and `aclrtStreamGetId`
for a stream owned by another context on the same device. The first BSH
device-to-host prefix copy rejects that stream with status 107003. The installed
consumer checks that the output and padding remain intact and that the same
plan executes after the owner context is restored. A standalone probe in
`diagnostics/bsh_stream_ownership.cc` also records stream address reuse. Treat
the raw address as a submission handle. Scratch reuse needs an explicit
owner and release protocol that accounts for stream and context lifetimes.

`diagnostics/bsh_workspace_retention.cc` measures the installed BSH plan on one
reused stream and on four newly created streams. The previous stream-keyed
implementation retained about 93.5 MiB after all four were destroyed.
Pass `--expect-reuse` with the event-tracked SDK to require that the fresh
streams and two sequential same-device submitter contexts reuse the warm
allocations. The fixture checks results and output guards on every call.
Use `--inject-record-error` to also fail one completion-event submission and
check the original error, the successful stream drain and subsequent reuse.
[Workspace retention evidence](../../verification/evidence/contract-progress-20261117/ascend-bsh-workspace-retention-20261123.json)

The standalone Add ownership probe in `diagnostics/` compiles against the
locked CANN 8.2 runtime. On an independently admitted 910B2C, one contiguous
float32 shape passed cleanup before a first launch, after completion and
with the stream completion event still pending. Both address bindings
matched their expected results. The device cases do not change the
17-family compatibility build or establish Graph eligibility.
[Add ownership evidence](../../verification/evidence/contract-progress-20261117/ascend-add-executor-ownership-20261122.json)

`consumer/` is an independent installed-SDK consumer. Its legacy mode uses the
same public source with the old and candidate libraries; `ASCEND_PILOT_MODERN`
adds strict API and rejection cases for the candidate. Set
`ASCEND_PILOT_MATH=ON` for the additional GEMM, Embedding, Fill and Mul cases
when consuming SDKs containing those routes. The consumer uses installed public
headers, real RT allocation, stream and copy APIs, independent host references,
poisoned outputs and recorded result bits. Set `ASCEND_PILOT_REDUCTIONS=ON` to
add Argmax and Softmax for both SDKs. These cases check the first index on ties,
the negative Softmax axis, and rebinding prepared objects.
`ASCEND_PILOT_LM_PRIMITIVES=ON` adds the triangular masks and fused operators.
The tests cover the original masking and normalization mutation semantics.
`ASCEND_PILOT_MODEL_ROUTES=ON` adds Cast, Cat, cached attention and RoPE, and
requires both SDKs to contain those routes. The modern RoPE case overwrites
the cache at the same address on a different execution stream.
`ASCEND_PILOT_PAGED_KV=ON` adds checks for cross-page writes, preservation of
padding and untouched storage, live slot updates, and cache rebinding.
`ASCEND_PILOT_VARLEN_BSH=ON` adds dense and paged attention, uniform and ragged
layouts, both legacy overloads, and typed plan rebinding. It verifies that
an invalid prefix leaves the output unchanged.

## Seventeen-family installed SDK comparison on 2026-11-21

The reference with the measured CANN 8.2 RoPE layout passed 28 cases and the
candidate passed 48 cases on the same 910B2C. All 4,487 values across 56 common
observations matched bitwise. The latest candidate also matched the reference's
five forward steps in each isolated FP32 eager, FP16 eager and FP32 Graph-enabled
Llama diagnostic. Both Graph-enabled runs reported `no_matching_plan` and
executed eagerly.
[Installed SDK and model diagnostic evidence](../../verification/evidence/contract-progress-20261117/ascend-17-family-model-candidate-20261121.json)

A later independent C++17 consumer matched all 371 public slot and selection
queries for these two artifacts. The initial 30-pair old-versus-old latency
calibration had insufficient resolution for Reset and Prefill. The expanded
calibration retains all original samples and passes the 1% gate with 120
pairs across 12 sessions. The locked 120-pair old/new comparison is running.
[Public-query evidence](../../verification/evidence/contract-progress-20261117/ascend-provider-boundaries-20261122.json) ·
[Calibration evidence](../../verification/evidence/contract-progress-20261117/ascend-17-family-calibration-20261122.json)

## Thirteen-family installed SDK comparison on 2026-11-21

The same idle 910B2C ran 24 old and 40 candidate cases using CANN 8.2.RC1.
All 3,705 values across 49 common observations matched bitwise. The new cases
cover disjoint and in-place masks, both outputs of the fused residual
normalization, optional weight and the packed SiLU gate.
[Installed SDK evidence](../../verification/evidence/contract-progress-20261117/ascend-lm-primitives-20261121.json)

## Nine-family installed SDK comparison on 2026-11-21

The old SDK passed 20 cases and the candidate passed 32 cases on the same idle
910B2C using CANN 8.2.RC1. All 2,885 values in 32 common observations matched
bitwise. The tested reductions used float32 and reported `capture_safe=false`.
[Installed SDK evidence](../../verification/evidence/contract-progress-20261117/ascend-reduction-providers-20261121.json)

## Installed SDK comparison on 2026-11-21

The seven-family recipe was built on CANN 8.2.RC1 with the matching 910B OPP
kernel package in an isolated environment. The original and candidate SDKs
passed 18 and 28 cases respectively on the same idle device. All 2,876 values
across 26 common observations matched bitwise. The modern cases exercised
GEMM, Embedding, Fill, and Mul with float32 data. The record is scoped to those
operator cases and their rejections.
[Build and execution evidence](../../verification/evidence/contract-progress-20261117/ascend-math-providers-20261121.json)

## Observed result on 2026-11-02

The fixed RT, the original three-operator reference SDK, the candidate host SDK
and both consumers compiled and installed on the Ascend 910B2C host. Execution
used physical device 15 after three idle process/utilization checks. All three
installed prefixes were unchanged after execution.

The original and candidate Copy `Call` and three executions of a prepared
instance passed their independent oracle; all 512 output float bits matched.
The inputs round-tripped correctly as well. Add and RMSNorm did **not** pass:
both libraries returned the same CANN errors before producing the result:

- Add workspace preparation: status `561103`, no Axpy/Add kernel binary.
- RMSNorm workspace preparation: status `361001`, missing
  `binary_info_config.json` / `opp_kernel` package.

The inspected CANN 8.2.RC1 OPP installation has no
`built-in/op_impl/ai_core/tbe/kernel` directory. The inspected user CANN roots
also lack it. No package was installed or replaced. The original implementation
does not check these ACLNN return statuses, so this failure must not be reported
as successful computation, a new-library regression, or an accepted fallback.
An extra process-local interposer in `diagnostics/` recorded status codes while
delegating every API call unchanged; it is not built into the provider package
and is not part of a qualifying run.

The plain run reports were old `4/14` and candidate `8/20`. These totals include
resource, identity and expected-rejection checks; they do not mean four/eight
operators executed successfully. Full Add/RMS validation is blocked until the
matching existing toolkit has its required kernel package available. Resume
with the same SDKs, inputs and oracle after the environment is supplied.

The modern RMS support query checks the declared argument/context domain; it
does not currently establish that CANN's OPP kernel binaries are available.
`can_prepare` can therefore accept this domain while execution fails. Provider
dependency qualification and explicit runtime error reporting remain required
work. Neither a successful support query nor the modern rejection cases count
as successful RMS computation here. The old native status-handling behavior was
preserved for this comparison.

Evidence is under `verification/.cache/domestic-ascend-r1`, particularly
`pilot-summary.json`, `snapshot-r1/files/`, and `opp-readonly-r2/`. The snapshot
retains failed runs and original logs. No performance, Graph, model, multi-card,
or complete dtype/layout qualification is claimed. Legacy `capture_safe=false`
remains unchanged; no RI graph or host-replay policy was changed. The fixed CCL
baseline still has no working HCCL backend in this migration.
