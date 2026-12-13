# Public test runner source packages

Include `testing/InfiniOpsTesting.cmake` after the SDK target exists, then use
`infiniops_add_test_runner(name RUNNERS cpu CONTRACTS ... SUITES ...)`.
The same function is used in-tree and by `examples/external_test_runner`.
Test adapters are separate targets and never enter the production DSO.

An installed SDK exports `InfiniOps_TESTING_MODULE`. Call
`infiniops_attach_provider(TARGET check_add SOURCE add_reverse.cc)` after
creating a runner target named `check_add` to test only that assembly. Its
`local_default` records contain the actual selected provider. Explicit
`--provider` requests never switch to a host implementation. Leave the
runner unattached to exercise the product's global functional default.

For integer tensors in `tensor_cases`, use `"storage": "integer"` and JSON
integer literals. Signed and unsigned 8/16/32/64-bit data support literal
arrays and compact fill/update fixtures. Values and goldens must fit the
declared dtype. Comparison is exact, including values above 2^53.

A package registers ID, canonical DEVICE, HEADER, FACTORY, TARGET and FORMATS
with `infiniops_register_test_runner`. Its factory returns a `testing::Session`
for the selected device index. The adapter selects the actual device, owns a
real stream, allocates storage, submits copies on that stream and synchronizes.
NVIDIA, MACA and DTK must be separate toolkit builds of any CUDA-style adapter;
Ascend and Cambricon require their own package adapters. No adapter is inferred
from a provider's source path. Only explicitly selected runner targets link.

The default CLI device is CPU. `--nvidia` selects only NVIDIA. `--device`,
`--device-index`, `--provider` and `--case contract-key/case-name` select the
execution precisely; explicit providers never fall back. Standard flat and
tensor_cases data project onto the original TensorCase storage and independent
goldens. External-driver cases retain an unsupported descriptor until an
explicit adapter supplies their semantics. Unsupported formats, missing runner,
runtime/device failures, missing provider and domain rejection cannot report
PASS. Zero executed cases fail. Full runs containing unsupported cases report
INCOMPLETE. The existing Registry and Plan remain the only dispatch mechanism.

Session retains allocations and workspace leases until synchronization, also
on exceptions. If completion itself fails, termination avoids freeing host
staging still in use by asynchronous copies. Adapters must not throw from their
destructors and must clean up stream resources after completion.

Custom/external formats can supply `CASE_ADAPTER my_case_adapter SOURCES ...`.
The named function receives `std::vector<testing::SuiteCase>&` after public
records are generated; it can bind the explicitly recognized case IDs to its
own calling/checking adapter and preserve their format. Selected runner
FORMATS must also declare that format. A missing callback remains unsupported.

Native adapters use `infiniops_add_native_test_runner(ID ascend DEVICE ascend
RUNTIME_TARGET vendor_acl)` or the equivalent `cambricon` package. The runtime
interface target supplies vendor headers and libraries. CUDA-style packages use
`infiniops_add_cuda_style_test_runner` with ID, DEVICE and
RUNTIME_TARGET; one executable cannot mix CUDA/MACA/DTK. All own a nondefault
submission stream/queue and restore prior device/context at teardown. Native
pageable-fixture H2D/D2H copies complete synchronously; these are correctness
runners, not asynchronous throughput benchmarks.

Each successful invocation emits JSON with the actual Plan provider, case hash,
device/index and the post-build SHA256 of the exact linked SDK file. Direct
source-only mechanism tests without a linked SDK manifest report `sdk: null`.
Missing runtimes and other rejection diagnostics never emit an overall PASS.
`--device` uses canonical names or catalog aliases and selects the portable
runner independently of the legacy grouping; the no-argument and `--nvidia`
forms retain their original CPU/NVIDIA case groups.

Without `--provider`, each case retains its original coverage: query each
registered device-qualified provider with `can_prepare`, report rejected ones
as `not_qualified`, run every qualified provider, and then run the functional
entry with the fixed default. `--provider` selects only that implementation;
its rejection is a failure, never a fallback. Reports distinguish `provider`
from `functional_default`. Functional default reports `provider: policy_default`, because the public
functional entry owns that one preparation. No second Plan is prepared for
reporting. Explicit provider reports carry the actual prepared provider ID.

`build_expected_sdk` is the post-build linked artifact fingerprint, not a claim
about the mapped runtime library. These source runners emit DEVELOPMENT_PASS
and `qualification: development`, `runtime_identity: unverified`. Release
qualification must additionally bind actual mapped-DSO identity evidence from
the delivery verifier; a missing fingerprint or map receipt cannot certify a
release.

The manifest distinguishes the full case catalog from the required selection
and lists every selected ID/hash. Legacy external-driver records are cataloged
but not required by the compatibility default, matching the original generic
runner coverage. An explicit `--case` (repeatable) selects such a record and
fails unless its adapter is available. `REQUIRED_CASES id...` in the CMake
function freezes a representative run selection; unknown required IDs fail.
No result for that selection certifies unselected catalog cases.

A package may declare `HOST_BOOTSTRAP /absolute/package_bootstrap.py` in runner
registration (or the CUDA-style/native package helper). Consumers can override
it on `infiniops_add_test_runner`. This builds a shared plugin exporting the C
entry `infiniops_test_runner_main(int, char**)`; without the option the original
standalone executable remains the default. The function exports
`<target>_COMMAND` to the caller: Python, package bootstrap, plugin path, followed
by the unchanged CLI. CTest must use `COMMAND ${<target>_COMMAND} ...`.
The bootstrap owns its frozen host initialization order, calls the C entry via
ctypes, and permits normal Python/plugin destructors. It must neither terminate
with `_exit` nor replace provider computation with host-framework fallback.
See `examples/external_test_runner/host_bootstrap.py` for the minimal ABI caller.

The CUDA-style helper derives the runtime enum from the device catalog. Optional `DEVICE_ENUM` is checked for consistency. Custom runner packages may declare an exclusive `RUNTIME_GROUP`; selecting two packages in the same group is rejected during configuration. CUDA-style packages use the shared `cuda_style_runtime` group.
