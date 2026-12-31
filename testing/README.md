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

Use `--require-explicit-stream` on device runs to fail if the session
returns a null stream. The run manifest reports `explicit_stream`.
The flag checks the session binding. Test stream ordering separately with
dependent work before and after the call, including prepared execution.
The flag cannot be combined with `--check-contracts` or `--list-providers`.
The metadata check counts authored rejections in `negative`. It also tests
foreign device bindings for positive cases without counting them as authored
rejections. It does not execute device code.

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

Use `--list-providers` to inspect the access policy for the assembled product.
A primary default is `public`, a domain default is `restricted`, IDs without a
default are `explicit_only`, and absence of registrations is `unsupported`.
The default can still reject a particular input. A mandatory public fixture
needs a separate successful default check, even when a named provider passes.
For a release run, add `--require-public` to also fail selected mandatory
fixtures that lack a default. The manifest marks these checks with
`public_required`. The summary counts public successes and expected contract
rejections in `public_invocations`.

`--dtype-coverage` probes named providers only. `--public-dtype-probes`
enables those probes and separately checks the public path when installed.
Automatic probes can be outside the supported domain. An explicit `--case`
keeps the selected fixture mandatory. Public checks require the global
registry and cannot be combined with a pinned `--provider`.

Run coverage and comparative benchmarks separately. Keep the full
`--require-public --public-dtype-probes` sweep for release qualification.
When comparing against a runner with named-only dtype probes, use
`--dtype-coverage` on both sides for the timing pass. Extra public calls can
change the timings of later kernels even with the same SDK and client.
Keep the SDK, client and case fingerprints with each measurement, alternate
version order on the same idle device, and compare only matching successful
entries. Recheck repeatable outliers with `--case` and, for a named entry,
`--provider` in a separate process. Preserve both sets of measurements.

A `not_qualified` observation contains the entry, phase, reason code,
fixture kind and the rejected tensor metadata. Source providers can emit
`domain.<category>: <detail>` for precise classification. Otherwise the
runner preserves the original reason and reports `provider_domain` or
`default_domain`. No tensor data or raw address is recorded.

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

## Fixture generation and product builds

By default the SDK validates selected public suites and installs ordinary
JSON cases in `share/InfiniOps/suites`. The source tree stores larger spatial,
state-pool and Marlin fixtures as compact recipes in the same per-contract
locations. Use `generate_suites.read_suite(path)` to load source fixtures.
Only built-in recipes can request a generator from `suites/generators/`.
The generator runs once per selected family per Python process. Every selected
fixture must match its SHA256 over the original UTF-8, two-space-indented JSON
and trailing LF. Use `generate_suites.read_suite(path)` from `tools/` to inspect the expanded fixture. Installed and external test
cases require no generators.

For a product build without test data use a clean install prefix and configure
with `-DBUILD_TESTING=OFF -DINFINIOPS_ENABLE_SUITES=OFF`. This source package
may omit the `suites/` directory. It still generates and installs the public
contract catalog. Enabling tests requires the shared suites.

## Required cases by device

Set `INFINIOPS_REQUIRED_TEST_SUITES` to semicolon-separated pairs of the form
`device=contract/path`. An assignment replaces the original grouping for that
contract. To require both CPU and NVIDIA use
`cpu=linear_algebra/gemm;nvidia=linear_algebra/gemm`. Other contracts retain
their original groups. An unavailable required runner fails configuration.
An installed product-only SDK exposes `InfiniOps_ENABLE_SUITES=OFF` and an
empty `InfiniOps_SUITE_DIR`.
