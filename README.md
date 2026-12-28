# InfiniOps next

For RT-owned tensors, see [stream binding, workspace and graph replay](docs/RT-EXECUTION.md).

## Operator development

Use the [operator guide](docs/ADDING-OPERATORS.md) to add a definition,
implementation and shared tensor suite. See [operator families](docs/OPERATOR-FAMILIES.md)
for related APIs and [online tuning](docs/EXPERIMENTAL-TUNING.md) for candidate
selection. Keep compatibility bindings in the optional `legacy/` tree.
See the [migration guide](docs/OPERATOR-MIGRATIONS.md) for renamed contracts,
argument changes and stream ownership.

For the optional [ATen operator package](docs/ATEN-OPERATORS.md), use the
generated C++ API and benchmark individual calls with device synchronization.

For device regression, follow the [native operator profiles](profiles/native/README.md)
and build one `--full-native` SDK per target against its matching InfiniRT.
Run the [validation consumer](benchmarks/portable/README.md) with
`--native-only` and verify each named implementation. The native profiles cover
157 contracts on NVIDIA, MetaX, Cambricon, Ascend and Hygon. The original ATen
package supplies 47 contracts, including six shared with those native profiles.
The source tree also has contracts for generated providers. Run
`python3 tools/check_operator_catalog.py` for current source counts.
The [functional ATen generator](docs/ATEN-FUNCTIONAL-PACK.md) builds additional
SDK-specific contracts outside that catalog. Validate these packages separately.
Check the implementation's
support predicate for the specific dtype, shape and layout before deployment.

## Build and compatibility references

Start with the [development baseline](docs/DEVELOPMENT-BASE.md) for the
CPU checks, ten pinned build recipes and their limits.
The [frozen product notes](docs/STABLE-BASE.md) describe the earlier
InfiniLM and InfiniTensor products on A100, Ascend, Cambricon, MetaX and
Hygon. Their hardware results apply to those specific binaries.
See the [master capability comparison](docs/MASTER-GAPS.md) for the outstanding
ports and their order.

The [library architecture](docs/LIBRARY-ARCHITECTURE.md) defines the common
contract, provider, legacy and release profile boundaries. The original
[InfiniLM acceptance plan](docs/ARCHITECTURE.md) is a historical record of
an earlier integration. Operator acceptance uses tensor suites and synchronized
single-operator calls. Model execution and service metrics belong downstream.
Release profiles own the source locks. See [tests](tests/README.md) for installed
SDK checks, host regressions and optional platform tests.

The fixed LM profile now has generated compatibility declarations for all 53
operator classes and 63 formal overloads. Its 64 pinned implementations (13 CPU,
51 NVIDIA) execute through the new Registry/Plan; the original dispatcher and
old Ops shared library are not imported. Use a fresh installation prefix.

Rebuild all consumers, including out-of-tree providers and framework bridges,
against the same installed SDK. The C++ Kernel virtual interface and Registry
storage changed. Mixing old binaries with new headers or libraries is unsafe.
After draining outstanding work and releasing captured graphs, owners of
short-lived registries must call `clear_plan_cache()` before disposal. Worker
caches reclaim those generations on their next cold sweep.

The LM compatibility extensions in `legacy/lm/extensions/` preserve the
original signatures and slots. The reordered recurrent call shares the
original implementation. The NVIDIA LM recipe also registers K4 causal
convolution with optional SiLU and packed recurrent delta with 128-wide heads
and FP32 state. Other builds do not acquire those implementations by including
the declarations. The paged layout query describes address order only.

Build against an installed pinned InfiniRT SDK using CMake. See the build options
and CTest suite in the root CMakeLists.txt. Generated interfaces belong to the
build directory. Product builds use a fresh installation prefix and the
toolchain, ABI, provider and dependency locks of the selected profile.

Source packages may provide `contracts/`, `providers/` and `suites/` directories.
Select external packages with `INFINIOPS_PACKAGE_PATHS`; select extra implementation
directories with `INFINIOPS_PROVIDER_PATHS`. Contracts and public suites are
discovered automatically. Built-in shared cases live in `suites/` and are installed
with the SDK. With `BUILD_TESTING=OFF`, SDK construction and installation can omit
the source `tests/` directory. Helper translation units need no registration anchor.
The fixed LM profile reads the stack lock from `profiles/infini_lm/inputs/`.
Legacy declarations derive from the native capability manifest, frozen headers
and versioned mappings in `legacy/lm/mappings/`.
Select additional built-in catalog entries with `INFINIOPS_PUBLIC_CONTRACTS`.
For example, `linear_algebra/gemm;movement/copy` selects GEMM and Copy and their
shared cases. A standalone build provides its own implementations of these
contracts, while the fixed LM profile selects its pinned implementations.
`INFINIOPS_CONTRACT_PROFILES=infini_lm` selects the same public contract set
independently of the fixed legacy and native provider recipe. Only explicitly
selected providers and the enabled built-in CPU baseline can execute operators.
Select checked-in implementation packages by name with
`INFINIOPS_PLATFORM_PACKAGES`, for example `cpu/native/gemm_accumulate`.
A package's `REQUIRES_CONTRACTS` includes those public declarations and suites
when building an SDK. A package built against an installed SDK checks that the
SDK already includes them.
`INFINIOPS_ENABLE_LEGACY` controls the original headers and entry points.
A fresh build uses the modern interface by default. Select
`-DINFINIOPS_ENABLE_LEGACY=ON` explicitly when building compatibility adapters
and use a fresh installation prefix. The fixed LM compatibility profile requires legacy.
CMake consumers can ask for `Modern`, `ProviderSDK` or `Legacy` with
`find_package(InfiniOps CONFIG REQUIRED COMPONENTS ...)`.
Modern contracts are organized by operator family under `contracts/`, with
their shared cases under `suites/`. The catalog includes generated interfaces
for optional and list tensors, typed attributes, overloads and dynamic inputs.
Pinned legacy signatures and numeric implementation indices are mapped separately.
See [Adding operators](docs/ADDING-OPERATORS.md) for the tested authoring scope
and the extra setup required by new rules and toolchains.

`tools/verify_sdk.py` builds a disposable source copy in which only a contract,
provider and public suite are added. It executes the new Mul, installs that SDK,
consumes it externally, then tests an entirely external new-contract package.
The three-file workflow is exercised for the shared float32 binary rule.
The same test suite covers a single-file additional implementation, multi-source
external packages, their removal and a modern-only source tree with an external
provider. See the [test guide](tests/README.md) for reproducible checks.
