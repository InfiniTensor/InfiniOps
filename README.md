# InfiniOps next

Start with the [development baseline](docs/DEVELOPMENT-BASE.md) for the
CPU checks, ten pinned build recipes and results for this source tree.
The [frozen product notes](docs/STABLE-BASE.md) describe the earlier
InfiniLM and InfiniTensor products on A100, Ascend, Cambricon, MetaX and
Hygon. Their hardware results apply to those specific binaries.
See the [master capability comparison](docs/MASTER-GAPS.md) for the outstanding
ports and their order.

The [library architecture](docs/LIBRARY-ARCHITECTURE.md) defines the common
contract, provider, legacy and release profile boundaries. The original
[InfiniLM acceptance plan](docs/ARCHITECTURE.md) records the broader release
requirements.
Release profiles own the source locks and inventories. The
[verification tools](verification/) test installed SDKs from independent builds.

The fixed LM profile now has generated compatibility declarations for all 53
operator classes and 63 formal overloads. Its 64 pinned implementations (13 CPU,
51 NVIDIA) execute through the new Registry/Plan; the original dispatcher and
old Ops shared library are not imported. Use a fresh installation prefix.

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
The fixed LM profile reads its immutable source lock and operator inventory from
`profiles/infini_lm/inputs/`. SDK builds do not require the `verification/` source tree.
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
A fresh build defaults to enabling it when the `legacy/` source directory exists.
Select `OFF` or omit that directory for a modern-only build and use a fresh
installation prefix. The fixed LM compatibility profile requires legacy.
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
provider. See [the architecture review](docs/ARCHITECTURE-REVIEW.md)
for the integration evidence.
