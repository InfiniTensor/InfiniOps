# InfiniOps next

Implementation of the approved inference-validation architecture. The release
target is an unchanged-source InfiniLM build on 8×A100 40GB. This repository is
an implementation in progress, **not an InfiniLM replacement release**.

The authoritative specification is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Actual completion and missing qualification are recorded in
[docs/STATUS.md](docs/STATUS.md). Source locks, inventories and qualification
tools live in [verification/](verification/) in this same repository. They test
installed SDKs in separate build directories without including private core
headers. A second repository is not required.

The first executable unit is typed Registry/Plan dispatch and a CPU float32 Add
provider using the pinned InfiniRT TensorView. It deliberately has a smaller
support domain than the legacy Add implementation. It must not be installed
over an existing InfiniOps SDK. Use a fresh build and installation prefix.

Build against an installed pinned InfiniRT SDK using CMake. See the build options
and CTest suite in the root CMakeLists.txt; all generated interfaces belong to
the build directory. The production LM profile, complete compatibility object
protocol and all required providers remain qualification gates.

Source packages may provide `contracts/`, `providers/` and `suites/` directories.
Select external packages with `INFINIOPS_PACKAGE_PATHS`; select extra implementation
directories with `INFINIOPS_PROVIDER_PATHS`. Contracts and public suites are
discovered automatically. Helper translation units need no registration anchor.
The current contract compiler supports only CPU float32 binary broadcasting with
zero or one double attribute and disjoint output. Vendor toolchain manifests,
other types/rules, GPU and DSL execution remain unimplemented.

`tools/verify_sdk.py` builds a disposable source copy in which only a contract,
provider and public suite are added. It executes the new Mul, installs that SDK,
consumes it externally, then tests an entirely external new-contract package.
This proves the three-file workflow for the supported rule, not arbitrary
operator semantics. See [the architecture review](docs/ARCHITECTURE-REVIEW.md)
for the full capability matrix and actual InfiniLM compilation results.
