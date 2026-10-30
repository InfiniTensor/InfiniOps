# InfiniOps next

Implementation of the approved inference-validation architecture. The release
target is an unchanged-source InfiniLM build on 8×A100 40GB. This repository is
an implementation in progress, **not an InfiniLM replacement release**.

The authoritative specification is [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Actual completion and missing qualification are recorded in
[docs/STATUS.md](docs/STATUS.md). Independent source locks, inventories and
qualification tools live in the sibling InfiniOps-conformance repository.

The first executable unit is typed Registry/Plan dispatch and a CPU float32 Add
provider using the pinned InfiniRT TensorView. It deliberately has a smaller
support domain than the legacy Add implementation. It must not be installed
over an existing InfiniOps SDK. Use a fresh build and installation prefix.

Build against an installed pinned InfiniRT SDK using CMake. See the build options
and CTest suite in the root CMakeLists.txt; all generated interfaces belong to
the build directory. The production LM profile, complete compatibility object
protocol and all required providers remain qualification gates.
