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

The fixed LM profile now has generated compatibility declarations for all 53
operator classes and 63 formal overloads. Its 64 pinned implementations (13 CPU,
51 NVIDIA) execute through the new Registry/Plan; the original dispatcher and
old Ops shared library are not imported. Use a fresh installation prefix.

Build against an installed pinned InfiniRT SDK using CMake. See the build options
and CTest suite in the root CMakeLists.txt; all generated interfaces belong to
the build directory. Enable `INFINIOPS_ENABLE_LM_COMPAT` and
`INFINIOPS_ENABLE_NVIDIA` for the pinned SM80 recipe. The unchanged fixed LM has
compiled all 139 production translation units, linked and packaged. Its selected
Qwen3-14B TP1/TP2 eager/Graph and 32 small mechanism configurations have been
compared on r9: 496 complete logits and 16 Eagle target hidden states are bitwise
equal; 48 token-only results match. Four existing rejections also match. The
fixed LM rejects Kimi3's SiTU path itself; this is preserved rather than reported
as successful execution. CPU Add overhead screening improved; GPU evidence is
inconclusive. Full performance, state, service and soak gates still block release.

Source packages may provide `contracts/`, `providers/` and `suites/` directories.
Select external packages with `INFINIOPS_PACKAGE_PATHS`; select extra implementation
directories with `INFINIOPS_PROVIDER_PATHS`. Contracts and public suites are
discovered automatically. Helper translation units need no registration anchor.
The modern JSON contract compiler supports CPU float32 binary broadcasting with
zero or one double attribute and disjoint output. Pinned LM declarations use a
separate migration frontend for optional/list tensors, multiple overloads and
typed configuration. This is a transitional compatibility input, not a claim
that arbitrary new GPU/state/DSL contracts already have a three-file workflow.

`tools/verify_sdk.py` builds a disposable source copy in which only a contract,
provider and public suite are added. It executes the new Mul, installs that SDK,
consumes it externally, then tests an entirely external new-contract package.
This proves the three-file workflow for the supported rule, not arbitrary
operator semantics. See [the architecture review](docs/ARCHITECTURE-REVIEW.md)
for the full capability matrix and actual InfiniLM compilation results.
