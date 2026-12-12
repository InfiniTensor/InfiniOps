# InfiniOps frozen integration products

This record describes the original products and their initial Git import.
For the updated sources, build instructions and verification limits see
the [development baseline](DEVELOPMENT-BASE.md).

The baseline integrates InfiniLM at `1b005e15ad3a0f965935a645d46f3b69abe12314`
and InfiniTensor at `703596a91fc20288d0cb17bd1993b011721ef378`. The ten
profiles rebuild both frameworks without source changes against the platform
SDKs. Representative execution and recovery are qualified for each profile.

## Source provenance

The published source archive has content ID
`4a7ecf78ccc5ce84b1f827e5de47490ae46c759f90c4a90f8fcc3d7441a83777`
and archive SHA-256
`c297fccf2e75abd202ccc5bad2aa2d6b5e5afa824b436f8646ff2b4cc94cf74f`.
The ten platform products record the actual build input ID
`dc54205d8a44bb5c4b0593ad4bb3a03b121bd1857d2d81972f5fea6662aaf1fc`.
The published source archive adds four test sources to that tree. The product
builds used `BUILD_TESTING=OFF`.

The Git candidate restores repository metadata and historical evidence from
the parent commit. The Ruff cache and superseded top-level source manifest
from the archive are excluded. Release SDKs carry the exact per-profile
build commands, dependency locks, contract identities and default provider
inventory under `share/InfiniOps/release/`. Use those records to pair an SDK
with its framework package and original recovery artifacts.
Git preserves file bytes across hosts so a checkout retains the same input
and contract hashes.

The candidate also fixes test-runner registration across sibling CMake
directories, generates factory declarations for CUDA-compatible adapters,
and tracks the contract generator as a test-generation input. The install
config accepts absolute include and data directories. The experiments
option requires `BUILD_TESTING`, so CMake diagnoses a conflicting setup.
The fixes leave the operator implementations, legacy signatures, default
slots and contract declarations unchanged. The hardware receipts qualify
the frozen device products.

## Platform scope

| Platform | Integration evidence and boundary |
| --- | --- |
| A100 | Original InfiniLM Graph and eager, and original InfiniTensor Graph fixtures. InfiniTensor representative Graph preparation took 4.26% longer, with steady replay essentially unchanged. |
| Ascend | Original BF16 InfiniLM short inference and InfiniTensor eager and Graph fixtures. Additional dynamic metadata and capture combinations require separate validation. |
| Cambricon | Original short InfiniLM inference and InfiniTensor eager and Graph fixtures. InfiniTensor exercises the existing legacy/torch_mlu NormalizePool through the shared runner. |
| MetaX | Original BF16 InfiniLM and eager InfiniTensor fixtures. The fixed runtime lacks Graph capture. The delivered InfiniTensor eager fixture was 1.43% slower. Earlier full combinations were slower and remain in the qualification record. |
| Hygon | Original small eager InfiniLM inference and 38 InfiniTensor regression checks. Wider model-level Graph and parallel combinations need separate validation. |

The release check used a bounded representative matrix. Full older-library
coverage, training and exhaustive platform and workload qualification remain
separate work.

## Development

Use the common [library architecture](LIBRARY-ARCHITECTURE.md) when changing a
contract, provider or release profile. Build a CPU-only SDK against the fixed
InfiniRT revision `cd1d48258f0a6b8d9f66111d5d6cb1664205e78d` to exercise the
testable core and the installed runner without a vendor toolchain.

```sh
cmake -S . -B build-cpu -G Ninja \
  -DCMAKE_PREFIX_PATH=/path/to/cpu-infini-rt \
  -DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE \
  -DINFINIOPS_ENABLE_NVIDIA=OFF -DINFINIOPS_ENABLE_LM_COMPAT=OFF \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DBUILD_TESTING=ON
cmake --build build-cpu --parallel
ctest --test-dir build-cpu --output-on-failure
```

Use the same C++ ABI as the installed InfiniRT and an independent installation
prefix. See [Adding operators](ADDING-OPERATORS.md) for provider and shared
suite authoring.
