# Optional MetaX triangular mask providers

This source package reuses the fixed triangular device implementation with the existing
`infini.triu@1:Tensor.out` and `infini.tril@1:Tensor.out` contracts. The shared implementation
template supplies both typed entries and both old signatures through the main registry.
A recipe that explicitly includes this directory adds slot 0 for each mask.

Add this directory to the existing MetaX recipe's `INFINIOPS_PACKAGE_PATHS`. Use the recipe's
`mxcc` C++ compiler and ABI 1. Set `METAX_TRIANGULAR_SDK_ROOT` to the native MACA SDK if it
differs from `METAX_LINKED_SDK_ROOT` or the default `/opt/maca`.
`METAX_TRIANGULAR_SHARED_ROOT` defaults to the directory containing the private triangular
metadata and device headers. `METAX_TRIANGULAR_SUBMISSION_ROOT` locates the shared MACA
submitter. For a standalone source package, pass those directories explicitly, include
`provider-package.cmake` after `find_package(InfiniOps CONFIG REQUIRED)`, and include
`infiniops_package_metax_triangular` in the target's one `infiniops_assemble_provider_packages`
call. The installed SDK must export the `CUDA_RUNTIME` package interface.

To build only the typed Triu/Tril interfaces, select
`INFINIOPS_PLATFORM_PACKAGES=metax/maca/triangular` with the MACA InfiniRT SDK and mxcc.
Its package declares both contracts and does not need the legacy recipe.

The package compiles with `-x maca` and links only the native MACA runtime directly. The provider
includes private headers for the runtime-independent metadata and the device computation. The
provider owns the launch and uses MACA's non-clearing error query. Prepared calls
accept the caller's native stream in the active context. The provider reports `capture_safe=false`.

Build the [installed device consumer](../../../../tests/devices/metax_triangular) with CMake,
pointing `CMAKE_PREFIX_PATH` to the extension SDK and its fixed InfiniRT, and setting
`MACA_ROOT` to the matching vendor SDK. Run `metax_triangular_conformance` with the ordinal and
PCI BDF of an available C500 under the task's device admission procedure. It uses the
shared [Triu data](../../../../suites/movement/triu.json),
[Tril data](../../../../suites/movement/tril.json) and unary storage checks.
The [shared installed-consumer runner](../../../../tests/devices/triangular_common/triangular_cases.h)
also serves the Hygon static attention test. Each consumer supplies its own
device buffers and stream synchronization.
Pass `--probe-graph` to also run an explicit two-node MACA capture and replay experiment.
The complete vendor-linked SDK additionally supports the `--probe-gemm-graph` diagnostic
in the fixed Torch host. It captures MACA memset, the prepared native mcBLAS provider and
Triu in the same stream.
The regular provider continues to report `capture_safe=false`.
The Qwen3-VL text fixture needs a separate unchanged-LM run to identify any subsequent missing route.
