# Explicit BF16 FlashInfer staged gate

Append `nvidia/flashinfer/gated_activation` to the next SDK packages and set
`INFINIOPS_FLASHINFER_SILU_ROOT` to the installed flashinfer directory from
flashinfer-python 0.6.12. The activation header and its dependencies share the
packed SiLU wheel manifest. Include the upstream Apache license and applicable
notices when redistributing binaries containing instantiated FlashInfer code.

Use `Policy{"nvidia.flashinfer.gated_activation"}` for `GatedActivation`.
The callback rounds SiLU or tanh GELU to BF16 before multiplication. It
matches the native CUDA gate's FP32 operation order. Preserve the original
gate and up views and activation mode through `GatedActivationBackward`.
Select the gradient independently. This package supplies no backward,
default, online candidate, workspace, or capture promise.

The inputs must slice a single contiguous BF16 [rows, 2*width] projection.
Rows must be at least two, width divisible by eight, and the packed element
count within INT_MAX. The packed base and dense output require 16-byte
alignment. Use an explicit stream on the current device. Check eligibility
before preparing and use `run_if_supported` on every rebind. Its false result
permits the original forward path. Propagate exceptions without retry.
Keep all storage alive until completion and order any stream changes.

## Installed test

Use a fresh NVIDIA InfiniRT and next InfiniOps SDK with legacy disabled.
For the first build include the new package and `nvidia/cuda/gated_activation`.
For a second independent build include the new package and
`common/aten/operators` configured for NVIDIA. From this directory run

```sh
cmake -S tests -B check -DCMAKE_PREFIX_PATH="$SDK;$RT"
cmake --build check -j2
```

On one isolated, authorized GPU run `check/check_flash_gate` with the CUDA
build or `check/check_flash_gate --aten` with the ATen build. Use separate
build directories and the matching library search path. Check the selected
IDs, BF16 witnesses, input preservation, guard words, alias rejection and
address changes. Qualify both modes numerically on the target before use.
