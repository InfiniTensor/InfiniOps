# Hygon ordered Softmax backward for 4096 columns

Opt in by including both packages in a DTK build with the existing
`reduction/softmax_backward` contract.

```sh
-DINFINIOPS_PLATFORM_PACKAGES="hygon/dtk/softmax_backward;hygon/dtk/softmax_backward_wave"
```

Use the same DTK CUDA root, HIP runtime and architecture as the base package.
The linked Hygon packages check runtime identity through Runtime.cmake.
The wave package uses no external DNN or Torch dependency. Keep the original
package as default. Resolve a preference for `hygon.dtk.softmax_backward_wave:`
plus the contract hash. A fixed request rejects unsupported calls. Use
`prepare_preferred` for fallback before submission, including on misalignment.
When a strict plan rejects a rebind, re-prepare with the new arguments.

The specialization requires a current wave64 device supporting 1024 threads
per block and an owned explicit stream. All three bindings must be dense,
16-byte aligned FP32 with last axis width 4096, nonempty and at most UINT32_MAX
elements. The two inputs may alias each other. Output must be disjoint.
No external scratch, hidden allocation or graph capture. The 16 waves pass
256 FP32 partials via 1 KiB shared storage in the same order as the DTK
cached row. Zero probability does not suppress a nonfinite gradient.

Build tests/check.cc as C++17 with the repository root, DTK, installed
InfiniRT and InfiniOps includes. Link the two SDKs and DTK cudart. Run on an
isolated device mapped to logical 0. The check verifies opt-in selection,
default coexistence, pre-submit fallback, two nonblocking streams, cancellation,
nonfinite values, guards and live bindings against an independent FP32 reference.
