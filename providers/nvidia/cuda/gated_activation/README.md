# NVIDIA BF16 gated activation

Append `nvidia/cuda/gated_activation` to the next SDK package selection. The package
publishes the existing `activation/gated_activation` and
`activation/gated_activation_backward` contracts. Use mode 0 for SiLU or 1 for
GELU with the tanh approximation. Inputs are BF16 matrices. Each operation
uses one launch and zero workspace. Both directions round the activation to
BF16 before multiplication. The backward kernel also rounds the product of
the upstream gradient and the up projection before the activation derivative.

| Direction | Existing provider | Explicit row variant |
| --- | --- | --- |
| Forward | `nvidia.cuda.gated_activation` | `nvidia.cuda.gated_activation.rows` |
| Backward | `nvidia.cuda.gated_activation_backward` | `nvidia.cuda.gated_activation_backward.rows` |

Pass the desired ID as the final policy argument of `Registry::prepare`.
[The SDK consumer](tests/slices.cc) prepares both paths. Omitting the policy
retains the existing selection. No new dependencies or tuning table are required.

The row variant targets strided row slices of a projection, especially odd
widths. Each block owns part of one row, with its thread count rounded up
to a multiple of 32. A warp never crosses a row. Four-element accesses need
aligned addresses, pitches and width. The plan rechecks actual pointers on
each submission and can use scalar accesses after rebinding. Row tiling
requires unit column strides, at most 65,535 rows and width at most INT32_MAX.
The existing kernel handles dense views, non-unit column strides and larger
grids. Aligned four-element GELU forward also retains the existing vector
kernel, since row tiling slowed it down on neighboring shapes. The contract checks aliasing before execution. Prepare another plan
when the stream changes.

To build the regression against an installed SDK, set the prefixes for
InfiniOps and InfiniRT in `CMAKE_PREFIX_PATH`, then run from this directory.

```sh
cmake -S tests -B build-rows -DCMAKE_BUILD_TYPE=Release
cmake --build build-rows -j2
```

The `nvidia_gated_rows` executable uses logical device zero. Run it on an
isolated device. It checks both modes, staged rounding, independent row
pitches, disjoint gradient slices, short tails, offset rebinding, stream
and alias rejection, unchanged defaults and the large-grid fallback.

## Optional online comparison

Build with `-DINFINIOPS_NVIDIA_GATED_ROWS_ONLINE=ON` to let immediate
BF16 calls compare this variant with the matching CUDA primary. The
default build keeps explicit selection. This group uses the same
`Registry::add_challenger` and `sdk::online::dispatch` path as a
`CANDIDATE` leaf. Prepared plans and pinned IDs retain their policy.
Set `INFINIOPS_ONLINE=0` before process startup to disable sampling.
Record the build option with the installed binary digest. Verify both
modes on the target runtime before deployment.
