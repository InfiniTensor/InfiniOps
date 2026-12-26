# Ascend gated activation v1

Append `ascend/ascendc/gated_activation` to the configured
`INFINIOPS_PLATFORM_PACKAGES` and set `INFINIOPS_ASCEND_GATED_ACTIVATION_CANN`
to the absolute path to the pinned CANN 9.1.0 toolkit. Use an Ascend
InfiniRT and `INFINIOPS_ENABLE_LEGACY=OFF`. Keep the generated, hash-checked
device library alongside libinfiniops. No profile enables this pair by default.

The two BF16 training contracts accept independent row pitches and unit inner
strides. Slice offsets only require BF16 alignment. The contract enforces
positive dimensions, distinct writes and the two activation modes. Plans are
eager only and must stay on their original thread, context and stream. The
kernel reads each operand once and uses on-chip storage for both BF16 round
trips. The backward pass recomputes the activation and retains no extra tensor.

With the installed Modern SDK and RT on the package search path, configure
this test directory with CMake, build, and run `ascend_gated_activation`
on a single visible 910B2C. Tests use the generated contracts and real
registry. They compare staged values and both gradients against a host
reference, including NaNs by category, and check row guards, input storage,
metadata-only probes, invalid layouts, address rebinding and stream ownership.
