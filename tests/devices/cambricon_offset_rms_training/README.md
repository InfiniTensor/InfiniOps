# OFFSET RMSNorm training on Cambricon

Use an isolated next SDK build with the provider package
`cambricon/bang/offset_rms_training` and public contracts
`normalization/rms_norm_with_stats;normalization/rms_norm_backward;normalization/residual_rms_norm;normalization/residual_rms_norm_backward`.
The package is opt-in. Run this consumer with just that package to test
domain rejection without other implementations making the same contracts available.

Configure this directory against the installed InfiniOps and InfiniRT prefixes
with NEUWARE_HOME pointing to the matching toolkit. Run the executable with
one visible MLU590-M9D (ISA 592) and INFINIOPS_TEST_CAMBRICON_PCI set to the
approved physical PCI address. The test uses two queues in the same context.

The dense cases use eps=3 and x=±1 so the inverse is exactly 0.5.
With a residual, a signed 1/256 addition must round back to ±1 before the
sum of squares. Sparse gradients at eps=1e-6 make the FP32 projection and
weight reduction independent of reduction order. A weight of 3/256 then
distinguishes OFFSET from rounding the normalized activation to BF16
before the weight product. Outputs, saved values, gradients, guard words
and read-only inputs are compared over their full buffers.

## Checking the unified training bridge

The isolated SDK above is sufficient for this consumer. The unified bridge
also needs its other public contracts. In a **separate** full native Cambricon
build, keep the existing package list and policies. After configuring the
native profile and before building it, append this package once. Use the same
toolkit environment and a dedicated install prefix.

```sh
packages=$(sed -n 's/^INFINIOPS_PLATFORM_PACKAGES:STRING=//p' "$BUILD/CMakeCache.txt")
test -n "$packages" || exit 1
cmake -S "$OPS" -B "$BUILD" \
  "-DINFINIOPS_PLATFORM_PACKAGES=$packages;cambricon/bang/offset_rms_training"
cmake --build "$BUILD" -j2
cmake --install "$BUILD"
```

Running the native profile generator again resets the package list. A sole
primary per device and contract becomes the inferred default. With multiple
primaries, inspect the device defaults explicitly before enabling the route.
Rebuild the bridge against the resulting SDK. For a diagnostic run set
`INFINI_DIAGNOSTICS=profile` before importing the bridge.

```python
import torch_infini as ti
from torch_infini.functional import residual_rms_norm

ti.require_capabilities(training_routes=["residual_rms_norm_training"])
before = ti.provider_stats()
total, y = residual_rms_norm(x, skip, w, eps, mode=1)
# Use the model's actual loss and backward, then compare ti.provider_stats()
# with before for both cambricon.bang.offset.infini.residual_rms_norm IDs.
```

This explicit API flattens [B,T,2560] to [B*T,2560]. Each invocation requires
1–1024 rows, dense BF16 operands, and an owned native queue. Backward checks
the actual gradient layouts independently. An expanded gradient can take the
decomposed path even after a fused forward. A loss using only the rounded sum
needs no normalization backward. Check provider counts for both directions
before attributing any speedup.

Only use this pair where the residual is rounded to BF16 **before**
normalization and the normalization gradient is rounded **before** adding
the optional sum gradient. The plain training pair uses RmsNormWithStats
and RmsNormBackward in the next SDK. The inference RMSNorm entry does not
save the inverse RMS required for training. Registering this package alone
does not fuse an eager sequence of tensor operations.
