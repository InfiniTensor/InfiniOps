# Direct ACLNN LayerNorm backward

Use the existing `normalization/layer_norm_backward` v1 contract. The explicit
provider `ascend.aclnn.layer_norm_backward.direct` submits one Huawei CANN
`aclnnLayerNormBackward` for any nonempty output mask. It passes FP32 mean and
reciprocal standard deviation directly, with FP16, BF16 or FP32 tensors in their
original storage type. There is no intermediate storage conversion by Ops.
For BF16, dX can differ from the separate FP32 promotion path. Do not assume
bitwise equivalence or switch a training default without validating the full run.

The installed SDK must have Ascend InfiniRT. This package uses only the next
interface and current headers. The qualified x86-64 installation has separate
8.2.RC1 development headers and a CANN 9.1.0 runtime with OPP. The package checks
their identities in CMake. Keep these DSOs first on the loader search path at
runtime. No vendor binaries are redistributed.

## Eligibility

* Contiguous nonempty rank 2 or 3 with natural element alignment and last-axis
  normalization. Up to 8192 rows, width 4096 and 8388608 elements together.
* Explicit eager Ascend910B2C stream in the original active ACL context.
  Order earlier work before changing streams. Never reuse an executor.
* For nonempty masks supply 32 MiB of disjoint 256-byte aligned scratch to
  `Plan::run` or use the SDK workspace lease protocol. The query result is
  checked against this reservation before submission. A zero mask needs no
  scratch and submits no work.
* Use explicit policy and test support on the current binding. A pre-submit
  miss can return to a compatible provider. Invalid contract layouts must be
  rejected. Never retry after a submission failure. Ambiguous executor ownership
  disables this implementation until worker restart.

## Standalone verification

Set RT to the InfiniRT prefix, INC to the toolkit include directory and CANN to
the runtime root. From the InfiniOps root use a fresh build directory.

```sh
cmake -S . -B b-ln -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$RT" \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk-ln" -DBUILD_TESTING=OFF \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=ascend/aclnn/layer_norm_backward \
  -DINFINIOPS_ASCEND_LN_BACKWARD_STANDALONE=ON \
  -DINFINIOPS_ASCEND_LN_BACKWARD_INCLUDE="$INC" -DINFINIOPS_ASCEND_LN_BACKWARD_CANN="$CANN"
cmake --build b-ln -j2 && cmake --install b-ln
cmake -S providers/ascend/aclnn/layer_norm_backward/tests -B t-ln \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$PWD/sdk-ln;$RT" \
  -DINFINIOPS_ASCEND_LN_BACKWARD_INCLUDE="$INC" -DINFINIOPS_ASCEND_LN_BACKWARD_CANN="$CANN"
cmake --build t-ln -j2
```

With only the reserved idle card visible, run `t-ln/ln_check` and
`t-ln/ln_suite --device ascend --device-index 0 --require-explicit-stream --native-only`.
The consumer counts actual submissions and checks exact gradients, saved
statistics, guards, stream and address rebindings and rejected metadata.
For a variant-only build leave the standalone option OFF and use
`t-ln/ln_check --variant-only`. Keep that option OFF alongside an existing default.
