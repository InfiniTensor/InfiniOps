# Ascend BF16 Addmm projections

Optional provider for the existing `linear_algebra/addmm` v1 contract. It uses
Huawei CANN's public two-stage `aclnnAddmm` API with KEEP_DTYPE (0), a
repeatable executor and a caller-owned workspace. No vendor source, model
weights or compiled kernels are distributed. The source package pins the tested
8.2.RC1 development headers, 9.1.0 shared libraries and OPP version. Use those
same libraries at runtime. Link checks cannot prevent later loader overrides.

## Selection and arithmetic

Select `ascend/aclnn/addmm_projection` explicitly. The default build of this
package registers a variant named `ascend.aclnn.addmm.projection.bf16`.
Use a Policy with this ID for explicit selection. Keep the normal product
recipes unchanged.

* With an existing default, explicitly enabling
  `INFINIOPS_ASCEND_PROJECTION_DOMAIN` extends bindings rejected by that
  default. It cannot redirect a pinned call or retry an execution failure.
* For a standalone SDK without another Addmm default, use
  `INFINIOPS_ASCEND_PROJECTION_STANDALONE`. These switches are exclusive.

The eligible case is BF16 X[M,K], a logical view [K,N] of contiguous W[N,K]
with strides [1,K], dense bias[N] and dense output[M,N]. Both coefficients
are one, M and K are in 1..4096, N in 1..4304, K is a multiple of 32 and N
a multiple of 16. Larger reductions, including K=4304, have no performance
qualification. Decline or reprepare before submission on a miss. Bind an
explicit noncapturing Ascend910B2C stream. Prepare a fresh plan on another
worker, stream or context. For `Plan::run` supply the queried workspace size
with 512-byte alignment and disjoint storage, or use a stream-ordered
allocator with `Plan::call`.

The vendor projection can add bias before conversion to BF16. In contrast,
a separate BF16 product rounds before Add. For a dot of 1 + 2^-8 with bias
2^-8 the fused result is 1 + 2^-7 and the two-stage result is 1. Both
orders are allowed by Addmm v1. Do not enable this path for callers requiring
the separate BF16 rounding. The projection reads W through the transpose
view, and the library can still issue a small cast for the bias.

## Standalone verification

From the repository root, set RT to the Ascend InfiniRT SDK, INC to the
CANN development include directory, and CANN to the runtime root. Set the
loader paths to this build and isolate one eligible device first.

```sh
cmake -S . -B build-projection -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF \
  -DCMAKE_PREFIX_PATH="$RT" -DCMAKE_INSTALL_PREFIX="$PWD/projection-sdk" \
  -DINFINIOPS_ENABLE_LEGACY=OFF -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF \
  -DINFINIOPS_ENABLE_SUITES=ON -DINFINIOPS_PLATFORM_PACKAGES=ascend/aclnn/addmm_projection \
  -DINFINIOPS_ASCEND_PROJECTION_INCLUDE="$INC" -DINFINIOPS_ASCEND_PROJECTION_CANN="$CANN" \
  -DINFINIOPS_ASCEND_PROJECTION_STANDALONE=ON
cmake --build build-projection -j2
cmake --install build-projection
cmake -S providers/ascend/aclnn/addmm_projection/tests -B test-projection \
  -DCMAKE_PREFIX_PATH="$PWD/projection-sdk;$RT" -DCMAKE_BUILD_TYPE=Release \
  -DINFINIOPS_ASCEND_PROJECTION_INCLUDE="$INC" -DINFINIOPS_ASCEND_PROJECTION_CANN="$CANN"
cmake --build test-projection -j2
test-projection/projection_check standalone
test-projection/projection_suite --device ascend --device-index 0 --native-only \
  --require-explicit-stream --provider ascend.aclnn.addmm.projection.bf16 \
  --case infini.addmm@1:Tensor.Matrix.Matrix.out/bf16_projection_row_bias
```
