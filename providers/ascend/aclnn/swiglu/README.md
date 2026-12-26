# Packed SwiGLU for Ascend910B2C

This optional InfiniOps source package calls the published Huawei CANN ACLNN
`aclnnSwiGlu` and `aclnnSwiGluGrad` two-stage APIs directly. It ships no vendor
code or binaries. Use a licensed local toolkit. The qualified x86-64 Linux
installation provides 8.2.RC1 headers (V100R001C22SPC001B231) and a separate
9.1.0 runtime and OPP (20260730_231653901). The package checks the exact API
headers and three DSOs by SHA-256, including a post-link provider map check.
Keep these DSOs first on the loader path. The checks do not govern later loader
overrides. Requalify the headers, runtime, OPP and workspace before changing pins.

## Contracts and selection

* `ascend.aclnn.swiglu` is a variant of `activation/silu_and_mul`. Select
  it by ID alongside a pre-existing default. For a standalone replacement
  select only this package and enable the forward default switch below.
* `ascend.aclnn.swiglu_grad` supplies the package-local
  `activation/silu_and_mul_backward` contract. It maps (dy, packed input)
  to one packed gradient, with the gate gradient first. It cannot implement
  `gated_activation_backward`, which has separate tensors and requires BF16
  rounding of intermediate products. For example, gate 1, value 1.9375 and
  dy 1.125 give BF16 gradients (2.015625, 0.82421875) here versus
  (2.03125, 0.8203125) with staged rounding.

Both paths require naturally aligned FP16, BF16 or FP32 views, disjoint
output storage and an explicit eager stream in the current ACL context. Dense
leading axes fold into rows. For 2D row-padded tensors with unit inner stride,
each row calls the same library separately to preserve output padding.
The provider bounds shape prefix products to INT32_MAX / 4 elements.
Empty views do no work. A nonempty plan reserves
16 MiB via the ordinary SDK workspace protocol. Use a separate 256-byte
aligned workspace on `run` or a stream-ordered allocator on `call`. One-shot
executors bind fresh addresses on each run. Order the streams before moving
a plan within its original context. Ineligible bindings can be declined before
submission via `run_if_supported`. Never retry a failed submission. An uncertain
executor state disables this package until worker restart.

## Standalone build and verification

Use a fresh install prefix, Ascend-enabled InfiniRT and the environment of
the qualified runtime. Set RT to the InfiniRT install prefix, CANN to the
runtime root and INC to the toolkit include directory. Run these commands from the InfiniOps root.

```sh
cmake -S . -B build-sg -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$RT" \
  -DCMAKE_INSTALL_PREFIX="$PWD/sdk-sg" -DBUILD_TESTING=OFF \
  -DINFINIOPS_ENABLE_BUILTIN_CPU=OFF -DINFINIOPS_ENABLE_LEGACY=OFF \
  -DINFINIOPS_PLATFORM_PACKAGES=ascend/aclnn/swiglu \
  -DINFINIOPS_ASCEND_SWIGLU_FORWARD_DEFAULT=ON \
  -DINFINIOPS_ASCEND_SWIGLU_INCLUDE="$INC" -DINFINIOPS_ASCEND_SWIGLU_CANN="$CANN"
cmake --build build-sg -j2 && cmake --install build-sg
cmake -S providers/ascend/aclnn/swiglu/tests -B test-sg -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$PWD/sdk-sg;$RT" \
  -DINFINIOPS_ASCEND_SWIGLU_INCLUDE="$INC" -DINFINIOPS_ASCEND_SWIGLU_CANN="$CANN"
cmake --build test-sg -j2
```

On a reserved idle card with only that device visible, run
`test-sg/swiglu_suite --device ascend --device-index 0 --require-explicit-stream --native-only`.

Run `test-sg/swiglu_check` in the same isolated environment to exercise the
installed SDK, same-device foreign streams, workspace, rebindings, layout and
alias rejection. With the forward default option OFF in a standalone build,
use `test-sg/swiglu_check --variant-only` to verify explicit selection and
the absence of a competing forward default.

The test counts calls while forwarding to the real libopapi symbols. It compares
both outputs against a double-precision oracle and checks reduced outputs
against the vendor FP32 path on identical inputs. The two gradient kernels can
evaluate the derivative in a different FP32 order. For the fixed inputs only
adjacent storage values at a gate-gradient midpoint (within one FP32 step)
are accepted in that comparison. The value gradient and forward result must
match exactly. The separate BF16 fixture distinguishes intermediate rounding.
Timings use five warmups and 15 groups of ten plan runs on a single stream,
synchronized once per group. They measure submission and completion with
preallocated workspace, excluding allocation, input transfers and plan setup.
