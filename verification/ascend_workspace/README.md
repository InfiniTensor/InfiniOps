# Ascend Release workspace checks

Build against the verified original InfiniOps source at
`1ca4777610d77e9063fffdb975ab35da8466104d`. The host tests use fake ACL
and exercise both the repository header and the overlay staged by CMake.

```sh
cmake -S verification/ascend_workspace -B build/ascend-workspace \
  -DCMAKE_BUILD_TYPE=Release \
  -DASCEND_WORKSPACE_PINNED_SOURCE=/path/to/fixed/InfiniOps/src
cmake --build build/ascend-workspace
ctest --test-dir build/ascend-workspace --output-on-failure
```

The tests force `NDEBUG` and cover allocation failure, a null allocation,
recoverable stream and free failures, retry, context isolation, and optional
RI support. They check that the pinned pool keeps its geometric growth and
asynchronous retention, while the F43 pool synchronizes before releasing an
old allocation. Neither policy synchronizes on a hit.

For the device fixture, also configure `ASCEND_WORKSPACE_CANN` with the real
toolkit and make the driver libraries available to the linker and loader.
Run `build/ascend-workspace/ascend_workspace_graph <device-ordinal>` on an
idle device. It checks default-stream eager access, warmed nonzero and
zero-workspace RI capture, capture-time growth rejection, and serialized
graph replay alternating with eager execution after the pool grows.
It also destroys both pool types after CANN teardown.
The capture check uses a single CANN context and stream for serialized eager
submission and replay.

For the frozen RMSNorm slot 0, also enable
`ASCEND_WORKSPACE_TEST_F43_RMS` and set `CMAKE_PREFIX_PATH` to the installed
InfiniTensor Ascend InfiniOps and matching InfiniRT SDKs. Use the matching
SDK compiler ABI and CANN operator packages. Run
`build/ascend-workspace/ascend_workspace_f43_rms_graph <device-ordinal>`.
It warms a 2×64 FP32 RMSNorm, captures that call, runs a 128×64 eager RMSNorm
to grow the `rstd` workspace and clears the small output before each of two
replays. The fixture checks both shapes against the reference.

## Observed results

The Release fault suite passed with and without the RI entry point. On
910B2C with CANN 8.2 RC1, both real ACL pool paths retained the captured
generation after eager growth, and the frozen RMSNorm fixture passed.
The archived InfiniTensor compute scenario passed Graph and eager runs with
identical output digests across 100 iterations. The Graph run recorded
20 captures and 80 replays.

The supplementary standalone F43 protocol reported the same five storage
mismatches with the original and patched F43 workspace headers under
identical conditions. These were the FP32 and INT32 Add, Mul, Cat and Matmul
cases. All four standalone RMSNorm cases passed in both builds. The tested
capture scope is one context and stream with serialized execution.
