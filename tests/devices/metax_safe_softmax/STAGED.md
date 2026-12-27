# Evaluating staged FP32 SafeSoftmax

This optional variant keeps one 4096-element FP32 numerator row in shared
memory. It reads the input once and writes the final output once. It reuses
the verified MACA Softmax input manifest, runtime block selection, BlockMax
and BlockSum. It preserves each lane's accumulation order and division.
The block vote distinguishes an entirely masked row from rows containing
NaNs, positive infinity or a finite minimum. It writes positive zero only
for the entirely masked case.

The ordinary default remains the composed SafeSoftmax. Building with
`INFINIOPS_METAX_STAGED_SAFE_SOFTMAX=ON` makes the ID
`metax.maca.safe_softmax.staged:<contract hash>` available for explicit
evaluation. Use the native MACA profile with the usual pinned Softmax inputs
and include the softmax, softmax_backward and safe_softmax packages.

For a C500 build, also set
`INFINIOPS_METAX_DEFAULT_STAGED_SAFE_SOFTMAX=ON` to install the composed
device default `metax.maca.safe_softmax.prefer_staged:<contract hash>`.
Both switches default to OFF. The second requires the first. Include the
SafeSoftmax package explicitly. No online race or tuning profile is needed.
A composed baseline is ineligible for automatic replacement.

The default prepares the ordinary Softmax child and checks its binding
on every submission. Only the zero-workspace `pilot.metax.softmax.0`
child on MetaX C500 with runtime version 3050 uses the staged kernel.
Other devices, runtime versions and child providers retain ordinary
Softmax followed by masked-row clearing. A missing or unsupported child
still rejects preparation. Errors propagate without retry. The default ID
identifies the policy. Confirm the actual kernel in a device trace.

Both explicit IDs keep their original behavior. Pin
`metax.maca.safe_softmax:<contract hash>` for the composed reference or
`metax.maca.safe_softmax.staged:<contract hash>` for the standalone kernel.
Rebuild with the default switch OFF and use matching consumers to revert.

The host test requires only a C++17 compiler. It exercises the same lane
routines on both complete supported shapes with an example CPU reduction
tree. Run from this directory.

```sh
c++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off host_staged.cc -o host_staged
./host_staged
```

For the device test configure this directory against that installed SDK with
`-DMETAX_TEST_STAGED=ON`. Add `-DMETAX_TEST_STAGED_DEFAULT=ON` only for the
staged-default SDK. That configuration checks the composed preference against
the explicitly pinned original ID. Expose exactly one device. Run the original
`metax_safe_softmax` and the new `metax_staged_safe_softmax`. The latter
compares both forward plans bitwise, consumes their saved
results at the original four-dimensional shape through SoftmaxBackward,
and checks every gradient, both inputs and the memory guards. Include the
shifted and stream-rebound pass. The row at index 8 retains an earlier
finite-output rounding counterexample. The CPU test cannot qualify the
device exponent, reduction tree, code generation or completion semantics.

Timing lines contain head count, pair, variant (0 original, 1 tested plan), and
microseconds including host call and stream synchronization. They measure
retained forward plans, with six warm-up pairs and 24 alternating pairs per
shape. Reject the entire timing file unless the final pass marker is present.
