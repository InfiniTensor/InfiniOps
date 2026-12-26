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
and include the softmax, softmax_backward and safe_softmax packages. No online
selection or automatic deployment is requested.

The host test requires only a C++17 compiler. It exercises the same lane
routines on both complete supported shapes with an example CPU reduction
tree. Run from this directory.

```sh
c++ -std=c++17 -O2 -fno-fast-math -ffp-contract=off host_staged.cc -o host_staged
./host_staged
```

For the device test configure this directory against that installed SDK with
`-DMETAX_TEST_STAGED=ON`. Expose exactly one device. Run the original
`metax_safe_softmax` and the new `metax_staged_safe_softmax`. The latter
compares the default and explicit forward bitwise, consumes their saved
results at the original four-dimensional shape through SoftmaxBackward,
and checks every gradient, both inputs and the memory guards. Include the
shifted and stream-rebound pass. The row at index 8 retains an earlier
finite-output rounding counterexample. The CPU test cannot qualify the
device exponent, reduction tree, code generation or completion semantics.

Timing lines contain head count, pair, variant (0 default, 1 staged), and
microseconds including host call and stream synchronization. They measure
retained forward plans, with six warm-up pairs and 24 alternating pairs per
shape. Reject the entire timing file unless the final pass marker is present.
