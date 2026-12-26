# MACA rank-eight LoRA

This optional source package implements the v1 frozen-weight contracts in
a target-local next registry. It is absent from the production profile.
Attach `providers/metax/maca/lora_linear` to the consuming target using
`infiniops_attach_provider`. The explicit policy ID for each direction is
`metax.maca.rank8.` followed by the contract key. A sole local provider
is inferred by `Registry::freeze`. In a mixed assembly keep the original
default and use an explicit policy for testing.

Require an explicit stream on the active primary context. Use the SDK
contract and provider support checks for both directions before selecting
a training path. Keep the existing chain if either direction misses.
Bind dense BF16 matrices, a finite FP32 scale, nonoverlapping writes,
and 16-byte aligned disjoint workspace of the size reported by each plan.
Forward saves z. Backward reads that z, needs 16 bytes per token, permits
omitting dx and never writes a W gradient. Order submissions before moving
a plan or its scratch across streams. The small-product domain is chosen
inside Ops. Do not replicate device or size checks in the caller.

Configure with the next Ops and RT SDK prefixes and the matching MACA
installation. Run on one isolated, idle device.

```sh
cmake -S tests/devices/metax_lora_linear -B build-lora \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=/opt/maca/mxgpu_llvm/bin/mxcc \
  -DInfiniRT_METAX_ROOT=/opt/maca -DCMAKE_PREFIX_PATH="$SDK;$RT"
cmake --build build-lora --parallel 2
ctest --test-dir build-lora -V
```

The test uses an independent host BF16 round-to-nearest-even reference.
It checks guard regions, every output, all input bits, rounding before
residual cancellation, tail blocks, nonfinite values, foreign streams,
null storage, aliases, short workspace and rebinding to offset views.
The large projection case includes an exact halfway rank-eight dx update.
