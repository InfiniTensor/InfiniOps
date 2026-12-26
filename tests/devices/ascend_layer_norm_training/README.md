# Ascend910B2C LayerNorm training and backward

The AscendC leaves are independent online candidates. Include
`ascend/ascendc/ops` and the existing ACLNN training package. With a file
allowlist, include both `normalization/layer_norm_training/rows.cc` and
`normalization/layer_norm_backward/rows.cc`. The provider IDs are

- `ascend_vector.ascend.normalization.layer_norm_training.rows`
- `ascend_vector.ascend.normalization.layer_norm_backward.rows`

Immediate functional calls use the [online protocol](../../../docs/EXPERIMENTAL-TUNING.md)
when the default supports the binding and RT events and capture queries are
available. Set `INFINIOPS_ONLINE=0` before startup to disable sampling. The
standard ACLNN default admits BF16 and FP32. FP16 rows can be pinned explicitly.
A retained or cached Plan keeps its original choice. Explicit IDs bypass races.

Use contiguous rank 2 or 3, 1–8192 flattened rows, width 1–2048, an explicit
eager stream on the current Ascend910B2C context and RT 1.17.0. The contracts
check tensor alignment, disjoint writes, optional affine vectors, FP32 saved
statistics, epsilon and requested gradients. Drain or order the previous
stream before moving a plan within that context. The forward pass centers
before squaring and writes FP32 mean and reciprocal standard deviation.
Backward consumes those exact tensors. It accumulates in FP32 and uses an
ordered tree reduction across stripes. Floating-point reduction orders can
differ from ACLNN.

Forward uses no workspace. Backward with more than eight rows and parameter
gradients needs disjoint temporary storage. For each requested parameter,
reserve `min(rows,48) * round_up(width,64) * sizeof(float)` bytes, then add
31 bytes once for internal alignment. Use the plan's reported size. FP32
requires a workspace or allocator at preparation for this reduction. When
using an allocator, keep its storage alive through stream completion.

## Local tests

From the InfiniOps root, pass absolute paths to a matching InfiniRT checkout
and a fresh output directory.

```sh
t=tests/devices/ascend_layer_norm_training
"$t/host/run.sh" "$RT_SOURCE" "$OUT/host"
```

The test uses real contract and registration generators, both C++ leaves
and a synchronous CPU instruction model. It checks FP64 references, changed
saved statistics, aliases, tails, masks, workspace alignment and rebindings.
A scripted event clock drives the real immediate dispatch path against a
control with an analytic solution. It tests each winning direction and the
disabled case. Default sanitizers are `undefined,bounds`. Use
`SANITIZERS=address,undefined` on compatible hosts. This model cannot
validate hardware instruction semantics, synchronization or speed.

## Device tests

Source the CANN 9.1 environment. Set `RT_PREFIX` to the matching Ascend SDK,
`PINNED_OPS` to the original InfiniOps source at
`1ca4777610d77e9063fffdb975ab35da8466104d` and use a fresh absolute output
path and the same compiler ABI as InfiniRT.

```sh
t=tests/devices/ascend_layer_norm_training
"$t/device.sh" build "$OUT/asc-ln"
"$t/device.sh" run "$OUT/asc-ln" "$ORDINAL"
```

The consumer checks all four ACLNN/rows producer and consumer combinations
before timing full affine BF16 with all gradients. Each pair uses fixed
provider IDs, the same inputs, stream and preallocated workspace. It measures
Plan::run plus stream synchronization in microseconds, performs ten warmups
per plan and logs 51 alternating pairs under `device-<ordinal>.*`. These
measurements exclude selection, preparation and allocation.
