# Tensor-parallel residual RMS normalization

The contract follows vllm_musa 0.1.28 in
`vllm_musa/fused_allreduce_rmsnorm_ops.py` lines 201–215
(SHA256 `2e54054eeb911da68da8751277dbe4dd0d5f1d939e6ef06e3ab323be3bb6d105`).
The consumer in `_inductor/musa_allreduce_rms_fusion.py` lines 205–215
unpacks the normalized output before the updated residual.

```python
def musa_fused_allreduce_residual_rms_norm_no_raw(
    input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
    eps: float, comm_id: int,
) -> tuple[torch.Tensor, torch.Tensor]: ...
```

`MusaFusedAllreduceResidualRmsNormNoRaw` preserves the three read-only
tensor inputs, FP32 epsilon and signed 64-bit communicator handle. The
two caller-owned output buffers follow in return order. Neither output
aliases an input or the other output. The raw sum is internal.

Moore implementation 0 requires contiguous, 16-byte aligned BF16
activations and residuals of shape [4, 8192] or [16, 8192], a BF16 scale [8192],
and eight ranks in one process with native atomic peer access enabled.
Each rank registers a dedicated zeroed signal tensor before capture via
`peer_rms::Register`. Keep this tensor and the returned handle alive until
the last replay finishes. Submit all ranks concurrently in identical order
on one ordered stream per rank. Do not replay the same group concurrently.
Communicator handles are process local. No vendor framework is loaded.

The peer sum is accumulated in FP32 in rank order, rounded to BF16,
added to the residual and rounded again. The RMS reduction preserves the
logical lane order of the unfused Moore implementation.

For Python, provision eight zeroed contiguous int32 signal tensors of
768 elements each on distinct devices and synchronize their initialization.
Construct `infini.ops.PeerRmsGroup(signals)` once, then use
`group.comm_id(rank)` on the corresponding worker thread. The group
retains the Python tensors. Keep it alive through stream synchronization.
Pass the current device stream to the generated function and synchronize
the stream before inspecting outputs or destroying the communicator.
