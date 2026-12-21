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

## Ordered C++ graph chains

`peer_rms::RegisterDeferred(group, rank, signals)` creates a second handle
for a chain of peer RMS operations. Use exactly the same rank, group and
signal allocation as the ordinary handle. All ranks must select the same
mode and row count for each call. Submit the entire chain in the same
order on one ordered stream per rank.

A deferred call omits the exit barrier. The input projection must remain
live and immutable until the *next* peer RMS operation finishes on that
stream. Its entry barrier establishes that every peer has finished the
preceding remote reads. For example, alternate between two projection
buffers and issue their writes on the same stream. End each chain with
the ordinary handle so the last input can safely be reused even if the
next graph has a different row count. Keep both handles and the signal
storage alive across all replays. Standalone callers should continue to
use `Register`.

The native regression compares both outputs of all seven calls in a
chain against the ordinary implementation, including consecutive graph
replays with different inputs and changes of batch size. Run with eight
idle Moore devices after installing the matching Moore SDK build. Set
`JSON_INCLUDE` to the directory containing `nlohmann/json.hpp`.

```bash
mcc -std=c++17 -O2 --cuda-gpu-arch=mp_31 \
    -I"$INFINI_ROOT/include" -I"$JSON_INCLUDE" \
    tests/native/moore_peer_rms/deferred.mu -o /tmp/peer_rms_deferred \
    -L"$INFINI_ROOT/lib" -linfiniops -linfinirt -lmusart -lpthread
LD_LIBRARY_PATH="$INFINI_ROOT/lib:${LD_LIBRARY_PATH:-}" timeout 90 /tmp/peer_rms_deferred
```
