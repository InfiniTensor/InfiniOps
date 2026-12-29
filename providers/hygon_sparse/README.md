# HCU sparse prefill provider

Optional eager provider for DTK 26.04 and HCU PyTorch 2.11. Build from the
InfiniOps root in the serving container. The base build needs neither wheel.

```bash
GPU_ARCH=gfx936 bash providers/hygon_sparse/build.sh
export INFINI_HCU_SPARSE_LIBRARY="$PWD/libinfiniops_hcu_sparse.so"
python3 -m pytest -q -s tests/test_hygon_sparse_provider.py
```

Use the matching headers in the consumer. Rebuild after changing the wheels.
The tested gfx936 versions are LightOp 0.6.0 (e564f5) and FlashMLA 1.2.0
(1287a0); these are not stable ABIs.

- The index path takes BF16 Q [T,H,128] and weights [T,H]. It gathers
  request-major E2M1 keys with UE8M0 scales, using logical page maps and
  exclusive per-row ends. LightOp computes FP32 logits. Width must be a
  multiple of four. Invalid pages and the causal tail are masked to -inf.
  FP32 accumulation differs from a BF16-rounded reference near top-k ties.
  LightOp allocates its own result. The eager worker reuses a private PyTorch
  pool for index temporaries on its current device and stream. The pool grows
  geometrically without padding the scoring problem. Its cached segments
  count toward device memory until the worker exits or switches streams.
  This reduces segment churn; it is not a hard limit on workspace size.
- The attention path uses a BF16 bank [local + T*k,1,512], int32 joint indices
  [T,1,count], FP32 per-head sinks and BF16 Q/output [T,H,512]. The caller
  owns the scratch tail. Selected physical rows use E2M1 with E4M3 scales
  per 16 elements. Repeated rows share one unpacked destination; the last
  k index columns are rewritten in place. Local-only calls set k=0.
- LightOp is linked via C++. FlashMLA exposes sparse_prefill_fwd through
  PyBind in this wheel, so the process must have an initialized CPython
  interpreter and PyTorch. Do not hold the GIL while waiting on workers.
  Tensor data stays on the supplied HIP stream. Do not use during graph
  recording; both paths allocate temporary tensors.
