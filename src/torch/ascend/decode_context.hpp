#pragma once

#include <ATen/ATen.h>

#include <cstdint>
#include <vector>
#include <functional>
#include <memory>

// Fixed-shape Ascend operators for the 310P Torch backend. These entry points
// are linked into libinfiniops and capture on the calling rank's NPU stream.
namespace infini::ops::ascend310p {
using T = at::Tensor;
struct Cache {
  T key, value;
};
struct Step {
  int b, t;
  bool prefill;
  T ix, c, s, mask, slots, blocks, lens, qlens, flash_mask;
};
void begin_rank();
enum DecodePlan { Standard, SmallBatch, LargeBatch };
void configure_decode(DecodePlan mode);
void sync_rank();
// Captured weights are immutable until the graph is destroyed. SmallBatch
// accepts FP16 on NPU 0. Dense [B,K] maps through [N,K] to [B,N]. Only the
// output projection can consume padded [B,40,96] attention, using 64 channels.
T gemm(T x, T w);
T rms(T x, T w);
// SmallBatch joint projection is fixed to [1 or 4,2560] x [1056,2560]^T.
// The two norms have 768 and 256 weights. Residual width is 2560.
std::vector<T> project_joint(T input, T joint, T qa, T ka);
T residual_rms(T x, T &res, T w);
Cache paged_cache(int b);
// Fused decode requires c and s to be the adjacent halves of a dense
// FP32 [B,1,32] tensor. Paged K and V must use separate NZ storage.
// Compressed positions are row-relative [0,256). Paged slots for row i
// are absolute [384*i,384*(i+1)). Graph errors are checked per replay.
T mla_attention(T q, T lat, T pe, T wkv, T wk, T wv, Cache &kv, const Step &p);

inline const at::Device npu(at::kPrivateUse1, 0);
inline T upload(T x) { return x.to(npu); }
inline T zeros(std::vector<int64_t> shape, at::ScalarType dtype) {
  return at::zeros(shape, at::device(npu).dtype(dtype));
}

extern thread_local DecodePlan plan;
bool IsModelWeight(const void* data, int64_t rows, int64_t columns);
T PreparedNz(T w);
T PackTiles(T w, int64_t batch, int64_t n, int64_t k, int nt, int kt);
T project(T x, T w, bool split_output);
T rotate(T x, T c, T s);
T batch_mm(T x, T y);
T SlotErrors();
void FinishSlots(const T &flags);
void LaunchGemv4(T x, T weight, T output, int blocks, int64_t k, int64_t n,
                 int nt);
inline void CheckTensor(const T &x, at::ScalarType type, at::IntArrayRef shape,
                        const char *name, bool contiguous = true) {
  TORCH_CHECK(x.defined() && x.device() == npu && x.scalar_type() == type &&
                  x.sizes().equals(shape) && (!contiguous || x.is_contiguous()),
              name, " has invalid device, dtype, shape or layout");
}

}  // namespace infini::ops::ascend310p
