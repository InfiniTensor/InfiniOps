#ifndef INFINI_OPS_MARS_QSA_COMPRESS_GROUPS_WITH_RATIO_KERNEL_H_
#define INFINI_OPS_MARS_QSA_COMPRESS_GROUPS_WITH_RATIO_KERNEL_H_

#include "base/qsa_compress_groups_with_ratio.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {

namespace mars_qsa_compress {
using Bf = __hpcc_bfloat16;
struct Indices {
  const void* ptr;
  bool wide;
  __device__ int64_t operator[](int64_t i) const {
    return wide ? static_cast<const int64_t*>(ptr)[i]
                : static_cast<const int*>(ptr)[i];
  }
};
static __global__ void Pool(const Bf* raw, const int64_t* pos, const Bf* state,
                            const int64_t* rope, Indices table, Indices req,
                            Indices starts, Indices logical, Indices slots,
                            int64_t ratio, Bf* pooled, int64_t* first,
                            int64_t requests, int64_t pages, int64_t size,
                            int64_t cols, int64_t rs, int64_t ps, int64_t pd,
                            int64_t sb, int64_t st, int64_t rb, int64_t rt,
                            int64_t rd) {
  const int64_t r = blockIdx.x, d = threadIdx.x, b = req[r], end = logical[r];
  const bool live = b >= 0 && b < requests && starts[b] >= 0 &&
                    r >= starts[b] && r < starts[b + 1] && end >= ratio - 1 &&
                    slots[r] >= 0;
  const auto page = live ? table[b * cols] : -1;
  const auto start = live ? starts[b] : 0;
  const auto base = live ? end - (ratio - 1) : 0;
  const auto row = r - (ratio - 1);
  float sum = 0;
  if (live) {
    for (int64_t j = 0; j < ratio; ++j) {
      if (row + j >= start)
        sum += __bfloat162float(raw[(row + j) * rs + d]);
      else if (page >= 0 && page < pages)
        sum += __bfloat162float(state[page * sb + (base + j) % size * st + d]);
    }
  }
  pooled[r * 128 + d] = __float2bfloat16(sum / ratio);
  if (d < 3) {
    int64_t value = base;
    if (live && rope) {
      if (row >= start)
        value = pos[row * ps + d * pd];
      else
        value = page >= 0 && page < pages
                    ? rope[page * rb + base % size * rt + d * rd]
                    : 0;
    }
    first[r * 3 + d] = value;
  }
}
}  // namespace mars_qsa_compress

template <>
class Operator<QsaCompressGroupsWithRatio, Device::Type::kMars>
    : public QsaCompressGroupsWithRatio {
 public:
  using QsaCompressGroupsWithRatio::QsaCompressGroupsWithRatio;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor raw_keys, const Tensor raw_positions,
                  const Tensor compressor_state_cache,
                  const Tensor compressor_state_block_table,
                  const Tensor token_to_req, const Tensor query_start_loc,
                  const Tensor logical_positions, const Tensor compressed_slots,
                  std::optional<Tensor> rope_cache, int64_t compress_ratio,
                  Tensor pooled, Tensor first_positions) const override {
    const auto stream =
        static_cast<Runtime<Device::Type::kMars>::Stream>(stream_);
    using mars_qsa_compress::Bf;
    auto idx = [](const Tensor& t) {
      return mars_qsa_compress::Indices{t.data(),
                                        t.dtype() == DataType::kInt64};
    };
    if (!token_to_req.numel()) return;
    const auto& s = compressor_state_cache;
    mars_qsa_compress::Pool<<<token_to_req.numel(), 128, 0, stream>>>(
        static_cast<const Bf*>(raw_keys.data()),
        static_cast<const int64_t*>(raw_positions.data()),
        static_cast<const Bf*>(s.data()),
        rope_cache ? static_cast<const int64_t*>(rope_cache->data()) : nullptr,
        idx(compressor_state_block_table), idx(token_to_req),
        idx(query_start_loc), idx(logical_positions), idx(compressed_slots),
        compress_ratio, static_cast<Bf*>(pooled.data()),
        static_cast<int64_t*>(first_positions.data()),
        query_start_loc.numel() - 1, s.size(0), s.size(1),
        compressor_state_block_table.size(1), raw_keys.stride(0),
        raw_positions.stride(0), raw_positions.stride(2), s.stride(0),
        s.stride(1), rope_cache ? rope_cache->stride(0) : 0,
        rope_cache ? rope_cache->stride(1) : 0,
        rope_cache ? rope_cache->stride(3) : 0);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_QSA_COMPRESS_GROUPS_WITH_RATIO_KERNEL_H_
