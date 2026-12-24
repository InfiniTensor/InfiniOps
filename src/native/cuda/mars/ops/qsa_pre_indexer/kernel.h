#ifndef INFINI_OPS_MARS_QSA_PRE_INDEXER_KERNEL_H_
#define INFINI_OPS_MARS_QSA_PRE_INDEXER_KERNEL_H_

#include <cmath>

#include "base/qsa_pre_indexer.h"
#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {

namespace mars_qsa_pre {
using Bf = __hpcc_bfloat16;
struct Params {
  const Bf *q, *k, *trig, *qw, *kw;
  const int64_t *pos, *slots, *logical, *compressed;
  const int *table, *starts, *work;
  Bf *out, *state, *cache;
  int64_t rows, requests, pages, ring, width, capacity, columns, work_count,
      trig_rows;
  int64_t h, w;
  bool axes, save_pos;
  float eps;
};

static __global__ void Prepare(Params p) {
  const int64_t d = threadIdx.x, job = blockIdx.x;
  const bool key = job < p.work_count;
  int64_t begin = 0, end = 0, group = 0;
  int64_t coords[3] = {};
  Bf* dest = nullptr;
  float x = 0.f;
  if (!key) {
    const auto head = job - p.work_count;
    for (int a = 0; a < 3; ++a)
      coords[a] = p.pos[(p.axes ? a * p.rows : 0) + head / 4];
    dest = p.out + head * 128;
    x = __bfloat162float(p.q[head * 128 + d]);
  } else {
    const int64_t b = p.work[2 * job];
    group = p.work[2 * job + 1];
    if (b < 0 || b >= p.requests || group < 0) return;
    begin = p.starts[b];
    end = p.starts[b + 1];
    if (begin < 0 || begin >= end || end > p.rows) return;
    const auto last = p.logical[end - 1];
    if (last < end - begin - 1 || last > INT_MAX) return;
    const int64_t start = last - (end - begin - 1);
    const auto first = (start / 4 + group) * 4;
    const auto row = begin + first - start;
    const auto slot = row + 3 < end ? p.compressed[row + 3] : -1;
    if (slot >= 0 && slot < p.capacity) {
      dest = p.cache + slot * 128;
      const int64_t page = p.table[b * p.columns];
      const bool valid = page >= 0 && page < p.pages;
      for (int j = 0; j < 4; ++j) {
        if (row + j >= begin)
          x += __bfloat162float(p.k[(row + j) * 128 + d]);
        else if (valid)
          x += __bfloat162float(
              p.state[(page * p.ring + (first + j) % p.ring) * p.width + d]);
      }
      x = __bfloat162float(__float2bfloat16(x * 0.25f));
      for (int a = 0; a < 3; ++a) {
        coords[a] = first;
        if (p.save_pos) {
          if (row >= begin)
            coords[a] = p.pos[(p.axes ? a * p.rows : 0) + row];
          else if (valid)
            coords[a] = reinterpret_cast<const int64_t*>(
                p.state + (page * p.ring + first % p.ring) * p.width + 128)[a];
          else
            coords[a] = 0;
        }
      }
    }
  }
  __shared__ float buf[128];
  if (dest) {
    buf[d] = x * x;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
      if (d < stride) buf[d] += buf[d + stride];
      __syncthreads();
    }
    const float scale = rsqrtf(buf[0] / 128.f + p.eps);
    __syncthreads();
    const float delta = __bfloat162float((key ? p.kw : p.qw)[d]);
    buf[d] = __bfloat162float(__float2bfloat16(x * scale * (1.f + delta)));
    __syncthreads();
    float y = buf[d];
    if (d < 64) {
      const int pair = d % 32;
      int axis = 0;
      if (pair % 3 == 1 && pair <= 3 * p.h) axis = 1;
      if (pair % 3 == 2 && pair <= 3 * p.w) axis = 2;
      const auto position = coords[axis];
      if (position >= 0 && position < p.trig_rows) {
        auto trig = p.trig + position * 64 + pair;
        y = y * __bfloat162float(trig[0]) +
            (d < 32 ? -1.f : 1.f) * buf[d ^ 32] * __bfloat162float(trig[32]);
      } else
        y = 0.f;
    }
    dest[d] = __float2bfloat16(y);
  }
  // Only group zero can need keys from before this chunk. Commit its
  // retained suffix after all lanes have finished reading those keys.
  if (key && !group) {
    __syncthreads();
    for (auto r = end - p.ring > begin ? end - p.ring : begin; r < end; ++r) {
      const auto slot = p.slots[r];
      if (slot < 0 || slot >= p.pages * p.ring) continue;
      auto target = p.state + slot * p.width;
      target[d] = p.k[r * 128 + d];
      if (p.save_pos && d < 3)
        reinterpret_cast<int64_t*>(target + 128)[d] =
            p.pos[(p.axes ? d * p.rows : 0) + r];
    }
  }
}
}  // namespace mars_qsa_pre

template <>
class Operator<QsaPreIndexer, Device::Type::kMars> : public QsaPreIndexer {
 public:
  using QsaPreIndexer::QsaPreIndexer;
  bool capture_safe() const override { return true; }

  void operator()(const Tensor q, const Tensor k, const Tensor positions,
                  const Tensor cos_sin_cache, const Tensor q_norm_weight,
                  const Tensor k_norm_weight, const Tensor state_slots,
                  const Tensor state_block_table, const Tensor query_start_loc,
                  const Tensor logical_positions, const Tensor compressed_slots,
                  const Tensor k_work_metadata, float eps,
                  int64_t compress_ratio,
                  std::optional<std::vector<int64_t>> mrope_section,
                  std::optional<int64_t> rope_pos_offset, Tensor q_out,
                  Tensor state_cache, Tensor compressed_cache) const override {
    const auto stream =
        static_cast<Runtime<Device::Type::kMars>::Stream>(stream_);
    if (!q.size(0)) return;
    using mars_qsa_pre::Bf;
    auto bf = [](const Tensor& t) { return static_cast<const Bf*>(t.data()); };
    auto i64 = [](const Tensor& t) {
      return static_cast<const int64_t*>(t.data());
    };
    auto i32 = [](const Tensor& t) {
      return static_cast<const int*>(t.data());
    };
    auto dim = [](const Tensor& t, int i) {
      return static_cast<int64_t>(t.size(i));
    };
    mars_qsa_pre::Params p{bf(q),
                           bf(k),
                           bf(cos_sin_cache),
                           bf(q_norm_weight),
                           bf(k_norm_weight),
                           i64(positions),
                           i64(state_slots),
                           i64(logical_positions),
                           i64(compressed_slots),
                           i32(state_block_table),
                           i32(query_start_loc),
                           i32(k_work_metadata),
                           static_cast<Bf*>(q_out.data()),
                           static_cast<Bf*>(state_cache.data()),
                           static_cast<Bf*>(compressed_cache.data()),
                           dim(q, 0),
                           dim(query_start_loc, 0) - 1,
                           dim(state_cache, 0),
                           dim(state_cache, 1),
                           dim(state_cache, 3),
                           dim(compressed_cache, 0) * dim(compressed_cache, 1),
                           dim(state_block_table, 1),
                           dim(k_work_metadata, 0),
                           dim(cos_sin_cache, 0),
                           mrope_section ? (*mrope_section)[1] : 0,
                           mrope_section ? (*mrope_section)[2] : 0,
                           positions.ndim() == 2,
                           rope_pos_offset.has_value(),
                           eps};
    mars_qsa_pre::Prepare<<<p.work_count + p.rows * 4, 128, 0, stream>>>(p);
  }
};

}  // namespace infini::ops

#endif  // INFINI_OPS_MARS_QSA_PRE_INDEXER_KERNEL_H_
