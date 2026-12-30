#pragma once
#include "base/compact_bf16_weight.h"
#include "decode.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {
namespace compact_bf16 {
namespace {
__global__ void encode(const Vec* src, Vec* dst, unsigned* status, int count) {
  int i = blockIdx.x * 2048 + threadIdx.x;
  auto* lo = reinterpret_cast<Pair*>(dst);
  auto* hi = reinterpret_cast<unsigned*>(lo + count);
  auto* meta = reinterpret_cast<unsigned char*>(hi + count);
  auto* raw = reinterpret_cast<Vec*>(meta + count);
  __shared__ unsigned used;
  if (!threadIdx.x) used = 0;
  __syncthreads();
  for (int v = 0; v < 8; v++, i += 256) {
    Vec x = src[i];
    unsigned high = 0, low = 255;
#pragma unroll
    for (int j = 0; j < 8; j++) {
      unsigned e = (unsigned(x[j / 2]) >> (7 + (j % 2) * 16)) & 255;
      high = e > high ? e : high;
      low = e < low ? e : low;
    }
    if (high - low > 15 || low >= 128) {
      unsigned id = atomicAdd(&used, 1u);
      if (id >= 128) {
        atomicAdd(status, 1u);
        meta[i] = 0;
      } else {
        raw[blockIdx.x * 128 + id] = x;
        meta[i] = 128 + id;
      }
      lo[i] = Pair{};
      hi[i] = 0;
    } else {
      meta[i] = low;
      unsigned shift = low * 0x00800080;
      unsigned d = unsigned(x.w) - shift;
      Pair p;
      p.x = (unsigned(x.x) - shift) | ((d & 0x000f000f) << 11);
      p.y = (unsigned(x.y) - shift) | ((d & 0x00f000f0) << 7);
      lo[i] = p;
      hi[i] = (unsigned(x.z) - shift) | ((d & 0x07000700) << 3) |
              ((d & 0x80008000) >> 1);
    }
  }
}
__global__ void verify(const Vec* src, const Vec* dst, unsigned* status,
                       int count) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (status[0]) return;
  Vec x = src[i], z = decode(dst, count, i);
  if (x.x != z.x || x.y != z.y || x.z != z.z || x.w != z.w)
    atomicAdd(status + 1, 1u);
}
}  // namespace
}  // namespace compact_bf16
template <>
class Operator<CompactBf16Weight, Device::Type::kMars> final
    : public CompactBf16Weight {
 public:
  using CompactBf16Weight::CompactBf16Weight;
  void operator()(const Tensor tiles, Tensor packed,
                  Tensor status) const override {
    using namespace compact_bf16;
    auto s = static_cast<hcStream_t>(stream_);
    int count = tiles.numel() / 8;
    const auto* x = static_cast<const Vec*>(tiles.data());
    auto* y = static_cast<Vec*>(packed.data());
    auto* flag = static_cast<unsigned*>(status.data());
    if (hcMemsetAsync(flag, 0, 8, s) != hcSuccess)
      throw std::runtime_error("Cannot reset BF16 pack status");
    encode<<<count / 2048, 256, 0, s>>>(x, y, flag, count);
    verify<<<count / 256, 256, 0, s>>>(x, y, flag, count);
    if (hcGetLastError() != hcSuccess)
      throw std::runtime_error("Cannot pack BF16 weight");
  }
};
}  // namespace infini::ops
