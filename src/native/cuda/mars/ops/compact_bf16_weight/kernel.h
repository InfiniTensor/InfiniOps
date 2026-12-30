#pragma once
#include "base/compact_bf16_weight.h"
#include "decode.cuh"
#include "native/cuda/mars/runtime_.h"

namespace infini::ops {
namespace compact_bf16 {
namespace {
__global__ void encode(const Vec* src, Vec* dst, unsigned* status, int count) {
  int p = blockIdx.x * 512 + threadIdx.x;
  auto* meta = reinterpret_cast<unsigned*>(dst + 3 * count / 4);
  auto* raw = reinterpret_cast<Vec*>(meta + count / 4);
  __shared__ unsigned used;
  if (!threadIdx.x) used = 0;
  __syncthreads();
  unsigned tag = 0;
  Vec a[4];
#pragma unroll
  for (int r = 0; r < 4; r++) {
    Vec x = src[p + r * (count / 4)];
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
        id = 0;
      } else
        raw[blockIdx.x * 128 + id] = x;
      tag |= (128u + id) << (r * 8);
      a[r] = Vec{};
    } else {
      tag |= low << (r * 8);
#pragma unroll
      for (int j = 0; j < 4; j++) a[r][j] = unsigned(x[j]) - low * 0x00800080u;
    }
  }
  meta[p] = tag;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    unsigned d = a[3][j];
    a[0][j] |= (d & 0x000f000f) << 11;
    a[1][j] |= (d & 0x00f000f0) << 7;
    a[2][j] |= ((d & 0x07000700) << 3) | ((d & 0x80008000) >> 1);
  }
  int i = payload_index(p);
  dst[i] = a[0];
  dst[i + 64] = a[1];
  dst[i + 128] = a[2];
}
__global__ void verify(const Vec* src, const Vec* dst, unsigned* status,
                       int count) {
  int p = blockIdx.x * 256 + threadIdx.x;
  if (status[0]) return;
  Vec a[4];
  decode(dst, count, p, a);
#pragma unroll
  for (int r = 0; r < 4; r++) {
    Vec x = src[p + r * (count / 4)], z = a[r];
    if (x.x != z.x || x.y != z.y || x.z != z.z || x.w != z.w)
      atomicAdd(status + 1, 1u);
  }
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
    encode<<<count / 2048, 512, 0, s>>>(x, y, flag, count);
    verify<<<count / 1024, 256, 0, s>>>(x, y, flag, count);
    if (hcGetLastError() != hcSuccess)
      throw std::runtime_error("Cannot pack BF16 weight");
  }
};
}  // namespace infini::ops
