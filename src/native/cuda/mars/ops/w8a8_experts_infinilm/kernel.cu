#include "native/cuda/mars/ops/mars_moe.cuh"
#include "native/cuda/mars/ops/moe_align_block_size/align.cuh"
#include "native/cuda/mars/ops/w8a8_experts_infinilm/kernel.h"

namespace infini::ops {
namespace {
template <bool Gate>
__global__ void Quantize(const B* src, signed char* dst, float* scales,
                         int width) {
  if (width == (Gate ? 192 : 4096)) {
    constexpr int items = Gate ? 1 : 16;
    __shared__ float max_warp[8];
    const int row = blockIdx.x, t = threadIdx.x;
    const B* in = src + row * width * (Gate ? 2 : 1);
    float v[items], mx = 0;
#pragma unroll
    for (int j = 0; j < items; j++) {
      int i = t + j * 256;
      float a = i < width ? __bfloat162float(in[i]) : 0;
      if constexpr (Gate) {
        if (i < width)
          a = a / (1.f + expf(-a)) * __bfloat162float(in[width + i]);
      }
      v[j] = a;
      mx = fmaxf(mx, fabsf(a));
    }
#pragma unroll
    for (int j = 16; j; j >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, j, 32));
    if (!(t & 31)) max_warp[t / 32] = mx;
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; j++) mx = fmaxf(mx, max_warp[j]);
    const float scale = mx > 0 ? mx / 127.f : 1.f;
    if (!t) scales[row] = scale;
#pragma unroll
    for (int j = 0; j < items; j++) {
      int i = t + j * 256;
      if (i < width)
        dst[row * width + i] = static_cast<signed char>(
            nearbyintf(fminf(127.f, fmaxf(-127.f, v[j] / scale))));
    }
    return;
  }
  __shared__ float maxima[256];
  const int row = blockIdx.x, t = threadIdx.x;
  src += row * width * (Gate ? 2 : 1);
  auto value = [&](int i) {
    float v = __bfloat162float(src[i]);
    if constexpr (Gate)
      v = v / (1.f + expf(-v)) * __bfloat162float(src[width + i]);
    return v;
  };
  float vmax = 0.f;
  for (int i = t; i < width; i += 256) vmax = fmaxf(vmax, fabsf(value(i)));
  maxima[t] = vmax;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (t < stride) maxima[t] = fmaxf(maxima[t], maxima[t + stride]);
    __syncthreads();
  }
  const float scale = maxima[0] > 0 ? maxima[0] / 127.f : 1.f;
  if (!t) scales[row] = scale;
  for (int i = t; i < width; i += 256)
    dst[row * width + i] = static_cast<signed char>(
        nearbyintf(fminf(127.f, fmaxf(-127.f, value(i) / scale))));
}
}  // namespace

size_t Operator<W8a8ExpertsInfinilm,
                Device::Type::kMars>::workspace_size_in_bytes() const {
  size_t pairs = metadata_[2].numel(), e = metadata_[3].size(0);
  size_t m = metadata_[5].size(2), d = metadata_[0].size(1);
  return Align(2 * pairs * std::max(d, 2 * m)) +
         Align(std::max(metadata_[0].numel(), pairs * m)) + Align(4 * pairs) +
         4 * (pairs + e * 255 + pairs + e + 1);
}

void Operator<W8a8ExpertsInfinilm, Device::Type::kMars>::operator()(
    const Tensor x, const Tensor weights, const Tensor ids, const Tensor up,
    const Tensor us, const Tensor down, const Tensor ds, double limit,
    const std::optional<double> scale, Tensor out) const {
  using namespace moe_detail;
  Require(scale && *scale == 1.0 && limit == std::numeric_limits<float>::max());
  Same(metadata_, {x, weights, ids, up, us, down, ds, out});
  Views({out, x, weights, ids, up, us, down, ds}, 1);
  Workspace(workspace_, workspace_size_in_bytes_, workspace_size_in_bytes(),
            {out, x, weights, ids, up, us, down, ds});
  auto stream = static_cast<hcStream_t>(stream_);
  int e = up.size(0), d = x.size(1), m = down.size(2);
  int n = ids.size(0), k = ids.size(1), pairs = ids.numel();
  auto* tmp = static_cast<B*>(workspace_);
  auto* codes = reinterpret_cast<signed char*>(
      tmp + Align(2ULL * pairs * std::max(d, 2 * m)) / 2);
  auto* scales =
      reinterpret_cast<float*>(codes + Align(std::max(n * d, pairs * m)));
  auto* order = reinterpret_cast<int*>(scales + Align(4ULL * pairs) / 4);
  auto* groups = order + pairs + e * 255;
  auto* count = groups + pairs + e;
  int previous = 0;
  auto project = [&](const Tensor& w, const Tensor& s, int top, bool last) {
    Gemm gemm(pairs / top, w.size(1), w.size(2), e, top, true);
    auto attr = [&](auto key, auto val) {
      checked(hctlassExDescSetAttribute(gemm, key, &val, sizeof(val)));
    };
    attr(HCTLASS_EX_DESC_GROUP_SIZE, -1);
    attr(HCTLASS_EX_DESC_A_SCALE_POINTER, scales);
    attr(HCTLASS_EX_DESC_B_SCALE_POINTER, s.data());
    attr(HCTLASS_EX_DESC_A_SCALE_TYPE, HCTLASS_EX_DATATYPE_FP32);
    attr(HCTLASS_EX_DESC_B_SCALE_TYPE, HCTLASS_EX_DATATYPE_FP32);
    int tile = gemm.tile(top);
    int capacity = pairs + std::min(e, pairs) * (tile - 1);
    if (previous != tile) {
      if (e == 128 && pairs <= (1 << 20)) {
        mars_moe::Align128<<<1, 256, 0, stream>>>(
            static_cast<const int*>(ids.data()), order, groups, count, pairs,
            tile, capacity, (capacity + tile - 1) / tile);
      } else {
        moe_align_block_size_detail::MoeAlignBlockSizeKernel<
            Device::Type::kMars><<<1, 256, e * sizeof(int), stream>>>(
            static_cast<const int*>(ids.data()), nullptr, order, groups, count,
            pairs, e, tile, capacity, (capacity + tile - 1) / tile, 0);
      }
      previous = tile;
    }
    Owner<hctlassExFuseMoeDesc_t, hctlassExFuseMoeDescDestroy> desc;
    checked(hctlassExFuseMoeDescCreate(&desc.h, weights.data(), order, groups,
                                       count, capacity, top, last));
    hctlassExFuseMoeGemmAlgo_t algo = HCTLASS_EX_FUSE_MOE_ALGO_DEFAULT;
    checked(hctlassExFuseMoeGemmBasic(context(), gemm, codes, gemm.a, w.data(),
                                      gemm.b, tmp, gemm.c, desc, &algo, nullptr,
                                      0, stream));
  };
  Quantize<false><<<n, 256, 0, stream>>>(static_cast<const B*>(x.data()), codes,
                                         scales, d);
  project(up, us, k, false);
  Quantize<true><<<pairs, 256, 0, stream>>>(tmp, codes, scales, m);
  project(down, ds, 1, true);
  Reduce<<<(n * d + 255) / 256, 256, 0, stream>>>(
      tmp, static_cast<B*>(out.data()), d, k, n * d);
}
}  // namespace infini::ops
