#pragma once
#include "samples.h"
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#include <random>
namespace {
struct RowControls {
  Size source[64];
  int k[64];
  double p[64];
};
__global__ void nucleus(Floating x, View dst, View ids, RowControls params, Size first,
                        bool wide, bool k_first, unsigned long long seed, Size offset) {
  __shared__ double values[1024];
  __shared__ int order[1024];
  const Size i = first + blockIdx.x;
  const Size row = !ids.ptr ? params.source[blockIdx.x] :
                   wide ? Size(ids.at<long long>(i)) : Size(ids.at<int>(i));
  if (row >= x.sizes[0]) return;
  const int n = int(x.sizes[1]);
  int size = 1;
  while (size < n) size *= 2;
  for (int j = threadIdx.x; j < size; j += blockDim.x) {
    order[j] = j;
    const Size pos = row * n + j;
    values[j] = j >= n ? -INFINITY : x.storage == Floating::F64 ? x.at<double>(pos) : x.read(pos);
  }
  __syncthreads();
  for (int width = 2; width <= size; width *= 2)
    for (int stride = width / 2; stride; stride >>= 1) {
      for (int j = threadIdx.x; j < size; j += blockDim.x) {
        const int other = j ^ stride;
        if (other <= j) continue;
        const bool before = values[j] > values[other] ||
                            (values[j] == values[other] && order[j] < order[other]);
        if (before == bool(j & width)) {
          const double v = values[j]; values[j] = values[other]; values[other] = v;
          const int idx = order[j]; order[j] = order[other]; order[other] = idx;
        }
      }
      __syncthreads();
    }
  if (threadIdx.x) return;
  const int k = params.k[blockIdx.x];
  const double peak = values[0];
  double total = 0;
  for (int j = 0; j < (k_first ? k : n); ++j) {
    values[j] = values[j] == peak ? 1.0 : exp(values[j] - peak);
    total += values[j];
  }
  const double threshold = total * params.p[blockIdx.x];
  double mass = 0;
  int used = 0;
  do { mass += values[used++]; } while (used < k && mass < threshold);
  double pick = unit(seed, offset + i) * mass;
  int token = 0;
  while (token + 1 < used && pick >= values[token]) pick -= values[token++];
  if (wide) dst.at<long long>(i) = order[token];
  else dst.at<int>(i) = order[token];
}
struct Native final : sdk::Implementation<contracts::TopKTopPSamplingFromLogits> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!current(ctx.device.index()) || a.logits.size(1) > 1024 ||
        (a.top_p.dtype() != DataType::kFloat32 && a.top_p.dtype() != DataType::kFloat64))
      return Support::No("shared-memory sampler requires at most 1024 tokens and FP32/64 controls");
    return Support::Yes();
  }
  static Size index(const Tensor &x, Size i) {
    i *= x.stride(0);
    return x.dtype() == DataType::kInt32 ? Size(static_cast<const int *>(x.data())[i]) :
                                          Size(static_cast<const int64_t *>(x.data())[i]);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    const bool host = a.indices && a.indices->device().type() == Device::Type::kCpu;
    if (host) for (Size i = 0; i < a.out.numel(); ++i)
      if (index(*a.indices, i) >= a.logits.size(0)) throw std::out_of_range("sampling row");
    const auto seed = a.seed ? static_cast<uint64_t>(*a.seed) : uint64_t(std::random_device{}());
    for (Size first = 0; first < a.out.numel(); first += 64) {
      RowControls p{};
      const auto count = std::min<Size>(64, a.out.numel()-first);
      for (Size j = 0; j < count; ++j) {
        const Size i = first + j;
        p.source[j] = host ? index(*a.indices, i) : i;
        const auto k = index(a.top_k, i);
        p.k[j] = int(k && k < a.logits.size(1) ? k : a.logits.size(1));
        const Size l = i * a.top_p.stride(0);
        const double prob = a.top_p.dtype() == DataType::kFloat32 ?
            static_cast<const float *>(a.top_p.data())[l] : static_cast<const double *>(a.top_p.data())[l];
        p.p[j] = prob > 0 && prob < 1 ? prob : 1;
      }
      nucleus<<<count,128,0,static_cast<Stream>(ctx.stream)>>>(Floating(a.logits), View(a.out),
          host ? View{} : View(a.indices), p, first, a.out.dtype() == DataType::kInt64,
          v.top_k_first, seed, a.offset.value_or(0));
      check_launch();
    }
  }
};
} // namespace
