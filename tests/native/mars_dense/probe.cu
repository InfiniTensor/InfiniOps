#include "native/cuda/mars/ops/fused_bias_rope_cache/kernel.h"
#include "native/cuda/mars/ops/i8_gemm/kernel.cu"
#include "native/cuda/mars/ops/per_channel_quant_i8/kernel.cu"
using namespace infini::ops;
extern "C" int check(size_t n, void** p, void* stream, int hnd) try {
  constexpr auto dev = Device::Type::kMars;
  Device gpu(dev, 0);
  auto bf = DataType::kBFloat16;
  using T = infini::ops::Tensor;
  T q(p[0], {n, 8, 128}, bf, gpu), k(p[1], {n, 8, 128}, bf, gpu),
      v(p[2], {n, 8, 128}, bf, gpu);
  T bias(p[3], {3072}, bf, gpu), pos(p[4], {n}, DataType::kInt64, gpu),
      cs(p[5], {256, 128}, bf, gpu), sl(p[6], {n}, DataType::kInt64, gpu);
  T::Strides strides = hnd ? T::Strides{262144, 128, 32768, 1}
                           : T::Strides{262144, 1024, 128, 1};
  T kc(p[7], {2, 256, 8, 128}, bf, gpu, strides),
      vc(p[8], kc.shape(), bf, gpu, strides);
  Operator<FusedBiasRopeCache, dev> fused(q, k, v, bias, pos, cs, sl, kc, vc);
  fused.set_stream(stream);
  fused(q, k, v, bias, pos, cs, sl, kc, vc);
  T x(p[9], {n, 8192}, bf, gpu), a(p[10], x.shape(), DataType::kInt8, gpu),
      as(p[11], {n, 1}, DataType::kFloat32, gpu);
  Operator<PerChannelQuantI8, dev> quant(x, a, as);
  quant.set_stream(stream);
  quant(x, a, as);
  T c(p[12], {n, 3072}, bf, gpu),
      b(p[13], {8192, 3072}, DataType::kInt8, gpu, {1, 8192}),
      bs(p[14], {3072, 1}, DataType::kFloat32, gpu);
  T expanded(p[3], {n, 3072}, bf, gpu, {0, 1});
  Operator<I8Gemm, dev> mm(c, a, as, b, bs, expanded);
  if (!mm.supports(c, a, as, b, bs, expanded) || !quant.supports(x, a, as))
    return -1;
  mm.set_stream(stream);
  mm(c, a, as, b, bs, expanded);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return -3;
}
