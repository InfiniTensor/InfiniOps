#include "native/cuda/mars/ops/fused_qk_rms_norm_rope/kernel.h"
#include "native/cuda/mars/ops/fused_qk_rms_norm_rope_cache/kernel.h"
#include "native/cuda/mars/ops/reshape_and_cache_flash/kernel.h"
using namespace infini::ops;
extern "C" int check(int fused, size_t n, void** p, void* stream) try {
  constexpr auto dev = Device::Type::kMars;
  Device gpu(dev, 0);
  auto bf = DataType::kBFloat16;
  Tensor q(p[0], {n, 8, 128}, bf, gpu, {1280, 128, 1}),
      k(p[1], {n, 1, 128}, bf, gpu, {1280, 128, 1}),
      v(p[2], {n, 1, 128}, bf, gpu, {1280, 128, 1});
  Tensor qw(p[3], {128}, bf, gpu), kw(p[4], {128}, bf, gpu),
      pos(p[5], {n}, DataType::kInt64, gpu);
  Tensor cos(p[6], {8192, 64}, bf, gpu), sin(p[7], {8192, 64}, bf, gpu),
      slots(p[8], {n}, DataType::kInt64, gpu);
  Tensor kc(p[9], {32, 256, 1, 128}, bf, gpu),
      vc(p[10], {32, 256, 1, 128}, bf, gpu);
  Tensor scale(nullptr, {1}, DataType::kFloat32, gpu);
  if (fused) {
    Operator<FusedQkRmsNormRopeCache, dev> op(q, k, v, qw, kw, 1e-6f, pos, cos,
                                              sin, slots, kc, vc);
    op.set_stream(stream);
    op(q, k, v, qw, kw, 1e-6f, pos, cos, sin, slots, kc, vc);
  } else {
    Operator<FusedQkRmsNormRope, dev> op(q, k, qw, kw, 1e-6f, pos, cos, sin);
    op.set_stream(stream);
    op(q, k, qw, kw, 1e-6f, pos, cos, sin);
    Operator<ReshapeAndCacheFlash, dev> cache(k, v, slots, scale, scale, "auto",
                                              kc, vc);
    cache.set_stream(stream);
    cache(k, v, slots, scale, scale, "auto", kc, vc);
  }
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
