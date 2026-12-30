#include "native/cuda/mars/ops/compact_bf16_cache/kernel.cu"
using namespace infini::ops;
extern "C" int check(int mode, int b, int n, int cap, int with_bias, void** p,
                     void* stream) try {
  constexpr auto dev = Device::Type::kMars;
  auto bf = DataType::kBFloat16, i32 = DataType::kInt32, i64 = DataType::kInt64;
  Device gpu(dev, 0);
  using T = infini::ops::Tensor;
  size_t N = n, B = b, C = cap;
  T q(p[0], {N, 8, 128}, bf, gpu, {3072, 128, 1}),
      k(p[1], {N, 8, 128}, bf, gpu, {3072, 128, 1}),
      v(p[2], {N, 8, 128}, bf, gpu, {3072, 128, 1});
  T pos(p[3], {N}, i64, gpu), rope(p[4], {8192, 128}, bf, gpu),
      slots(p[5], {N}, i64, gpu);
  T lengths(p[6], {B}, i32, gpu), pages(p[7], {B, 32}, i32, gpu),
      tags(p[8], {C * 4096}, i32, gpu);
  T out(p[9], {N, 8, 128}, bf, gpu),
      cache(p[10], {2, C, 256, 8, 128}, bf, gpu,
            {long(C * 262144), 262144, 128, 32768, 1});
  std::optional<T> bias, offsets;
  offsets.emplace(T(p[11], {B + 1}, i32, gpu));
  if (with_bias) bias.emplace(T(p[12], {3072}, bf, gpu));
  Operator<CompactBf16Cache, dev> op(q, mode, k, v, bias, pos, rope, slots,
                                     lengths, pages, offsets, cache, tags, out);
  op.set_stream(stream);
  if (op.workspace_size_in_bytes()) {
    if (op.workspace_size_in_bytes() > 16 * 1024 * 1024) return -2;
    op.set_workspace(p[13]);
    op.set_workspace_size_in_bytes(16 * 1024 * 1024);
  }
  op(q, mode, k, v, bias, pos, rope, slots, lengths, pages, offsets, cache,
     tags, out);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return -3;
}
