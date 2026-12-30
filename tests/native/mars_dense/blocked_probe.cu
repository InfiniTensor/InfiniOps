#include "native/cuda/mars/ops/blocked_bf16_linear/kernel.cu"
#include "native/cuda/mars/ops/compact_bf16_weight/kernel.h"
using namespace infini::ops;
extern "C" int pack(int n, int k, void* x, void* y, void* f, void* stream) try {
  constexpr auto dev = Device::Type::kMars;
  Device gpu(dev, 0);
  auto bf = DataType::kBFloat16;
  size_t N = n, K = k;
  infini::ops::Tensor tiles(x, {K / 32, N / 16, 4, 16, 8}, bf, gpu),
      out(y, {K / 32, N / 16, 4, 16, 7}, bf, gpu),
      status(f, {2}, DataType::kInt32, gpu);
  Operator<CompactBf16Weight, dev> op(tiles, out, status);
  op.set_stream(stream);
  op(tiles, out, status);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return -3;
}

extern "C" int check(int m, int n, int k, int mode, int width, void** p,
                     void* stream) try {
  constexpr auto dev = Device::Type::kMars;
  Device gpu(dev, 0);
  auto bf = DataType::kBFloat16;
  size_t M = m, N = n, K = k;
  using T = infini::ops::Tensor;
  T x = mode == 4 ? T(p[0], {464, M, 8}, bf, gpu)
                  : T(p[0], {M, mode == 2 ? 2 * K : K}, bf, gpu);
  T w(p[1], {K / 32, N / 16, 4, 16, size_t(width)}, bf, gpu);
  T y = mode == 3 ? T(p[2], {464, M, 8}, bf, gpu) : T(p[2], {M, N}, bf, gpu);
  std::optional<infini::ops::Tensor> r, a;
  if (mode == 1 || mode == 3) {
    r.emplace(infini::ops::Tensor(p[3], {M, K}, bf, gpu));
    a.emplace(infini::ops::Tensor(p[4], {K}, bf, gpu));
  }
  Operator<BlockedBf16Linear, dev> op(x, w, r, a, 1.e-6f, y);
  op.set_stream(stream);
  if (op.workspace_size_in_bytes() > 0) {
    if (op.workspace_size_in_bytes() > 134217728) return -2;
    op.set_workspace(p[5]);
    op.set_workspace_size_in_bytes(134217728);
  }
  op(x, w, r, a, 1.e-6f, y);
  return 0;
} catch (const std::exception& e) {
  fprintf(stderr, "%s\n", e.what());
  return -3;
}
