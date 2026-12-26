// Test-only adapter to the installed typed SDK. No Python module registration.
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include <infini/ops/contracts/rms_norm_backward.h>
#include <atomic>
#include <cstdio>
#include <optional>

namespace {
using namespace infini::ops;
using F = contracts::RmsNormWithStats;
using B = contracts::RmsNormBackward;
std::atomic<unsigned long long> counts[4]{};

template<class Op>
int submit(const Context &ctx, const typename Op::Args &args,
           const typename Op::Attrs &attrs, int direction, int repeat) {
  static thread_local std::optional<sdk::Plan<Op>> cached;
  const auto &registry = sdk::global_registry();
  const Policy policy{direction ? "nvidia.cuda.rms_norm_backward"
                                : "nvidia.cuda.rms_norm_with_stats"};
  if (repeat == 0) {
    if (!cached || !cached->run_if_supported(ctx, args, attrs)) return 0;
    ++counts[direction];
    ++counts[2 + direction];
    return 1;
  }
  if (!registry.can_prepare<Op>(ctx, args, attrs, policy)) return 0;
  cached.emplace(registry.prepare<Op>(ctx, args, attrs, policy));
  if (cached->provider_id() != policy.provider_id)
    throw std::runtime_error("wrong provider");
  for (int i = 0; i < repeat; ++i) {
    if (!cached->run_if_supported(ctx, args, attrs)) return 0;
    ++counts[direction];
  }
  return 1;
}
} // namespace

extern "C" unsigned long long hits(int i) { return counts[i].load(); }

extern "C" int call_rms(int64_t rows, int64_t width, int64_t pitch, float eps, int mode,
                        void *stream, void *x, void *w, void *r, void *out,
                        void *dy, void *dw, void *workspace, size_t bytes, int repeat) try {
  const Device device(Device::Type::kNvidia, 0);
  Context ctx(device);
  ctx.stream = stream;
  ctx.workspace = workspace;
  ctx.workspace_size_in_bytes = bytes;
  const auto L = static_cast<size_t>(rows), C = static_cast<size_t>(width);
  const auto bf = DataType::kBFloat16;
  Tensor X(x, {L,C}, bf, device, {pitch,1}), W(w, {C}, bf, device);
  Tensor R(r, {L}, DataType::kFloat32, device), Y(out, {L,C}, bf, device);
  if (!dy) return submit<F>(ctx, {X,W,Y,R}, {eps,mode}, 0, repeat);
  Tensor DY(dy, {L,C}, bf, device);
  std::optional<Tensor> DW;
  if (dw) DW.emplace(dw, Tensor::Shape{C}, bf, device);
  return submit<B>(ctx, {DY,X,W,R,Y,DW}, {eps,mode}, 1, repeat);
} catch (const std::exception &e) {
  std::fprintf(stderr, "RMS test bridge failed: %s\n", e.what());
  return -1;
}
