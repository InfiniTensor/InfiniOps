#include <infini/ops/contracts/rms_norm_backward.h>
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include <infini/ops/source_provider.h>
#include "../common/active_stream.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>

// Instantiate the existing header implementation in a private namespace:
// the full ATen package instantiates it separately with a c10 stream accessor.
namespace training_rows {
static thread_local cudaStream_t active;
struct StreamScope {
  cudaStream_t previous = active;
  explicit StreamScope(void *stream) { active = static_cast<cudaStream_t>(stream); }
  ~StreamScope() { active = previous; }
};
inline void check() {
  const auto rc = cudaPeekAtLastError();
  if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
#define GPU_STREAM() ::training_rows::active
#define GPU_CHECK() ::training_rows::check()
#include "../../../common/aten/operators/gpu/norms.inl"
#undef GPU_CHECK
#undef GPU_STREAM
} // namespace training_rows

namespace {
using namespace infini::ops;
namespace gpu = training_rows::infini::ops::aten_ops::gpu;
using Forward = contracts::RmsNormWithStats;
using Backward = contracts::RmsNormBackward;
using Bits = unsigned short;

Support eligible(const Context &ctx, const Tensor &x, const Tensor &w,
                 const Tensor &r, const Tensor &out) {
  // The library uses signed int offsets, 512 x 10 elements per row and
  // grid.y for the optional 256-row partial reductions.
  if (x.size(0) > 65535u * 256 || x.size(1) > 5120 ||
      x.stride(1) != 1 || x.stride(0) < static_cast<int64_t>(x.size(1)) ||
      x.stride(0) > INT_MAX / static_cast<int64_t>(x.size(0)) ||
      !w.IsContiguous() || !r.IsContiguous() || !out.IsContiguous())
    return Support::No("CUDA RMSNorm training requires bounded pitched input and dense outputs");
  if (!ctx.stream || ctx.stream == CU_STREAM_LEGACY || ctx.stream == CU_STREAM_PER_THREAD ||
      !nvidia::owns_stream(ctx))
    return Support::No("CUDA RMSNorm training requires an explicit stream of the active context");
  return Support::Yes();
}

const Bits *read(const Tensor &t) { return static_cast<const Bits *>(t.data()); }
Bits *write(const Tensor &t) { return const_cast<Bits *>(read(t)); }

gpu::RmsRows rows(const Tensor &x, const Tensor &w, const Tensor &r, const Tensor &out,
                  float eps, int64_t mode) {
  return {int(x.size(0)), int(x.size(1)), int(x.stride(0)), mode == 1, eps,
          read(x), read(w), static_cast<float *>(const_cast<void *>(r.data())), write(out)};
}

struct Save final : sdk::Implementation<Forward> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    return eligible(ctx, a.x, a.w, a.r, a.y);
  }
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    training_rows::StreamScope scope(ctx.stream);
    gpu::rms(rows(a.x, a.w, a.r, a.y, v.eps, v.mode), nullptr);
  }
};

struct Grad final : sdk::Implementation<Backward> {
  static std::size_t scratch(const Args &a) {
    if (!a.dw || a.x.size(0) <= 1024) return 0;
    return ((a.x.size(0) + 255) / 256) * a.x.size(1) * sizeof(float);
  }

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if (!a.dy.IsContiguous() || (a.dw && !a.dw->IsContiguous()))
      return Support::No("CUDA RMSNorm training requires dense gradients");
    auto valid = eligible(ctx, a.x, a.w, a.r, a.dx);
    if (!valid) return valid;
    const auto bytes = scratch(a);
    if (bytes && ctx.workspace) {
      const auto first = reinterpret_cast<uintptr_t>(ctx.workspace);
      if (first % alignof(float) || bytes > UINTPTR_MAX - first)
        return Support::No("invalid RMSNorm gradient workspace");
      for (const Tensor *t : {&a.x, &a.w, &a.dy, &a.r, &a.dx, &*a.dw}) {
        if (!t->data()) continue;
        std::size_t span;
        const auto ptr = reinterpret_cast<uintptr_t>(t->data());
        if (!rules::unary_detail::byte_span(*t, span) ||
            (ptr <= first ? first - ptr < span : ptr - first < bytes))
          return Support::No("overlapping RMSNorm gradient workspace");
      }
    }
    return Support::Yes();
  }

  explicit Grad(const Context &, const Args &a, const Attrs &) : bytes_(scratch(a)) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    training_rows::StreamScope scope(ctx.stream);
    auto op = rows(a.x, a.w, a.r, a.dx, v.eps, v.mode);
    op.dy = read(a.dy);
    auto *partial = static_cast<float *>(ctx.workspace);
    // The stock weight launcher truncates its column grid. Use the same
    // reduction template with an exact divisor for narrow and odd widths.
    if (!a.dw || op.width % 32 == 0) {
      op.dw = a.dw ? write(*a.dw) : nullptr;
      return gpu::rms(op, partial);
    }
    gpu::rms(op, nullptr);
    op.dw = write(*a.dw);
    if (op.width % 8 == 0) gpu::norm_detail::reduce_weight<8>(op, partial);
    else if (op.width % 4 == 0) gpu::norm_detail::reduce_weight<4>(op, partial);
    else gpu::norm_detail::reduce_weight<1>(op, partial);
  }
private:
  std::size_t bytes_;
};

struct nvidia_cuda_rms_norm_training {
  static void publish(sdk::Registry &registry);
};
void nvidia_cuda_rms_norm_training::publish(sdk::Registry &registry) {
  auto f = sdk::source::make_provider<Save>("nvidia.cuda.rms_norm_with_stats");
  auto b = sdk::source::make_provider<Grad>("nvidia.cuda.rms_norm_backward");
  f.device = b.device = Device::Type::kNvidia;
  registry.add_variant<Forward>(std::move(f));
  registry.add_variant<Backward>(std::move(b));
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_rms_norm_training)
