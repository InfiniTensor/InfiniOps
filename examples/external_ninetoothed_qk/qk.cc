#include "../external_triton_rms/providers/cuda_aot.h"
#include "qk_images.h"
#include <infini/ops/contracts/fused_qk_norm.h>
#include <infini/ops/contracts/fused_qk_rms_norm.h>

#include <climits>
#include <cstdint>

namespace {
using namespace infini::ops;
using Packed = contracts::FusedQkNorm;
using Separate = contracts::FusedQkRmsNorm;

struct View {
  const Tensor &x, &weight, &y;
  std::int64_t heads, width, x_head, y_head;
  std::size_t offset;

  const nine_qk::Image *lookup() const {
    if (!x.size(0) || !heads || x.size(0) > INT_MAX / heads)
      return nullptr;
    for (const auto &image : nine_qk::images)
      if (image.width == width && image.fp16 == (x.dtype() == DataType::kFloat16))
        return &image;
    return nullptr;
  }
};

using Pair = std::array<View, 2>;

Pair views(const Packed::Args &a, const Packed::Attrs &attrs) {
  const auto w = attrs.head_dim;
  return {{{a.qkv, a.q_weight, a.qkv, attrs.num_heads_q, w, w, w, 0},
           {a.qkv, a.k_weight, a.qkv, attrs.num_heads_k, w, w, w,
            static_cast<std::size_t>(attrs.num_heads_q) * w * a.qkv.element_size()}}};
}

Pair views(const Separate::Args &a, const Separate::Attrs &) {
  const auto view = [](const Tensor &x, const Tensor &w, const Tensor &y) {
    return View{x, w, y, static_cast<std::int64_t>(x.size(1)), static_cast<std::int64_t>(x.size(2)),
                x.stride(1), y.stride(1), 0};
  };
  return {view(a.q, a.q_weight, a.q_output), view(a.kv, a.kv_weight, a.kv_output)};
}

struct Prepared {
  const nine_qk::Image &image;
  triton_cuda_aot::Binding binding;
  Prepared(Device device, const View &v)
      : image(*v.lookup()),
        binding(triton_cuda_aot::prepare(device, image.code, "nine_qk", image.capability)) {}

  void launch(CUstream stream, const View &v, float eps) const {
    auto x = reinterpret_cast<CUdeviceptr>(v.x.data()) + v.offset;
    auto y = reinterpret_cast<CUdeviceptr>(v.y.data()) + v.offset;
    auto w = reinterpret_cast<CUdeviceptr>(v.weight.data());
    std::int64_t tokens = v.x.size(0), heads = v.heads;
    std::int64_t xt = v.x.stride(0), xh = v.x_head, yt = v.y.stride(0), yh = v.y_head;
    auto width = static_cast<float>(v.width);
    CUdeviceptr scratch = 0;
    void *parameters[] = {&eps, &width, &w, &tokens, &heads, &x, &tokens, &heads, &xt, &xh,
                          &y, &tokens, &heads, &yt, &yh, &scratch};
    binding.launch(stream, static_cast<unsigned>(tokens * heads), image.threads, image.shared, parameters);
  }
};

// Resolve both images before either launch. A submission error propagates
// directly, including if the first half has already mutated the input.
template <class Contract> class Plan final : public sdk::Kernel<Contract> {
  Prepared first_, second_;
public:
  Plan(Device device, const Pair &v) : first_(device, v[0]), second_(device, v[1]) {}
  bool capture_safe() const override { return true; }
  void execute(const Context &ctx, const typename Contract::Args &a,
               const typename Contract::Attrs &attrs) override {
    auto v = views(a, attrs);
    auto stream = static_cast<CUstream>(ctx.stream);
    first_.launch(stream, v[0], attrs.eps);
    second_.launch(stream, v[1], attrs.eps);
  }
};

template <class Contract>
void install(sdk::Registry &registry, const char *id) {
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const typename Contract::Args &a, const typename Contract::Attrs &t) {
        for (const auto &view : views(a, t)) {
          const auto *image = view.lookup();
          if (!image || !triton_cuda_aot::compatible(ctx.device, image->capability))
            return Support::No("no compatible NineToothed QK image");
        }
        if (ctx.stream) {
          CUcontext active{}, owner{};
          if (cuCtxGetCurrent(&active) != CUDA_SUCCESS ||
              cuStreamGetCtx(static_cast<CUstream>(ctx.stream), &owner) != CUDA_SUCCESS ||
              active != owner)
            return Support::No("foreign CUDA stream for NineToothed QK");
        }
        return Support::Yes();
      },
      [](const Context &ctx, const typename Contract::Args &a, const typename Contract::Attrs &t) {
        return std::make_unique<Plan<Contract>>(ctx.device, views(a, t));
      },
      Device::Type::kNvidia});
}

void register_qk(sdk::Registry &registry) {
  install<Packed>(registry, "external.nvidia.fused_qk_norm.ninetoothed_aot");
  install<Separate>(registry, "external.nvidia.fused_qk_rms_norm.ninetoothed_aot");
}
} // namespace
struct external_nine_qk final {
  static void publish(::infini::ops::sdk::Registry &registry) {
    register_qk(registry);
  }
};
INFINIOPS_IMPLEMENTATION(GROUP, external_nine_qk)
