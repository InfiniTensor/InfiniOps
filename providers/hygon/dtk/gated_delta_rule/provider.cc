#include "../training_backend.h"
#include "../../../common/cuda_style/gated_delta_rule/plan.h"
#include "../../../common/cuda_style/gated_delta_rule/scan.cuh"

namespace infini::ops::dtk_delta {
namespace gd = cuda_style::gated_delta;
namespace {
struct Native {
  using Stream = cudaStream_t;
  using Scalar = __nv_bfloat16;
  __device__ static float shuffle_xor(float x, int delta) {
    return __shfl_xor(x, delta, gd::warp);
  }
  __device__ static float load(const void *p, int i) {
    return __bfloat162float(static_cast<const Scalar *>(p)[i]);
  }
  __device__ static void store(void *p, int i, float value) {
    static_cast<Scalar *>(p)[i] = __float2bfloat16(value);
  }
  static void check() {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};


void submit(gd::Shape s, gd::Inputs x, void *out, const void *dy, gd::Gradients grad,
            void *workspace, void *stream) {
  gd::launch<Native>(s,x,out,dy,grad,workspace,stream);
}

struct Backend : hygon_training::Backend {
  static constexpr auto launch = &submit;
  static Support supports_device(const Context &ctx) {
    if (ctx.device.type() != device || !current(ctx))
      return Support::No("gated delta needs the active DTK device");
    return Support::Yes();
  }
};
struct hygon_dtk_gated_delta_rule final {
  static void publish(sdk::Registry &r);
};

void hygon_dtk_gated_delta_rule::publish(sdk::Registry &r) {
  gd::add<gd::Forward, Backend>(r, "hygon.dtk.gated_delta_rule");
  gd::add<gd::Backward, Backend>(r, "hygon.dtk.gated_delta_rule_backward");
}
} // namespace
} // namespace infini::ops::dtk_delta

using hygon_dtk_gated_delta_rule = infini::ops::dtk_delta::hygon_dtk_gated_delta_rule;
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_gated_delta_rule)
