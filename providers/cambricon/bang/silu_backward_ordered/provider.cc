#include "../ops/activation/silu_backward/cropped.h"
#include <infini/ops/contracts/silu_backward.h>
#include <cnnl.h>
#include <cstring>

void launch_ordered_silu_backward(BangSiluBackward, cnrtQueue_t);

namespace {
using namespace infini::ops;
using Op = contracts::SiluBackward;

struct Ordered final : Numeric<Op> {
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    const auto &x = a.input;
    const auto &g = a.grad_output;
    if (ctx.device.type() != Device::Type::kCambricon ||
        x.dtype() != DataType::kBFloat16 || x.ndim() != 3 || x.size(0) != 1 ||
        x.size(1) < 32 || x.size(2) < 64 || x.size(2) > 1024 ||
        x.stride(2) != 1 || x.stride(1) <= static_cast<int64_t>(x.size(2)) ||
        !a.grad_input.IsContiguous() ||
        !((g.stride(2) == 1 && g.stride(1) >= static_cast<int64_t>(x.size(2))) ||
          (g.stride(1) == 1 && g.stride(2) >= static_cast<int64_t>(x.size(1)))))
      return Support::No("requires cropped BF16 rows and a row or transposed gradient");
    auto valid = domain(ctx, a);
    if (!valid) return valid;
    // Same qualification as the direct dense reference. Keep the generic
    // strided implementation on other runtime/device pairs.
    int major = 0, minor = 0, patch = 0;
    cnnlGetLibVersion(&major, &minor, &patch);
    cnrtDeviceProp_t prop{};
    if (x.numel() < 4096 || major != 2 || minor != 2 || patch != 14 ||
        cnrtGetDeviceProperties(&prop, static_cast<int>(ctx.device.index())) != cnrtSuccess ||
        std::strcmp(prop.name, "MLU590-M9D") != 0)
      return Support::No("requires the qualified dense BF16 SiLU runtime");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    launch_ordered_silu_backward({array_of(a.input), array_of(a.grad_output),
                                  array_of(a.grad_input), int(a.grad_input.numel())},
                                 static_cast<cnrtQueue_t>(ctx.stream));
  }
};

// Package domains are installed before the general strided leaf. Pinned
// requests for the original leaf keep its scalar multiplication order.
struct cambricon_bang_silu_backward_ordered final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_silu_backward_ordered::publish(sdk::Registry &registry) {
  auto provider = sdk::source::make_provider<Ordered>("cambricon.bang.silu_backward.ordered");
  provider.device = Device::Type::kCambricon;
  registry.add_domain<contracts::SiluBackward>(std::move(provider));
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_silu_backward_ordered)
