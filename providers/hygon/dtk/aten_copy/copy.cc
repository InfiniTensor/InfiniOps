#include "../linked_torch/tensor_view.h"
#include <infini/ops/contracts/copy.h>

#include <climits>
#include <memory>
#include <string>

namespace {
using namespace infini::ops;
using Op = contracts::Copy;
namespace linked = hygon::linked_torch;

struct AtenCopy final : sdk::Implementation<Op> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    // The public Copy rule permits equal addresses only for an identical view.
    if (a.input.data() == a.out.data()) return;
    const c10::hip::HIPStreamGuard guard(linked::stream(ctx));
    auto dst = linked::view(a.out);
    dst.copy_(linked::view(a.input), v.non_blocking);
  }
};

Support qualify(const Context &ctx, const Op::Args &a, const Op::Attrs &) {
  const auto type = a.input.dtype();
  if ((type != DataType::kBFloat16 && type != DataType::kFloat32) ||
      a.input.shape() != a.out.shape() || !a.out.IsContiguous() ||
      !a.out.numel() || a.out.numel() > INT_MAX || a.out.ndim() > 8)
    return Support::No("ATen Copy expects equal BF16 or FP32 shapes and a dense destination");
  int current = -1;
  hipDevice_t owner = -1;
  if (ctx.device.type() != Device::Type::kHygon || !ctx.stream ||
      hipGetDevice(&current) != hipSuccess || current != ctx.device.index() ||
      hipStreamGetDevice(static_cast<hipStream_t>(ctx.stream), &owner) != hipSuccess ||
      owner != current)
    return Support::No("ATen Copy requires a stream on the active Hygon device");
  return Support::Yes();
}

struct hygon_dtk_aten_copy final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_aten_copy::publish(sdk::Registry &registry) {
  registry.add_variant<Op>({
      std::string("hygon.aten.copy:") + Op::hash, Op::hash, qualify,
      [](const Context &, const Op::Args &, const Op::Attrs &) {
        return std::make_unique<AtenCopy>();
      }, Device::Type::kHygon});
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_aten_copy)
