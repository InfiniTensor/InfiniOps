#include <infini/ops/contracts/argmax.h>

#include "execution.h"

#include <memory>
#include <limits>
#include <string>

namespace infini::ops {
void launch_vocab_argmax(cnrtQueue_t queue, const void *input, int64_t *output,
                         uint32_t infinity);
}

namespace {
using namespace infini::ops;
using Contract = contracts::Argmax;
constexpr auto device = Device::Type::kCambricon;

class ArgmaxKernel final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const auto &input = args.input;
    const auto rows = attrs.dim && input.ndim() == 2 ? input.size(0) : 1;
    const auto width = attrs.dim ? input.size(-1) : input.numel();
    const auto element_size = input.element_size();
    auto *source = static_cast<const char *>(input.data());
    auto *output = static_cast<int64_t *>(const_cast<void *>(args.out.data()));
    auto inf = input.dtype() == DataType::kFloat16 ? 0x7c00U :
               input.dtype() == DataType::kBFloat16 ? 0x7f80U : 0x7f800000U;
    if (rows == 1 && width == 151936) {
      launch_vocab_argmax(static_cast<cnrtQueue_t>(ctx.stream), source, output, inf);
      CNRT_CHECK(cnrtGetLastError());
      return;
    }
    for (std::size_t row = 0; row < rows; ++row) {
      CambriconArgmaxLaunch(static_cast<cnrtQueue_t>(ctx.stream), source + row * width * element_size,
                            output + row, static_cast<int32_t>(width), element_size, inf);
      CNRT_CHECK(cnrtGetLastError());
    }
  }
};

struct cambricon_bang_argmax final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_argmax::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.argmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
        const auto &input = args.input;
        const auto dtype = input.dtype();
        if (ctx.device.type() != device || input.device() != ctx.device || args.out.device() != ctx.device ||
            (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 && dtype != DataType::kBFloat16) ||
            args.out.dtype() != DataType::kInt64 || !input.IsContiguous() || !args.out.IsContiguous() ||
            !input.numel() || input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / input.element_size())
          return Support::No("Cambricon Argmax requires contiguous nonempty floating tensors");
        if (!attrs.dim) {
          if (attrs.keepdim || input.numel() > std::numeric_limits<int32_t>::max())
            return Support::No("Cambricon flattened Argmax requires keepdim=false and bounded count");
        } else {
          const auto rank = input.ndim();
          if ((rank != 1 && rank != 2) || (*attrs.dim != -1 && *attrs.dim != int64_t(rank - 1)) ||
              input.size(-1) > std::numeric_limits<int32_t>::max())
            return Support::No("Cambricon Argmax requires rank1/2 and last-axis reduction");
        }
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<ArgmaxKernel>();
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_argmax)
