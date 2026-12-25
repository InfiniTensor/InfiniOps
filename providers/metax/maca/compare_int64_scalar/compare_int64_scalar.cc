#include <infini/ops/contracts/compare_int64_scalar.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace {
using namespace infini::ops;
using Contract = contracts::CompareInt64Scalar;
constexpr auto device = Device::Type::kMetax;
__global__ void compare_kernel(const std::int64_t *input, bool *out, std::size_t n,
                               std::int64_t threshold, bool less_than) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = less_than ? input[i] < threshold : input[i] >= threshold;
}
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto n = args.out.numel();
    if (!n) return;
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    compare_kernel<<<grid, 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
      static_cast<const std::int64_t *>(args.input.data()), static_cast<bool *>(const_cast<void *>(args.out.data())),
      n, attrs.threshold, attrs.less_than);
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
struct metax_maca_compare_int64_scalar final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_compare_int64_scalar::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.compare_int64_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
      int current = -1;
      if (ctx.device.type() != device || !args.input.IsContiguous() || !args.out.IsContiguous() ||
          args.input.numel() > std::numeric_limits<std::ptrdiff_t>::max() / sizeof(std::int64_t) ||
          mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
        return Support::No("MetaX CompareInt64Scalar requires contiguous tensors on the active device");
      if (ctx.stream) {
        mcCtx_t active{}, owner{};
        if (mcCtxGetCurrent(&active) != mcSuccess || !active ||
            mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active)
          return Support::No("MetaX CompareInt64Scalar requires a stream on the active context");
      }
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_compare_int64_scalar)
