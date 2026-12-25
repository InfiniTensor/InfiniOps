#include <infini/ops/contracts/bool_or.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <limits>
namespace {
using namespace infini::ops;
using Contract = contracts::BoolOr;
constexpr auto device = Device::Type::kMetax;
__global__ void bool_or_kernel(const bool *a, const bool *b, bool *out, std::size_t n) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x)
    out[i] = a[i] || b[i];
}
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    const auto n = a.out.numel();
    if (!n) return;
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    bool_or_kernel<<<grid,256,0,static_cast<mcStream_t>(ctx.stream)>>>(static_cast<const bool *>(a.input.data()),
      static_cast<const bool *>(a.other.data()), static_cast<bool *>(const_cast<void *>(a.out.data())), n);
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }
};
struct metax_maca_bool_or final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_bool_or::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.bool_or:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      int current = -1;
      if (ctx.device.type()!=device || !a.input.IsContiguous() || !a.other.IsContiguous() || !a.out.IsContiguous() ||
          a.out.numel()>std::numeric_limits<std::ptrdiff_t>::max() ||
          mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index())
        return Support::No("MetaX BoolOr requires contiguous tensors on the active device");
      if (ctx.stream) {
        mcCtx_t active{}, owner{};
        if (mcCtxGetCurrent(&active)!=mcSuccess || !active ||
            mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)
          return Support::No("MetaX BoolOr requires a stream on the active context");
      }
      return Support::Yes();
    },
    [](const Context &,const Contract::Args &,const Contract::Attrs &) {return std::make_unique<Plan>();},device});
  registry.set_default<Contract>(device,id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_bool_or)
