#include <infini/ops/contracts/sub_int64_scalar.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#include <algorithm>
#include <cstdint>
#include <limits>
namespace {
using namespace infini::ops;
using Contract = contracts::SubInt64Scalar;
constexpr auto device = Device::Type::kMetax;
__global__ void sub_kernel(const std::uint64_t *in, std::uint64_t *out, std::size_t n, std::uint64_t value) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) out[i] = in[i] - value;
}
class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto n = a.out.numel(); if (!n) return;
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    sub_kernel<<<grid,256,0,static_cast<mcStream_t>(ctx.stream)>>>(static_cast<const std::uint64_t *>(a.input.data()),
      static_cast<std::uint64_t *>(const_cast<void *>(a.out.data())), n, static_cast<std::uint64_t>(attrs.value));
    const auto status=mcPeekAtLastError(); if(status!=mcSuccess)throw std::runtime_error(mcGetErrorString(status));
  }
};
void register_provider(sdk::Registry &registry) {
  const auto id=std::string("metax.maca.sub_int64_scalar:")+Contract::hash;
  registry.add<Contract>({id,Contract::hash,
    [](const Context &ctx,const Contract::Args &a,const Contract::Attrs &) {
      int current=-1;
      if(ctx.device.type()!=device || !a.input.IsContiguous() || !a.out.IsContiguous() ||
         a.out.numel()>std::numeric_limits<std::ptrdiff_t>::max()/sizeof(std::int64_t) ||
         mcGetDevice(&current)!=mcSuccess || current!=ctx.device.index())
        return Support::No("MetaX SubInt64Scalar requires contiguous tensors on the active device");
      if(ctx.stream) { mcCtx_t active{},owner{};
        if(mcCtxGetCurrent(&active)!=mcSuccess || !active ||
           mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream),&owner)!=mcSuccess || owner!=active)
          return Support::No("MetaX SubInt64Scalar requires a stream on the active context"); }
      return Support::Yes();
    },
    [](const Context &,const Contract::Args &,const Contract::Attrs &){return std::make_unique<Plan>();},device});
  registry.set_default<Contract>(device,id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_sub_int64_scalar,register_provider)
