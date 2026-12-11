#include <infini/ops/contracts/copy.h>
#include <infini/rt/metax/runtime_.h>

#include "launch.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kMetax;
using Runtime = infini::rt::runtime::Runtime<device>;
// The fixed MACA implementation selects a 256-thread block on this backend.
constexpr unsigned block_size = 256;

class CopyPlan final : public sdk::Kernel<Contract> {
public:
  explicit CopyPlan(const Contract::Args &args)
      : execution_(args.input,args.out,"MetaX Copy metadata copy failed") {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    const auto &g=execution_.geometry();
    if (!g.elements || (args.input.data() == args.out.data() &&
                    args.input.shape() == args.out.shape() &&
                    args.input.strides() == args.out.strides()))
      return;
    const dim3 block(std::min<std::size_t>(block_size, g.elements));
    const dim3 grid((g.elements - 1) / block.x + 1);
    const auto stream = static_cast<Runtime::Stream>(context.stream);
    if (args.input.element_size() == 8)
      metax::launch_copy<std::uint64_t,block_size>(g,grid,block,stream,args.input,args.out);
    else if (args.input.element_size() == 4)
      metax::launch_copy<std::uint32_t,block_size>(g,grid,block,stream,args.input,args.out);
    else
      metax::launch_copy<std::uint16_t,block_size>(g,grid,block,stream,args.input,args.out);
  }

private:
  metax::CopyExecution<Runtime,false> execution_;

};

void register_copy(sdk::Registry &registry) {
  const std::string id = std::string("pilot.metax.copy.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         const auto dtype = args.input.dtype();
         if (dtype != DataType::kFloat32 && dtype != DataType::kFloat16 &&
             dtype != DataType::kBFloat16 && dtype != DataType::kInt32 &&
             dtype != DataType::kInt64)
           return Support::No("MetaX Copy supports FP16, BF16, FP32, INT32 and INT64 storage");
         if (args.out.numel() >
             std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max())
           return Support::No("MetaX Copy exceeds the kernel index range");
         int current = -1;
         if (Runtime::GetDevice(&current) != Runtime::kSuccess || current != context.device.index())
           return Support::No("MetaX Copy requires its owning device");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         return std::make_unique<CopyPlan>(args);
       },
       device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(metax_native_copy, register_copy)

