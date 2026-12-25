#include <infini/ops/contracts/copy.h>
#include "../../../common/copy/direct_copy.h"
#include <infini/rt/metax/runtime_.h>

#include "launch.h"
#include "../../../common/cuda_style/copy/inline.cuh"
#include "../../../common/copy/rows.h"
#include "../../../common/cuda_style/copy/rows.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kMetax;
using Runtime = infini::rt::runtime::Runtime<device>;
// The fixed MACA implementation selects a 256-thread block on this backend.
constexpr unsigned block_size = 256;


// Keep the established general path for arbitrary layouts. This narrow
// qualification mirrors the previously device-tested MetaX row-copy range.
std::optional<movement::CopyRows> row_layout(const Contract::Args &args) {
  const auto &input = args.input;
  const auto &out = args.out;
  if (input.ndim() != 2 || out.ndim() != 2 || input.shape() != out.shape() ||
      input.stride(0) <= 0 || out.stride(0) <= 0)
    return std::nullopt;
  auto rows = movement::copy_rows(input, out);
  if (!rows || rows->rows < 2 || rows->rows > 65535 ||
      rows->src_pitch < rows->width || rows->dst_pitch < rows->width ||
      rows->width < (256 + out.element_size() - 1) / out.element_size())
    return std::nullopt;
  const auto max = std::numeric_limits<std::size_t>::max();
  if (rows->src_pitch > (max - rows->width) / (rows->rows - 1) ||
      rows->dst_pitch > (max - rows->width) / (rows->rows - 1))
    return std::nullopt;
  return rows;
}

void submit_inline(const Context &context, const Contract::Args &args,
                   const cuda_style::inline_copy::Layout &layout) {
  const auto check_launch = [] {
    const auto status = mcGetLastError();
    if (status != mcSuccess)
      throw std::runtime_error(mcGetErrorString(status));
  };
  const auto stream = static_cast<Runtime::Stream>(context.stream);
  check_launch();
  if (args.input.element_size() == 8)
    cuda_style::inline_copy::launch<std::uint64_t>(layout, stream, args.input, args.out);
  else if (args.input.element_size() == 4)
    cuda_style::inline_copy::launch<std::uint32_t>(layout, stream, args.input, args.out);
  else
    cuda_style::inline_copy::launch<std::uint16_t>(layout, stream, args.input, args.out);
  check_launch();
}

class CopyPlan final : public sdk::Implementation<Contract> {
public:
  CopyPlan(const Contract::Args &args, std::optional<movement::CopyRows> rows) : rows_(rows) {
    if (!rows_)
      execution_ = std::make_unique<metax::CopyExecution<Runtime, false>>(
          args.input, args.out, "MetaX Copy metadata copy failed");
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel() ||
        (args.input.data() == args.out.data() &&
         args.input.shape() == args.out.shape() &&
         args.input.strides() == args.out.strides()))
      return;
    const auto stream = static_cast<Runtime::Stream>(context.stream);
    if (rows_) {
      if (args.input.element_size() == 8)
        cuda_style::launch_copy_rows<std::uint64_t>(*rows_, block_size, stream, args.input, args.out);
      else if (args.input.element_size() == 4)
        cuda_style::launch_copy_rows<std::uint32_t>(*rows_, block_size, stream, args.input, args.out);
      else
        cuda_style::launch_copy_rows<std::uint16_t>(*rows_, block_size, stream, args.input, args.out);
      const auto status = mcGetLastError();
      if (status != mcSuccess)
        throw std::runtime_error(mcGetErrorString(status));
      return;
    }
    const auto &g = execution_->geometry();
    const dim3 block(std::min<std::size_t>(block_size, g.elements));
    const dim3 grid((g.elements - 1) / block.x + 1);
    if (args.input.element_size() == 8)
      metax::launch_copy<std::uint64_t,block_size>(g,grid,block,stream,args.input,args.out);
    else if (args.input.element_size() == 4)
      metax::launch_copy<std::uint32_t,block_size>(g,grid,block,stream,args.input,args.out);
    else
      metax::launch_copy<std::uint16_t,block_size>(g,grid,block,stream,args.input,args.out);
  }

private:
  std::optional<movement::CopyRows> rows_;
  std::unique_ptr<metax::CopyExecution<Runtime, false>> execution_;
};

struct metax_native_copy final {
  static void publish(sdk::Registry &registry);
};

void metax_native_copy::publish(sdk::Registry &registry) {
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
         if (context.stream) {
           mcCtx_t current_context{}, owner{};
           if (mcCtxGetCurrent(&current_context) != mcSuccess || !current_context ||
               mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &owner) != mcSuccess ||
               owner != current_context)
             return Support::No("MetaX Copy requires a stream on the active context");
         }
         return Support::Yes();
       },
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
           -> std::unique_ptr<sdk::Kernel<Contract>> {
         if (auto direct = movement::DirectCopy::prepare(context, args)) return direct;
         const auto rows = row_layout(args);
         if (rows) return std::make_unique<CopyPlan>(args, rows);
         if (auto layout = movement::inline_copy_layout(args.input, args.out))
           return std::make_unique<cuda_style::inline_copy::Plan<submit_inline>>(*layout);
         return std::make_unique<CopyPlan>(args, std::nullopt);
       },
       device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_native_copy)

