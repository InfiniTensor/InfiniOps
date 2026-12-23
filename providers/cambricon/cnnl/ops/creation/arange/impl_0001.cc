#include <infini/ops/contracts/arange.h>
#include "../../../common/runtime.h"
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Arange;
namespace vendor = cambricon::cnnl;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  const auto dtype = args.out.dtype();
  if (ctx.device.type() != device || args.out.device() != ctx.device || !ctx.stream ||
      args.out.ndim() != 1 || !args.out.IsContiguous() ||
      (dtype != DataType::kInt32 && dtype != DataType::kInt64) ||
      args.out.numel() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    return Support::No("CNNL Arange requires an int32/int64 contiguous vector on the current device and explicit stream");
  if (dtype == DataType::kInt32 &&
      (attrs.start < std::numeric_limits<std::int32_t>::min() || attrs.start > std::numeric_limits<std::int32_t>::max() ||
       attrs.step < std::numeric_limits<std::int32_t>::min() || attrs.step > std::numeric_limits<std::int32_t>::max()))
    return Support::No("CNNL Arange int32 start and step must be representable");
  int ordinal = -1;
  const auto status = cnrtGetDevice(&ordinal);
  if (status != cnrtSuccess)
    throw std::runtime_error("CNNL Arange cnrtGetDevice failed: " + std::to_string(static_cast<int>(status)));
  if (ordinal < 0 || static_cast<std::size_t>(ordinal) != ctx.device.index())
    return Support::No("CNNL Arange requires its owning current device");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
public:
  Plan(const Contract::Args &args, const Contract::Attrs &attrs)
      : start64_(attrs.start), step64_(attrs.step), is32_(args.out.dtype() == DataType::kInt32) {
    if (is32_) { start32_ = static_cast<std::int32_t>(attrs.start); step32_ = static_cast<std::int32_t>(attrs.step); }
    if (!args.out.numel()) return;
    const auto size = static_cast<std::int64_t>(args.out.numel());
    const std::int64_t stride = 1;
    handle_ = vendor::create_handle<true>();
    desc_ = vendor::create_descriptor<true>(args.out.dtype(), 1, &size, &stride);
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    vendor::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) == CNNL_STATUS_SUCCESS, "set CNNL Arange queue");
    const void *start = is32_ ? static_cast<const void *>(&start32_) : static_cast<const void *>(&start64_);
    const void *step = is32_ ? static_cast<const void *>(&step32_) : static_cast<const void *>(&step64_);
    vendor::check<true>(cnnlArange_v3(handle_.get(), start, step, desc_.get(), const_cast<void *>(args.out.data())) == CNNL_STATUS_SUCCESS, "submit CNNL Arange");
  }
private:
  std::int64_t start64_, step64_;
  std::int32_t start32_ = 0, step32_ = 0;
  bool is32_;
  vendor::Handle handle_;
  vendor::Descriptor desc_;
};
void register_arange(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.arange:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) { return std::make_unique<Plan>(args, attrs); }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_arange, register_arange)
