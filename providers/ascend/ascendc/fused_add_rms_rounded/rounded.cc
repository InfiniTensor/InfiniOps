#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <acl/acl.h>
#include "aclrtlaunch_infini_rms_rounded_row.h"
#include <cstring>
#include <thread>
#include <stdexcept>
namespace {
using namespace infini::ops;
using Contract = contracts::FusedAddRmsNorm;
constexpr auto device = Device::Type::kAscend;
// The external AscendC launcher has a fixed tile and a qualified grid limit.
constexpr std::size_t tile_width = 5120;
constexpr std::size_t max_rows = 8;
constexpr std::size_t address_alignment = 32;
class Rounded final : public sdk::Implementation<Contract> {
  void* stream_;
  aclrtContext owner_{};
  std::thread::id thread_ = std::this_thread::get_id();
 public:
  explicit Rounded(const Context& ctx) : stream_(ctx.stream) {
    int ordinal = -1;
    if (aclrtGetCurrentContext(&owner_) || !owner_ || aclrtGetDevice(&ordinal) || ordinal<0 ||
        static_cast<std::size_t>(ordinal)!=ctx.device.index()) throw std::runtime_error("rounded RMS needs owning device");
  }
  bool capture_safe() const override { return true; }
  void execute(const Context& ctx,const Contract::Args& a,const Contract::Attrs& attrs) override {
    aclrtContext owner{};
    if (stream_!=ctx.stream || std::this_thread::get_id()!=thread_ || aclrtGetCurrentContext(&owner) || owner!=owner_)
      throw std::invalid_argument("rounded RMS context, thread or stream changed");
    const auto status=aclrtlaunch_infini_rms_rounded_row(static_cast<uint32_t>(a.input.size(0)),stream_,
      const_cast<void*>(a.input.data()),const_cast<void*>(a.residual.data()),const_cast<void*>(a.weight->data()),attrs.epsilon);
    if (status) throw std::runtime_error("rounded RMS AscendC launch failed "+std::to_string(status));
  }
};
struct ascend_native_rounded final {
  static void publish(sdk::Registry& registry);
};

void ascend_native_rounded::publish(sdk::Registry& registry) {
  registry.add<Contract>({"ascend.ascendc.rounded_row_rms.v1",Contract::hash,
    [](const Context& ctx,const Contract::Args& a,const Contract::Attrs&){
      auto soc=aclrtGetSocName();
      if (!soc || std::strcmp(soc,"Ascend910B2C") || !ctx.stream || !a.weight ||
          a.input.ndim()!=2 || a.input.size(1)!=tile_width || a.input.size(0)==0 || a.input.size(0) > max_rows ||
          a.input.dtype()!=DataType::kBFloat16 || a.weight->dtype()!=a.input.dtype() ||
          a.residual.dtype()!=a.input.dtype() || !a.input.IsContiguous() || !a.residual.IsContiguous() || !a.weight->IsContiguous())
        return Support::No("requires qualified contiguous BF16 rounded row kernel domain");
      for(const Tensor* v : {&a.input,&a.residual,&*a.weight})
        if (reinterpret_cast<std::uintptr_t>(v->data()) % address_alignment) return Support::No("rounded RMS requires aligned storage");
      return Support::Yes();},[](const Context& ctx,const Contract::Args&,const Contract::Attrs&){
        return std::make_unique<Rounded>(ctx);},device});
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_native_rounded)
