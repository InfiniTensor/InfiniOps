#include <infini/ops/contracts/bool_row_indices.h>
#include <acl/acl.h>
#include "aclrtlaunch_infini_bool_rows.h"
#include "../../common/lazy_ascendc.h"
#include "../../common/stream_binding.h"
#include "bool_rows_pin.h"
#include <memory>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::BoolRowIndices;
using Binding = ascend::cann91::Binding;
using Launch = decltype(&aclrtlaunch_infini_bool_rows);
constexpr auto device = Device::Type::kAscend;

class Plan final : public sdk::Implementation<Contract> {
public:
  explicit Plan(const Context &context)
      : binding_(Binding::require(context)),
        launch_(ascend::cann91::resolve<Launch>("libinfiniops_ascend_bool_rows.so",
          INFINIOPS_BOOL_ROWS_SHA256, "aclrtlaunch_infini_bool_rows", binding_.stream)) {}
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    binding_.validate(ctx);
    if (failed_ || worker_ != std::this_thread::get_id())
      throw std::runtime_error("Ascend BoolRowIndices needs a valid plan on its original worker");
    auto status = launch_(1, binding_.stream, const_cast<void *>(a.input.data()),
                          const_cast<void *>(a.out.data()), a.input.numel(), attrs.scatter);
    if (status != ACL_SUCCESS) {
      failed_ = true;
      throw std::runtime_error("Ascend BoolRowIndices launch failed " + std::to_string(status));
    }
  }
private:
  Binding binding_;
  Launch launch_;
  std::thread::id worker_ = std::this_thread::get_id();
  bool failed_ = false;
};

struct ascend_ascendc_bool_row_indices final {
  static void publish(sdk::Registry &r);
};

void ascend_ascendc_bool_row_indices::publish(sdk::Registry &r) {
  const std::string id = "ascend.ascendc.bool_row_indices.v1";
  r.add<Contract>({id, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
        if (!Binding::current(ctx).owner || !a.input.IsContiguous() || !a.out.IsContiguous())
          return Support::No("Ascend BoolRowIndices requires contiguous tensors and a valid stream");
        if (a.input.numel() >= UINT32_MAX)
          return Support::No("Ascend BoolRowIndices exceeds device indexing range");
        return Support::Yes();
      },
      [](const Context &ctx, const Contract::Args &, const Contract::Attrs &) {
        return std::make_unique<Plan>(ctx);
      }, device});
  r.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_bool_row_indices)
