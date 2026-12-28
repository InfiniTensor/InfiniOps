#include <infini/ops/contracts/floor_divide_integer_scalar.h>
#include <infini/ops/contracts/stable_sort.h>
#include "../common/launch.h"
#include <aclnnop/aclnn_floor_divide.h>
#include <aclnnop/aclnn_sort.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::bind;
using infini::ops::ascend::aclnn::check;
using Divide = contracts::FloorDivideIntegerScalar;
using Sort = contracts::StableSort;
constexpr auto device = Device::Type::kAscend;

bool active(const Context &ctx) {
  int current = -1;
  return ctx.device.type() == device && ctx.stream &&
         aclrtGetDevice(&current) == ACL_SUCCESS && current == ctx.device.index();
}

template <class Launch>
void submit(ascend::aclnn::EagerWorkspace &eager_, const Context &ctx, uint64_t bytes, aclOpExecutor *exec, Launch launch,
            const char *label) {
  if (!exec) throw std::runtime_error(std::string(label) + " returned no executor");
  const auto stream = static_cast<aclrtStream>(ctx.stream);
  auto *scratch = eager_.get(ctx, bytes);
  check(launch(scratch, bytes, exec, stream), label);
}

class FloorPlan final : public sdk::Implementation<Divide> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  FloorPlan(const Divide::Args &a, const Divide::Attrs &at)
      : input_(a.input), output_(a.out), divisor_(at.divisor),
        scalar_(aclCreateScalar(&divisor_, ACL_INT64), aclDestroyScalar) {
    if (!scalar_) throw std::runtime_error("Ascend FloorDivideIntegerScalar scalar creation failed");
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Divide::Args &a, const Divide::Attrs &) override {
    if (!a.out.numel()) return;
    uint64_t bytes = 0;
    aclOpExecutor *exec = nullptr;
    check(aclnnFloorDividesGetWorkspaceSize(bind(input_, a.input), scalar_.get(),
                                           bind(output_, a.out), &bytes, &exec),
          "aclnnFloorDivides query");
    submit(eager_, ctx, bytes, exec, aclnnFloorDivides, "aclnnFloorDivides");
  }

private:
  AclTensorCache input_, output_;
  int64_t divisor_;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> scalar_;
};

class SortPlan final : public sdk::Implementation<Sort> {
  ascend::aclnn::EagerWorkspace eager_;
public:
  explicit SortPlan(const Sort::Args &a)
      : input_(a.input), values_(a.values), indices_(a.indices) {}
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Sort::Args &a, const Sort::Attrs &at) override {
    if (!a.input.numel()) return;
    uint64_t bytes = 0;
    aclOpExecutor *exec = nullptr;
    check(aclnnSortGetWorkspaceSize(bind(input_, a.input), true, 0, at.descending,
                                    bind(values_, a.values), bind(indices_, a.indices),
                                    &bytes, &exec), "aclnnSort query");
    submit(eager_, ctx, bytes, exec, aclnnSort, "aclnnSort");
  }

private:
  AclTensorCache input_, values_, indices_;
};

struct ascend_aclnn_integer_index final {
  static void publish(sdk::Registry &r);
};

void ascend_aclnn_integer_index::publish(sdk::Registry &r) {
  const auto div_id = std::string("ascend.aclnn.floor_divide_integer_scalar:") + Divide::hash;
  const auto sort_id = std::string("ascend.aclnn.stable_sort:") + Sort::hash;
  r.add<Divide>({div_id, Divide::hash,
    [](const Context &ctx, const Divide::Args &a, const Divide::Attrs &at) {
      if (!active(ctx) || !a.input.IsContiguous() || !a.out.IsContiguous())
        return Support::No("Ascend integer floor division needs contiguous tensors on an active stream");
      if (a.input.dtype() == DataType::kInt32 && at.divisor > std::numeric_limits<int32_t>::max())
        return Support::No("Ascend integer floor division requires divisor within input dtype");
      return Support::Yes();
    },
    [](const Context &, const Divide::Args &a, const Divide::Attrs &at) {
      return std::make_unique<FloorPlan>(a, at);
    }, device});
  r.add<Sort>({sort_id, Sort::hash,
    [](const Context &ctx, const Sort::Args &, const Sort::Attrs &) {
      return active(ctx) ? Support::Yes() : Support::No("Ascend stable sort needs an active stream");
    },
    [](const Context &, const Sort::Args &a, const Sort::Attrs &) {
      return std::make_unique<SortPlan>(a);
    }, device});
  r.set_default<Divide>(device, div_id);
  r.set_default<Sort>(device, sort_id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_integer_index)
