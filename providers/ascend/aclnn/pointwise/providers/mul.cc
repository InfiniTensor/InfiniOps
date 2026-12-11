#include <infini/ops/contracts/mul.h>

#include "../execution.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Mul;
using ascend::aclnn::MulSubmission;
constexpr auto device = Device::Type::kAscend;

bool dense_or_broadcast(const Tensor &tensor) {
  std::vector<std::pair<std::size_t, std::size_t>> axes;
  for (std::size_t axis = 0; axis < tensor.ndim(); ++axis) {
    const auto size = tensor.size(axis);
    const auto stride = tensor.stride(axis);
    if (stride < 0) return false;
    if (size == 1 || stride == 0) continue;
    axes.emplace_back(static_cast<std::size_t>(stride), size);
  }
  std::sort(axes.begin(), axes.end());
  std::size_t expected = 1;
  for (const auto &[stride, size] : axes) {
    if (stride != expected || size > std::numeric_limits<std::size_t>::max() / expected)
      return false;
    expected *= size;
  }
  return true;
}

class MulPlan final : public sdk::Kernel<Contract> {
public:
  explicit MulPlan(const Contract::Args &args)
      : submission_(args.input, args.other, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    auto stream = static_cast<aclrtStream>(context.stream);
    submission_.run(stream, args.input, args.other, args.out);
  }

private:
  ascend::aclnn::DescriptorExecution<MulSubmission, false> submission_;
};

void register_mul(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.mul.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash,
       [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
         if (!context.stream || (args.out.dtype() != DataType::kFloat32 && args.out.dtype() != DataType::kBFloat16) ||
             !args.out.numel() || !dense_or_broadcast(args.input) ||
             !dense_or_broadcast(args.other) || !args.out.IsContiguous() ||
             (args.out.data() && (args.out.data() == args.input.data() ||
                                 args.out.data() == args.other.data())))
           return Support::No("Ascend Mul requires dense or zero-stride broadcast inputs and disjoint contiguous FP32/BF16 output on an explicit stream");
         return Support::Yes();
       },
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         return std::make_unique<MulPlan>(args);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_mul, register_mul)

