#include <infini/ops/contracts/bernoulli_scalar.h>
#include <infini/ops/contracts/uniform.h>

#include "../common/launch.h"
#include <aclnn_bernoulli.h>
#include <aclnn_uniform.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using aclnn::bind;
using aclnn::check;
constexpr auto device = Device::Type::kAscend;

template<class Contract>
class RandomFillPlan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
  static constexpr bool uniform = std::is_same_v<Contract, contracts::Uniform>;
  using Args = typename Contract::Args;
  using Attrs = typename Contract::Attrs;

public:
  RandomFillPlan(const Args &args, const Attrs &attrs) : output_(args.out) {
    if constexpr (!uniform) {
      probability_ = static_cast<float>(attrs.probability);
      scalar_.reset(aclCreateScalar(&probability_, ACL_FLOAT));
      if (!scalar_) throw std::runtime_error("Ascend Bernoulli scalar creation failed");
    }
  }

  void execute(const Context &context, const Args &args, const Attrs &attrs) override {
    if (!args.out.numel()) return;
    auto *output = bind(output_, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    if constexpr (uniform) {
      check(aclnnInplaceUniformGetWorkspaceSize(output, attrs.from, attrs.to,
            static_cast<std::uint64_t>(args.seed), args.offset, &bytes, &executor),
            "Ascend Uniform query");
    } else {
      check(aclnnInplaceBernoulliGetWorkspaceSize(output, scalar_.get(), args.seed,
            args.offset, &bytes, &executor), "Ascend Bernoulli query");
    }
    if (!executor) throw std::runtime_error("Ascend random fill missing executor");
    const auto stream = static_cast<aclrtStream>(context.stream);
    auto *scratch = eager_.get(context, bytes);
    if constexpr (uniform) {
      check(aclnnInplaceUniform(scratch, bytes, executor, stream), "Ascend Uniform submission");
    } else {
      check(aclnnInplaceBernoulli(scratch, bytes, executor, stream), "Ascend Bernoulli submission");
    }
  }

private:
  AclTensorCache output_;
  float probability_ = 0;
  std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)> scalar_{nullptr, aclDestroyScalar};
};

template<class Contract>
void register_fill(sdk::Registry &registry, const char *name) {
  using Args = typename Contract::Args;
  using Attrs = typename Contract::Attrs;
  const auto id = std::string(name) + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Args &args, const Attrs &) {
      int current = -1;
      if (ctx.device.type() != device || !ctx.stream ||
          args.out.numel() > std::size_t(std::numeric_limits<std::int32_t>::max()) ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != ctx.device.index())
        return Support::No("Ascend random fill requires bounded geometry and an active stream");
      return Support::Yes();
    },
    [](const Context &, const Args &args, const Attrs &attrs) {
      return std::make_unique<RandomFillPlan<Contract>>(args, attrs);
    }, device});
  registry.set_default<Contract>(device, id);
}

struct ascend_aclnn_random_fill final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_random_fill::publish(sdk::Registry &registry) {
  register_fill<contracts::Uniform>(registry, "ascend.aclnn.uniform");
  register_fill<contracts::BernoulliScalar>(registry, "ascend.aclnn.bernoulli_scalar");
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_random_fill)
