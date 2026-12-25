#include <infini/ops/contracts/i8_gemm.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::I8Gemm;
using Submission = nvidia_i8_gemm_detail::Submission;
constexpr auto device = Device::Type::kNvidia;

class I8GemmPlan final : public sdk::Implementation<Contract> {
public:
  explicit I8GemmPlan(const Contract::Args &args)
      : submission_(args.c, args.a, args.a_scale, args.b, args.b_scale, args.bias) {}

  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size(); }
  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(context.stream), context.workspace,
        context.workspace_size_in_bytes, args.c, args.a, args.a_scale, args.b, args.b_scale, args.bias);
  }

private:
  Submission submission_;
};

struct nvidia_cublas_i8_gemm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cublas_i8_gemm::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_I8_GEMM_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.i8_gemm.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cublas.i8_gemm";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return Submission::supports(args.c, args.a, args.a_scale, args.b, args.b_scale, args.bias)
                   ? Support::Yes() : Support::No("unsupported I8Gemm operands");
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<I8GemmPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_I8_GEMM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cublas_i8_gemm)
