#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>

#include "submission.h"

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kNvidia;

template <class Contract, bool Upper>
class MaskPlan final : public sdk::Implementation<Contract> {
public:
  MaskPlan(const typename Contract::Args &args, const typename Contract::Attrs &attrs)
      : metadata_(triangular_detail::Validate(args.input, attrs.diagonal, args.out)) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &) override {
    nvidia_triangular::submit<Upper>(
        args.input, args.out, metadata_, static_cast<cudaStream_t>(context.stream));
  }

private:
  triangular_detail::Metadata metadata_;
};

template <class Contract, bool Upper>
void register_mask(sdk::Registry &registry, const std::string &id) {
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const typename Contract::Args &args,
         const typename Contract::Attrs &attrs) {
        try {
          triangular_detail::Validate(args.input, attrs.diagonal, args.out);
        } catch (const std::invalid_argument &error) {
          return Support::No(error.what());
        }
        int current = -1;
        if (cudaGetDevice(&current) != cudaSuccess || current != context.device.index())
          return Support::No("NVIDIA triangular mask requires its owning device");
        return Support::Yes();
      },
      [](const Context &, const typename Contract::Args &args,
         const typename Contract::Attrs &attrs) {
        return std::make_unique<MaskPlan<Contract, Upper>>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_TRIANGULAR_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}

struct nvidia_cuda_triangular final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_triangular::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_TRIANGULAR_FROZEN_PROFILE
  register_mask<contracts::Triu, true>(registry, std::string("lm.native.nvidia.triu.0:") + contracts::Triu::hash);
  register_mask<contracts::Tril, false>(registry, std::string("lm.native.nvidia.tril.0:") + contracts::Tril::hash);
#else
  register_mask<contracts::Triu, true>(registry, "nvidia.cuda.triu");
  register_mask<contracts::Tril, false>(registry, "nvidia.cuda.tril");
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_triangular)
