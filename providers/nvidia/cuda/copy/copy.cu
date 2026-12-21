#include <infini/ops/contracts/copy.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/copy/submission.h"
#include "shared_metadata.h"

#include <cstdint>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;
#ifndef INFINIOPS_NVIDIA_COPY_SHARED_METADATA
#define INFINIOPS_NVIDIA_COPY_SHARED_METADATA 1
#endif
using Metadata = nvidia::copy_metadata::DescriptorStorage<Backend,
    INFINIOPS_NVIDIA_COPY_SHARED_METADATA != 0>;

class CopyPlan final : public sdk::Kernel<Contract> {
public:
  explicit CopyPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    owner_.validate(static_cast<CUstream>(context.stream));
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  const nvidia::copy_metadata::Owner owner_ = nvidia::copy_metadata::Owner::current();
  cuda_style::CopySubmission<Backend, Metadata> submission_;
};

void register_copy(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_COPY_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.copy.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.copy";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("NVIDIA Copy requires an NVIDIA context");
        constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > max_elements)
          return Support::No("pinned NVIDIA Copy exceeds the kernel index range");
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current < 0 ||
            context.device.index() != current)
          return Support::No("NVIDIA Copy requires its owning device");
        CUcontext owner = nullptr;
        if (cuCtxGetCurrent(&owner) != CUDA_SUCCESS ||
            !nvidia::copy_metadata::Owner::accepts(static_cast<CUstream>(context.stream), owner))
          return Support::No("NVIDIA Copy requires a stream in the current CUDA context");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<CopyPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_COPY_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(nvidia_cuda_copy, register_copy)
