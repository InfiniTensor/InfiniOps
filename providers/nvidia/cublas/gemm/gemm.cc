#include <infini/ops/contracts/gemm.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kNvidia;

class GemmPlan final : public sdk::Implementation<Contract> {
public:
  GemmPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.a, args.b, args.y, attrs.trans_a.value_or(0) != 0,
                    attrs.allow_reduced_precision_reduction) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    const auto handle = submission_.bind_stream(context.stream);
    submission_.submit(handle, args.a, args.b, args.y, attrs.alpha.value_or(1.0F), 0.0F,
                       attrs.trans_a.value_or(0), attrs.trans_b.value_or(0), attrs.full_fp32);
  }

private:
  nvidia::GemmSubmission submission_;
};

struct nvidia_cublas_gemm final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cublas_gemm::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_GEMM_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.gemm.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cublas.gemm";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (!attrs.allow_split_k)
          return Support::No("cuBLAS GEMM does not qualify disabling split-K");
#ifdef INFINIOPS_NVIDIA_GEMM_FROZEN_PROFILE
        if (attrs.allow_reduced_precision_reduction)
          return Support::No("fixed GEMM requires the original reduction precision");
#endif
        if (context.device.type() != device)
          return Support::No("NVIDIA GEMM requires an NVIDIA context");
        const auto dtype = args.y.dtype();
        if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32) ||
            args.a.dtype() != dtype || args.b.dtype() != dtype)
          return Support::No("pinned NVIDIA GEMM requires matching floating-point storage");
        if (!nvidia::gemm_blas_layout(args.a) || !nvidia::gemm_blas_layout(args.b) ||
            !nvidia::gemm_blas_layout(args.y))
          return Support::No("pinned NVIDIA GEMM requires BLAS matrix strides and 32-bit launch dimensions");
        CUdevice current = -1;
        if (cuCtxGetDevice(&current) != CUDA_SUCCESS || current < 0 ||
            context.device.index() != current)
          return Support::No("NVIDIA GEMM requires its owning CUDA context");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<GemmPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_GEMM_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cublas_gemm)
