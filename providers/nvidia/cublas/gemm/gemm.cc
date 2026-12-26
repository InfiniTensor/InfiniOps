#include <infini/ops/contracts/gemm.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kNvidia;

#ifdef INFINIOPS_NVIDIA_GEMM_WORKER_LEASE
// One primary context per worker. Keep no tensor, plan, stream or user
// workspace here. Acquire still performs the worker/context/math lookup;
// bind_stream still runs on every submission, including after a stream change.
class WorkerLease {
public:
  void retain(CUdevice ordinal, const std::shared_ptr<NvidiaGemmHandle> &owner) {
    if (owner == slots_[0] || owner == slots_[1])
      return;
    if (slots_[0] && slots_[1])
      return;

    CUcontext current{};
    if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
      return;
    if (!primary_) {
      unsigned flags{};
      int active{};
      CUcontext primary{};
      if (cuDevicePrimaryCtxGetState(ordinal, &flags, &active) != CUDA_SUCCESS || !active ||
          cuDevicePrimaryCtxRetain(&primary, ordinal) != CUDA_SUCCESS)
        return;
      if (primary != current) {
        cuDevicePrimaryCtxRelease(ordinal);
        return;
      }
      primary_ = primary;
      ordinal_ = ordinal;
    }
    if (current == primary_)
      slots_[slots_[0] ? 1 : 0] = owner;
  }

  ~WorkerLease() {
    // Drop our references before giving up the primary context. Plans that
    // outlive the worker retain the same lifetime obligations as before.
    if (primary_) {
      slots_[0].reset();
      slots_[1].reset();
      if (cuDevicePrimaryCtxRelease(ordinal_) != CUDA_SUCCESS)
        std::fputs("InfiniOps GEMM primary context release failed\n", stderr);
    }
  }

private:
  CUcontext primary_{};
  CUdevice ordinal_{};
  std::shared_ptr<NvidiaGemmHandle> slots_[2];
};
#endif

class GemmPlan final : public sdk::Implementation<Contract> {
public:
  GemmPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.a, args.b, args.y, attrs.trans_a.value_or(0) != 0,
                    attrs.allow_reduced_precision_reduction) {
#ifdef INFINIOPS_NVIDIA_GEMM_WORKER_LEASE
    static thread_local WorkerLease worker;
    worker.retain(static_cast<CUdevice>(args.y.device().index()), submission_.lease());
#endif
  }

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
