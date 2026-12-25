#include <infini/ops/contracts/gemm_accumulate.h>
#include <infini/ops/source_provider.h>
#include "../../../gemm/submission.h"

namespace {
using namespace infini::ops;

class Accumulate final : public sdk::Implementation<contracts::GemmAccumulate> {
  nvidia::GemmSubmission submission_;

public:
  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    CUdevice current = -1;
    if (ctx.device.type() != Device::Type::kNvidia ||
        cuCtxGetDevice(&current) != CUDA_SUCCESS || current != ctx.device.index())
      return Support::No("cuBLAS accumulation requires the owning CUDA context");
    if (a.y.dtype() != DataType::kFloat32 || !nvidia::gemm_blas_layout(a.a) ||
        !nvidia::gemm_blas_layout(a.b) || !nvidia::gemm_blas_layout(a.y))
      return Support::No("cuBLAS accumulation requires FP32 BLAS layouts");
    return Support::Yes();
  }

  Accumulate(const Context &, const Args &a, const Attrs &attrs)
      : submission_(a.a, a.b, a.y, attrs.trans_a) {}

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    submission_.submit(submission_.bind_stream(ctx.stream), a.a, a.b, a.y,
                       attrs.alpha, attrs.beta, attrs.trans_a, attrs.trans_b, true);
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, Accumulate)
