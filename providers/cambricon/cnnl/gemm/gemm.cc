#include <infini/ops/contracts/gemm.h>

#include "submission.h"

#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kCambricon;

bool fits_cnnl_descriptor(const Tensor &matrix) {
  constexpr int limit = std::numeric_limits<int>::max();
  for (std::size_t axis = 0; axis < matrix.ndim(); ++axis) {
    const auto stride = matrix.stride(axis);
    if (matrix.size(axis) > limit || stride < 0 || stride > limit)
      return false;
  }
  return matrix.stride(-2) > 0 && matrix.stride(-1) > 0;
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  if (attrs.full_fp32)
    return Support::No("Cambricon GEMM slot 0 has no FullFp32 precision policy");
  if (attrs.trans_a.value_or(0) || attrs.trans_b.value_or(0))
    return Support::No("Cambricon GEMM uses matrix strides instead of transpose flags");
  const auto dtype = args.y.dtype();
  if ((dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32) ||
      args.a.dtype() != dtype || args.b.dtype() != dtype)
    return Support::No("Cambricon GEMM requires matching FP16, BF16 or FP32 matrices");
  if (!fits_cnnl_descriptor(args.a) || !fits_cnnl_descriptor(args.b) ||
      !fits_cnnl_descriptor(args.y))
    return Support::No("Cambricon GEMM layout exceeds the CNNL descriptor domain");
  return Support::Yes();
}

class GemmKernel final : public sdk::Kernel<Contract> {
public:
  explicit GemmKernel(const Contract::Args &args) : submission_(args.a, args.b, args.y) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.execute(context.stream, context.workspace, context.workspace_size_in_bytes,
                        args.a, args.b, args.y, attrs.alpha.value_or(1.0F), 0.0F);
  }

private:
  cambricon::GemmSubmission<true> submission_;
};

void register_gemm(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.gemm.0:") + Contract::hash;
  registry.add<Contract>(
      {id, Contract::hash, supports,
       [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
         return std::make_unique<GemmKernel>(args);
       }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_gemm, register_gemm)
