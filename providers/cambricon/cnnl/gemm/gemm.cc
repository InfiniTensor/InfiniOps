#include <infini/ops/contracts/gemm.h>

#include "submission.h"

#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kCambricon;

// The process override takes precedence over the CNNL descriptor. Keep
// unset and explicitly disabled distinct for execution of a prepared plan.
enum class Tf32Override { Unset, Disabled, Unsupported };

Tf32Override tf32_override() {
  const char *value = std::getenv("CAMBRICON_TF32_OVERRIDE");
  if (!value)
    return Tf32Override::Unset;
  return std::strcmp(value, "0") == 0 ? Tf32Override::Disabled : Tf32Override::Unsupported;
}

Tf32Override checked_override() {
  const auto value = tf32_override();
  if (value == Tf32Override::Unsupported)
    throw std::invalid_argument("FullFp32 GEMM requires CAMBRICON_TF32_OVERRIDE unset or 0");
  return value;
}

void configure_full_fp32(cnnlMatMulDescriptor_t descriptor) {
#ifdef INFINIOPS_CAMBRICON_GEMM_FULL_FP32
  const cnnlDataType_t compute = CNNL_DTYPE_FLOAT;
  const std::int32_t allow_tf32 = 0;
  cambricon::cnnl::check<true>(
      cnnlSetMatMulDescAttr(descriptor, CNNL_MATMUL_DESC_COMPUTE_TYPE,
                           &compute, sizeof(compute)) == CNNL_STATUS_SUCCESS,
      "set FullFp32 GEMM compute type");
  cambricon::cnnl::check<true>(
      cnnlSetMatMulDescAttr(descriptor, CNNL_MATMUL_ALLOW_TF32,
                           &allow_tf32, sizeof(allow_tf32)) == CNNL_STATUS_SUCCESS,
      "disable FullFp32 GEMM TF32");
#else
  (void)descriptor;
  throw std::invalid_argument("CNNL GEMM was built without the qualified FullFp32 policy");
#endif
}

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
  if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
    return Support::No("GEMM implementation only qualifies the default reduction policy");
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  if (attrs.full_fp32) {
#ifdef INFINIOPS_CAMBRICON_GEMM_FULL_FP32
    if (args.a.dtype() != DataType::kFloat32 || args.b.dtype() != DataType::kFloat32 ||
        args.y.dtype() != DataType::kFloat32)
      return Support::No("Cambricon FullFp32 GEMM requires FP32 matrices");
    if (tf32_override() == Tf32Override::Unsupported)
      return Support::No("Cambricon FullFp32 GEMM requires CAMBRICON_TF32_OVERRIDE unset or 0");
#else
    return Support::No("Cambricon GEMM was built without the qualified FullFp32 policy");
#endif
  }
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

// This permission allows the strict CNNL descriptor, but its reduction
// order can differ from the ordered BANG fallback. Require explicit selection.
Support dense_bf16(const Context &ctx, const Contract::Args &args, Contract::Attrs attrs) {
  const auto compact = [](const Tensor &x) {
    return x.ndim() == 2 && (x.IsContiguous() ||
        (x.stride(0) == 1 && x.stride(1) == x.size(0)));
  };
  if (!attrs.allow_reduced_precision_reduction || args.y.dtype() != DataType::kBFloat16 ||
      args.y.ndim() != 2 || !args.y.IsContiguous() || !compact(args.a) || !compact(args.b))
    return Support::No("CNNL variant requires dense 2D BF16 and reduced precision permission");
  attrs.allow_reduced_precision_reduction = false;
  return supports(ctx, args, attrs);
}

class GemmKernel final : public sdk::Implementation<Contract> {
public:
  GemmKernel(const Contract::Args &args, const Contract::Attrs &attrs)
      : full_fp32_(attrs.full_fp32),
        override_(full_fp32_ ? checked_override() : Tf32Override::Unset),
        submission_(args.a, args.b, args.y, full_fp32_ ? configure_full_fp32 : nullptr) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (full_fp32_ && tf32_override() != override_)
      throw std::invalid_argument("FullFp32 GEMM's process TF32 override changed after preparation");
    submission_.execute(context.stream, context.workspace, context.workspace_size_in_bytes,
                        args.a, args.b, args.y, attrs.alpha.value_or(1.0F), 0.0F);
  }

private:
  const bool full_fp32_;
  const Tf32Override override_;
  cambricon::GemmSubmission<true> submission_;
};

struct cambricon_cnnl_gemm final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_gemm::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.gemm.0:") + Contract::hash;
  auto prepare = [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
    return std::make_unique<GemmKernel>(args, attrs);
  };
  registry.add<Contract>({id, Contract::hash, supports, prepare, device});
  registry.add_variant<Contract>(
      {"cambricon.cnnl.gemm.dense_bf16", Contract::hash, dense_bf16, prepare, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_gemm)
