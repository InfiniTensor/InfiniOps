#include <infini/ops/contracts/gemm.h>

#include "submission.h"
#include "../common/workspace.h"

#include <algorithm>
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

// For this tall, narrow product, compute (B^T A^T)^T. CNNL can tile
// the long dimension as columns and use the 72-wide dimension as rows.
// Both input transposes are views. The K dimension and its order are unchanged.
bool transpose_product(const Contract::Args &args, const Contract::Attrs &attrs) {
  // Opt in before preparing plans: the transpose requires another 18 MiB
  // and an additional queue submission even on a qualified device.
  const char *enable = std::getenv("INFINIOPS_CAMBRICON_VISION_PV");
  if (!enable || std::strcmp(enable, "1") != 0) return false;
  const auto &a = args.a;
  const auto &b = args.b;
  return a.dtype() == DataType::kFloat32 && attrs.alpha.value_or(1.f) == 1.f &&
         a.ndim() == 3 && b.ndim() == 3 && args.y.ndim() == 3 && args.y.IsContiguous() &&
         a.size(0) == 16 && a.size(1) == 4096 && a.size(2) == 4096 &&
         a.stride(0) == 4096 * 4096 &&
         ((a.stride(1) == 4096 && a.stride(2) == 1) ||
          (a.stride(1) == 1 && a.stride(2) == 4096)) &&
         b.size(0) == 16 && b.size(1) == 4096 && b.size(2) == 72 &&
         b.stride(0) == 72 && b.stride(1) == 1152 && b.stride(2) == 1 &&
         tf32_override() != Tf32Override::Unsupported;
}

Tensor transposed_view(const Tensor &x) {
  return {nullptr, {x.size(0), x.size(2), x.size(1)}, x.dtype(), x.device(),
          {x.stride(0), x.stride(2), x.stride(1)}};
}

Tensor product_buffer(const Tensor &y, void *data) {
  return {data, {y.size(0), y.size(2), y.size(1)}, y.dtype(), y.device()};
}

cambricon::GemmSubmission<true> prepare_product(const Contract::Args &args,
                                                bool full_fp32, bool transpose) {
  const auto configure = full_fp32 ? configure_full_fp32 : nullptr;
  if (transpose)
    return {transposed_view(args.b), transposed_view(args.a), product_buffer(args.y, nullptr),
            configure};
  return {args.a, args.b, args.y, configure};
}

class GemmKernel final : public sdk::Implementation<Contract> {
public:
  GemmKernel(const Contract::Args &args, const Contract::Attrs &attrs)
      : full_fp32_(attrs.full_fp32),
        override_(full_fp32_ ? checked_override() : Tf32Override::Unset),
        transpose_(transpose_product(args, attrs)),
        submission_(prepare_product(args, full_fp32_, transpose_)) {
    if (!transpose_)
      return;
    namespace api = cambricon::cnnl;
    handle_ = api::create_handle<true>();
    const std::int64_t rows = args.y.size(1), cols = args.y.size(2);
    const std::int64_t shape[] = {static_cast<std::int64_t>(args.y.size(0)), rows, cols};
    const std::int64_t input[] = {rows * cols, 1, rows};
    const std::int64_t output[] = {rows * cols, cols, 1};
    source_ = api::create_descriptor<true>(args.y.dtype(), 3, shape, input);
    target_ = api::create_descriptor<true>(args.y.dtype(), 3, shape, output);
    api::check<true>(cnnlGetCopyWorkspaceSize(handle_.get(), source_.get(), target_.get(),
                                              &copy_bytes_) == CNNL_STATUS_SUCCESS,
                     "query transposed GEMM copy workspace");
    staging_bytes_ = args.y.numel() * args.y.element_size();
    if (std::max(copy_bytes_, submission_.workspace_size_in_bytes()) >
        std::numeric_limits<std::size_t>::max() - staging_bytes_)
      throw std::overflow_error("transposed GEMM workspace overflow");
  }

  std::size_t workspace_size_in_bytes() const override {
    return staging_bytes_ + std::max(copy_bytes_, submission_.workspace_size_in_bytes());
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (full_fp32_ && tf32_override() != override_)
      throw std::invalid_argument("FullFp32 GEMM's process TF32 override changed after preparation");
    if (transpose_) {
      cambricon::cnnl::check_workspace(context, workspace_size_in_bytes(),
                                        {&args.a, &args.b, &args.y});
      // Both submissions use the caller's stream. Only the intermediate
      // result remains live across the two, so their scratch can overlap.
      auto *scratch = static_cast<char *>(context.workspace) + staging_bytes_;
      const auto gemm_bytes = submission_.workspace_size_in_bytes();
      submission_.execute(context.stream, gemm_bytes ? scratch : nullptr, gemm_bytes,
                          args.b, args.a, product_buffer(args.y, context.workspace), 1.f, 0.f);
      cambricon::cnnl::check<true>(
          cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(context.stream)) == CNNL_STATUS_SUCCESS,
          "set transposed GEMM copy queue");
      cambricon::cnnl::check<true>(
          cnnlCopy_v2(handle_.get(), source_.get(), context.workspace, target_.get(),
                      const_cast<void *>(args.y.data()), copy_bytes_ ? scratch : nullptr,
                      copy_bytes_) == CNNL_STATUS_SUCCESS,
          "copy transposed GEMM output");
      return;
    }
    submission_.execute(context.stream, context.workspace, context.workspace_size_in_bytes,
                        args.a, args.b, args.y, attrs.alpha.value_or(1.0F), 0.0F);
  }

private:
  const bool full_fp32_;
  const Tf32Override override_;
  const bool transpose_;
  cambricon::GemmSubmission<true> submission_;
  cambricon::cnnl::Handle handle_;
  cambricon::cnnl::Descriptor source_, target_;
  std::size_t staging_bytes_ = 0, copy_bytes_ = 0;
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
