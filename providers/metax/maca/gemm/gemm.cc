#include <infini/ops/contracts/gemm.h>

#include "../../../common/cuda_style/gemm/layout.h"
#include "../common/primary_handle.h"
#include "submission.h"
#ifdef INFINIOPS_METAX_RETIRE_GEMM_WORKERS
#include "worker_retirement.h"
#endif
#include "vision_pv.h"
#include "transposed_fp32.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Gemm;
constexpr auto device = Device::Type::kMetax;

using metax::ContextIdentity;
using metax::current_context;

struct GemmLibrary {
  using Handle = mcblasHandle_t;
  static constexpr const char *name = "GEMM";
  static constexpr auto success = MCBLAS_STATUS_SUCCESS;
  static constexpr auto create = mcblasCreate;
  static constexpr auto destroy = mcblasDestroy;
};

class GemmPlan final : public sdk::Implementation<Contract> {
public:
  GemmPlan(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.a, args.b, args.y, attrs.trans_a.value_or(0)),
        ordinal_(context.device.index()), owner_(current_context()),
        pv_(metax::vision_pv::matches(args, attrs)),
        dv_workspace_(metax::transposed_fp32::eligible(args, attrs, ordinal_)
                          ? metax::transposed_fp32::workspace(args.y.size(0)) : 0) {}

  std::size_t workspace_size_in_bytes() const override {
    if (pv_) return metax::vision_pv::bytes;
    return dv_workspace_;
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (!(current_context() == owner_))
      throw std::invalid_argument("MetaX GEMM requires its preparing native context");
#ifdef INFINIOPS_METAX_RETIRE_GEMM_WORKERS
    const auto live = metax::WorkerRetirement<GemmLibrary>::acquire();
#endif
    const auto handle = metax::primary_handle<GemmLibrary>(ordinal_, owner_);
#ifdef INFINIOPS_METAX_RETIRE_GEMM_WORKERS
    metax::WorkerRetirement<GemmLibrary>::install();
#endif
    submission_.bind_stream(handle, static_cast<mcStream_t>(context.stream));
    const auto submit = [&] {
      if (pv_) return metax::vision_pv::run(handle, context, args);
      if (dv_workspace_ && metax::transposed_fp32::submit(handle, context, args)) return;
      submission_.run(handle, args.a, args.b, args.y, attrs.trans_a.value_or(0),
                      attrs.trans_b.value_or(0), attrs.alpha.value_or(1.0f), 0.0f,
                      attrs.full_fp32);
    };
    if (!attrs.full_fp32) {
      submit();
      return;
    }
    // Keep the frozen default path unchanged. A strict FP32 request explicitly
    // selects the vendor's pedantic mode on this thread-owned handle, then
    // restores the prior mode so a later prepared plan cannot inherit it.
    const auto check_mode = [](mcblasStatus_t status, const char *operation) {
      if (status != MCBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("MetaX GEMM ") + operation +
                                 " failed: " + std::to_string(status));
    };
    mcblasMath_t previous = MCBLAS_DEFAULT_MATH;
    check_mode(mcblasGetMathMode(handle, &previous), "query math mode");
    check_mode(mcblasSetMathMode(handle, MCBLAS_PEDANTIC_MATH), "select full FP32");
    try {
      mcblasMath_t actual = MCBLAS_DEFAULT_MATH;
      check_mode(mcblasGetMathMode(handle, &actual), "verify full FP32");
      if (actual != MCBLAS_PEDANTIC_MATH)
        throw std::runtime_error("MetaX GEMM did not select the requested full FP32 mode");
      submit();
    } catch (const std::exception &error) {
      const auto restored = mcblasSetMathMode(handle, previous);
      if (restored != MCBLAS_STATUS_SUCCESS)
        throw std::runtime_error("MetaX GEMM restore math mode failed: " +
            std::to_string(restored) + "; original failure: " + error.what());
      throw;
    } catch (...) {
      check_mode(mcblasSetMathMode(handle, previous),
                 "restore math mode after non-standard exception");
      throw;
    }
    check_mode(mcblasSetMathMode(handle, previous), "restore math mode");
  }

private:
  const metax::GemmSubmission submission_;
  const int ordinal_;
  const ContextIdentity owner_;
  // PV and dV require opposite physical layouts for A.
  const bool pv_;
  const std::size_t dv_workspace_;
};

// The heads of [tokens, heads, width] interleave without overlapping.
// For each token h owns [h * width, (h + 1) * width). The ordinary BLAS
// layout check separates whole matrix spans and would pack both operands.
// GemmSubmission already passes these leading and batch strides to mcBLAS.
template<int heads>
bool interleaved_qk(const Contract::Args &args, const Contract::Attrs &attrs) {
  constexpr int tokens = 4096, width = 72;
  const auto &a = args.a, &b = args.b, &y = args.y;
  // Training SDPA promotes BF16 Q and K before this same batched product.
  const auto storage = attrs.full_fp32 ? DataType::kFloat32 : DataType::kBFloat16;
  if (a.dtype() != storage || b.dtype() != storage || y.dtype() != storage ||
      a.ndim() != 3 || b.ndim() != 3 || y.ndim() != 3 ||
      attrs.trans_a.value_or(0) || attrs.alpha.value_or(1.f) != 1.f ||
      !y.IsContiguous() || y.size(0) != heads || y.size(1) != tokens || y.size(2) != tokens)
    return false;
  const auto head_view = [](const Tensor &t, bool transpose) {
    const int row = transpose ? 2 : 1, col = transpose ? 1 : 2;
    return t.size(0) == heads && t.size(row) == tokens && t.size(col) == width &&
           t.stride(0) == width && t.stride(row) == heads * width && t.stride(col) == 1;
  };
  return head_view(a, false) && head_view(b, !attrs.trans_b.value_or(0));
}

Support qualify_gemm(const Context &context, const Contract::Args &args,
                     const Contract::Attrs &attrs) {
  // Permission to reduce at lower precision still allows FP32 accumulation.
  const bool qk = interleaved_qk<8>(args, attrs);
  if (!attrs.allow_split_k || (attrs.allow_reduced_precision_reduction && !qk))
    return Support::No("GEMM implementation only qualifies the default reduction policy");
  if (attrs.full_fp32 && args.a.dtype() != DataType::kFloat32)
    return Support::No("MetaX full FP32 GEMM requires FP32 storage");
  int current = -1;
  if (mcGetDevice(&current) != mcSuccess ||
      current != context.device.index())
    return Support::No("MetaX GEMM requires its owning device");
  const auto native_context = current_context();
  if (!native_context.context)
    return Support::No("MetaX GEMM requires an active native context");
  if (context.stream) {
    mcCtx_t stream_context{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &stream_context) !=
            mcSuccess ||
        stream_context != native_context.context)
      return Support::No("MetaX GEMM requires a stream in the active native context");
  }
#ifdef INFINIOPS_METAX_RETIRE_GEMM_WORKERS
  const auto live = metax::WorkerRetirement<GemmLibrary>::acquire();
#endif
  if (!metax::is_active_primary<GemmLibrary>(current, native_context))
    return Support::No("MetaX GEMM supports the runtime primary context");
  if (qk) return Support::Yes();
  // Only the strict FP32 T/N submission with a transposed B view was
  // verified for 16 heads. Keep the reverse product (dKt) on its packed path.
  const bool scores = attrs.full_fp32 && !attrs.trans_b.value_or(0) &&
                      interleaved_qk<16>(args, attrs);
  if ((scores || metax::vision_pv::matches(args, attrs)) &&
      metax::transposed_fp32::validated_runtime(current))
    return Support::Yes();
#ifdef INFINIOPS_METAX_INTERLEAVED_DV
  if (!args.b.IsContiguous() && metax::transposed_fp32::eligible(args, attrs, current))
    return Support::Yes();
#endif
  return cuda_style::qualify_gemm_storage(args);
}

struct metax_maca_gemm final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_gemm::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.gemm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, qualify_gemm,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<GemmPlan>(context, args, attrs);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_gemm)
