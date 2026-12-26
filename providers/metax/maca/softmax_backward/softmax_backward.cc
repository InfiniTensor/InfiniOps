#include <infini/ops/contracts/softmax_backward.h>
#include "../common/synchronous_dnn.h"
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>
#ifdef INFINIOPS_METAX_SOFTMAX_BACKWARD_ROWS
#include "rows.cuh"
#include "ordered.cuh"
#endif
#include <climits>
#include <mutex>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::SoftmaxBackward;
constexpr auto device = Device::Type::kMetax;

void check(mcdnnStatus_t status) {
  if (status != MCDNN_STATUS_SUCCESS)
    throw std::runtime_error(std::string("MetaX SoftmaxBackward: ") + mcdnnGetErrorString(status));
}
Support supports(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
  const auto &x = a.output;
  const auto rank = static_cast<int64_t>(x.ndim());
  const auto axis = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
  const auto type = x.dtype();
  int current = -1;
  if (ctx.device.type() != device || rank <= 0 || axis != rank - 1 ||
      (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16) ||
      !a.grad_output.IsContiguous() || !x.IsContiguous() || !a.grad_input.IsContiguous() ||
      mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
    return Support::No("MetaX SoftmaxBackward requires active device, contiguous floating tensors and last axis");
  const auto width = x.size(x.ndim() - 1);
  if (width > INT_MAX || (width && x.numel() / width > std::size_t(INT_MAX) / width))
    return Support::No("MetaX SoftmaxBackward exceeds MCDNN int32 geometry");
  const auto active = metax::current_context();
  mcCtx_t owner{};
  if ((x.numel() && !active.context) ||
      (ctx.stream && (mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess ||
                      !active.context || owner != active.context)))
    return Support::No("MetaX SoftmaxBackward requires a stream on the active context");
  return Support::Yes();
}

class Plan final : public sdk::Implementation<Contract> {
  metax::SynchronousDnn dnn_;
  mcdnnTensorDescriptor_t descriptor_{};
  bool empty_ = false;
#ifdef INFINIOPS_METAX_SOFTMAX_BACKWARD_ROWS
  bool ordered_ = false;
#endif
  std::mutex mutex_;
  void destroy() noexcept {
    if (descriptor_) mcdnnDestroyTensorDescriptor(descriptor_);
  }
public:
  explicit Plan(const Contract::Args &a, bool rows = false) : empty_(a.output.numel() == 0) {
    if (empty_) return;
    if (rows) return;
#ifdef INFINIOPS_METAX_SOFTMAX_BACKWARD_ROWS
    // Keep a descriptor for unaligned rebindings of the same plan.
    ordered_ = metax::softmax_backward::ordered_vision(a.output);
#endif
    try {
      check(mcdnnCreateTensorDescriptor(&descriptor_));
      const auto type = a.output.dtype() == DataType::kFloat32 ? MCDNN_DATA_FLOAT :
                        a.output.dtype() == DataType::kFloat16 ? MCDNN_DATA_HALF : MCDNN_DATA_BFLOAT16;
      const auto width = a.output.size(a.output.ndim() - 1);
      check(mcdnnSetTensor4dDescriptor(descriptor_, MCDNN_TENSOR_NCHW, type,
                                      int(a.output.numel() / width), int(width), 1, 1));
    } catch (...) { destroy(); throw; }
  }
  ~Plan() override { destroy(); }
  Support binding_support(const Context &) const override {
    return empty_ ? Support::Yes() : dnn_.binding_support();
  }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &) override {
    if (empty_) return;
    std::lock_guard<std::mutex> lock(mutex_);
    const auto stream = static_cast<mcStream_t>(ctx.stream);
#ifdef INFINIOPS_METAX_SOFTMAX_BACKWARD_ROWS
    if (!descriptor_ || (ordered_ && metax::softmax_backward::vector_aligned(a))) {
      if (!dnn_.binding_support() || !metax_training::Backend::current(ctx))
        throw std::invalid_argument("MetaX SoftmaxBackward requires its preparing context and stream");
      if (ordered_)
        metax::softmax_backward::launch_ordered(a, stream);
      else if (a.output.dtype() == DataType::kFloat32)
        metax::softmax_backward::launch<float>(a, stream);
      else
        metax::softmax_backward::launch<metax_training::Backend::BFloat16>(a, stream);
      const auto sync = mcStreamSynchronize(stream);
      if (sync != mcSuccess) throw std::runtime_error(mcGetErrorString(sync));
      return;
    }
#endif
    dnn_.with_handle(ctx, [&](mcdnnHandle_t handle) {
      float alpha = 1, beta = 0;
      const auto status = mcdnnSoftmaxBackward(handle, MCDNN_SOFTMAX_ACCURATE,
          MCDNN_SOFTMAX_MODE_INSTANCE, &alpha, descriptor_, a.output.data(),
          descriptor_, a.grad_output.data(), &beta, descriptor_,
          const_cast<void *>(a.grad_input.data()));
      // MCDNN does not document descriptor lifetime after asynchronous submission.
      const auto sync = mcStreamSynchronize(stream);
      if (sync != mcSuccess) throw std::runtime_error(mcGetErrorString(sync));
      check(status);
    });
  }
};
struct metax_maca_softmax_backward final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_softmax_backward::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.mcdnn.softmax_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
      return std::make_unique<Plan>(a);
    }, device});
  registry.set_default<Contract>(device, id);
#ifdef INFINIOPS_METAX_SOFTMAX_BACKWARD_ROWS
  // Keep the mcDNN result and reduction order for unpinned callers.
  registry.add_variant<Contract>({
      std::string("metax.maca.softmax_backward.rows:") + Contract::hash, Contract::hash,
      [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) {
        auto result = supports(ctx, a, attrs);
        if (!result) return result;
        if (!a.output.numel() || !metax::softmax_backward::use_rows(a.output))
          return Support::No("MetaX row backward requires FP32/BF16 width 256..1025 or 4096");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &a, const Contract::Attrs &) {
        return std::make_unique<Plan>(a, true);
      }, device});
#endif
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_softmax_backward)
