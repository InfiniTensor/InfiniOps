#include <infini/ops/contracts/embedding_dense_backward.h>
#include "../common/launch.h"
#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_clamp.h>
#include <aclnnop/aclnn_ne_tensor.h>
#include <aclnnop/aclnn_masked_fill_scalar.h>
#include <aclnnop/aclnn_embedding_dense_backward.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend;
using infini::ops::ascend::aclnn::check;
using Contract = contracts::EmbeddingDenseBackward;
constexpr auto device = Device::Type::kAscend;
using Desc = std::unique_ptr<aclTensor, decltype(&aclDestroyTensor)>;
Desc descriptor(const Tensor &tensor) {
  Desc result(BuildAclTensor(tensor), aclDestroyTensor);
  if (!result) throw std::runtime_error("Ascend EmbeddingBackward descriptor failed");
  return result;
}
#define SUBMIT(op, ...) do { \
  std::uint64_t bytes = 0; aclOpExecutor *executor = nullptr; \
  check(op##GetWorkspaceSize(__VA_ARGS__, &bytes, &executor), #op " query"); \
  if (!executor) throw std::runtime_error(#op " missing executor"); \
  auto *scratch = eager_.get(ctx, bytes); \
  check(op(scratch, bytes, executor, stream), #op " submission"); \
} while (false)

using Scalar = std::unique_ptr<aclScalar, decltype(&aclDestroyScalar)>;
template<class T>
Scalar scalar(T value, aclDataType type) {
  Scalar result(aclCreateScalar(&value, type), aclDestroyScalar);
  if (!result) throw std::runtime_error("Ascend EmbeddingBackward scalar creation failed");
  return result;
}

std::size_t aligned(std::size_t bytes) { return (bytes + 255) & ~std::size_t(255); }

class Plan final : public sdk::Implementation<Contract> {
  ascend::aclnn::EagerWorkspace eager_;
  std::size_t bytes_ = 0;
public:
  explicit Plan(const Args &a) {
    const auto count = a.indices.numel();
    if (!count) return;
    bytes_ = aligned(count * a.indices.element_size()) + aligned(count) +
             aligned(a.grad_output.numel() * sizeof(float));
    if (a.indices.dtype() == DataType::kInt64) bytes_ += aligned(count * sizeof(std::int32_t));
    if (a.grad_weight.dtype() != DataType::kFloat32)
      bytes_ += aligned(a.grad_weight.numel() * sizeof(float));
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &ctx, const Args &a, const Attrs &attrs) override {
    const auto stream = static_cast<aclrtStream>(ctx.stream);
    const auto n = std::int64_t(a.indices.numel());
    if (!n) {
      auto size = a.grad_weight.numel() * a.grad_weight.element_size();
      check(aclrtMemsetAsync(const_cast<void *>(a.grad_weight.data()), size, 0, size, stream),
            "Ascend empty EmbeddingBackward");
      return;
    }
    if (!ctx.workspace || ctx.workspace_size_in_bytes < bytes_ ||
        reinterpret_cast<std::uintptr_t>(ctx.workspace) % alignof(std::int64_t))
      throw std::invalid_argument("Ascend EmbeddingBackward requires aligned scratch");
    auto *base = static_cast<char *>(ctx.workspace);
    auto reserve = [&](std::size_t bytes) {
      auto *ptr = base;
      base += aligned(bytes);
      return ptr;
    };
    const bool wide = a.indices.dtype() == DataType::kInt64;
    const bool fp32 = a.grad_weight.dtype() == DataType::kFloat32;
    const auto last = std::int64_t(a.grad_weight.size(0)) - 1;
    auto zero = wide ? scalar(std::int64_t(0), ACL_INT64) : scalar(std::int32_t(0), ACL_INT32);
    auto bound = wide ? scalar(last, ACL_INT64) : scalar(std::int32_t(last), ACL_INT32);
    auto fill = scalar(0.0f, ACL_FLOAT);
    Tensor safe(reserve(n * a.indices.element_size()), {std::size_t(n)}, a.indices.dtype(), ctx.device);
    auto *mask_data = reserve(n);
    Tensor grad(reserve(a.grad_output.numel() * sizeof(float)), a.grad_output.shape(),
                DataType::kFloat32, ctx.device);
    Tensor idx(wide ? reserve(n * sizeof(std::int32_t)) : const_cast<void *>(safe.data()),
               a.indices.shape(), DataType::kInt32, ctx.device);
    Tensor out(fp32 ? const_cast<void *>(a.grad_weight.data())
                    : reserve(a.grad_weight.numel() * sizeof(float)),
               a.grad_weight.shape(), DataType::kFloat32, ctx.device);
    auto original = descriptor(a.indices), checked = descriptor(safe), index = descriptor(idx);
    auto input = descriptor(a.grad_output), promoted = descriptor(grad), accum = descriptor(out);
    AclTensorCache mask_vector({n}, ACL_BOOL, nullptr), mask_rows({n, 1}, ACL_BOOL, nullptr);
    auto *invalid = mask_vector.get(mask_data), *invalid_rows = mask_rows.get(mask_data);
    if (!invalid || !invalid_rows) throw std::runtime_error("Ascend EmbeddingBackward mask descriptor failed");

    // Validate in the original integer width before narrowing, including
    // INT64 extremes. Invalid labels contribute nothing to the boundary row.
    SUBMIT(aclnnClamp, original.get(), zero.get(), bound.get(), checked.get());
    SUBMIT(aclnnNeTensor, original.get(), checked.get(), invalid);
    if (wide) SUBMIT(aclnnCast, checked.get(), ACL_INT32, index.get());
    if (fp32) {
      auto bytes = a.grad_output.numel() * sizeof(float);
      check(aclrtMemcpyAsync(const_cast<void *>(grad.data()), bytes, a.grad_output.data(), bytes,
                             ACL_MEMCPY_DEVICE_TO_DEVICE, stream), "Ascend EmbeddingBackward copy gradient");
    } else {
      SUBMIT(aclnnCast, input.get(), ACL_FLOAT, promoted.get());
    }
    SUBMIT(aclnnInplaceMaskedFillScalar, promoted.get(), invalid_rows, fill.get());
    SUBMIT(aclnnEmbeddingDenseBackward, promoted.get(), index.get(),
           std::int64_t(a.grad_weight.size(0)), attrs.padding_idx, false, accum.get());
    if (!fp32) {
      auto output = descriptor(a.grad_weight);
      SUBMIT(aclnnCast, accum.get(), ToAclDtype(a.grad_weight.dtype()), output.get());
    }
  }
};
#undef SUBMIT
struct ascend_aclnn_embedding_dense_backward final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_embedding_dense_backward::publish(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.embedding_dense_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      int current = -1;
      if (ctx.device.type() != device || !ctx.stream || attrs.scale_grad_by_freq ||
          !args.indices.IsContiguous() || !args.grad_output.IsContiguous() ||
          !args.grad_weight.IsContiguous() || aclrtGetDevice(&current) != ACL_SUCCESS ||
          current != ctx.device.index())
        return Support::No("Ascend EmbeddingBackward requires contiguous gradients and unscaled frequencies");
      // Bound ACLNN dimensions and the aggregate size of aligned scratch.
      constexpr auto limit = std::numeric_limits<std::int32_t>::max();
      if (args.grad_output.numel() > limit || args.grad_weight.numel() > limit)
        return Support::No("Ascend EmbeddingBackward exceeds 32-bit vendor tensor limits");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<Plan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_embedding_dense_backward)
