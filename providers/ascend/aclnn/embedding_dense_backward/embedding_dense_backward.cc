#include <infini/ops/contracts/embedding_dense_backward.h>
#include "../common/launch.h"
#include <aclnnop/aclnn_cast.h>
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
struct HostFree { void operator()(void *ptr) const { if (ptr) aclrtFreeHost(ptr); } };
Desc descriptor(const Tensor &tensor) {
  Desc result(BuildAclTensor(tensor), aclDestroyTensor);
  if (!result) throw std::runtime_error("Ascend EmbeddingBackward descriptor failed");
  return result;
}
#define SUBMIT(op, ...) do { \
  std::uint64_t bytes = 0; aclOpExecutor *executor = nullptr; \
  check(op##GetWorkspaceSize(__VA_ARGS__, &bytes, &executor), #op " query"); \
  if (!executor) throw std::runtime_error(#op " missing executor"); \
  auto &scratch = GetWorkspacePool().Ensure(stream, bytes); \
  check(op(scratch.buf, bytes, executor, stream), #op " submission"); \
} while (false)

class Plan final : public sdk::Implementation<Contract> {
public:
  explicit Plan(const Contract::Args &args)
      : bytes_((args.indices.numel() + args.grad_output.numel() + args.grad_weight.numel()) * 4) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  bool capture_safe() const override { return false; }
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) override {
    const auto stream = static_cast<aclrtStream>(ctx.stream);
    const auto count = args.indices.numel();
    if (!ctx.workspace || reinterpret_cast<std::uintptr_t>(ctx.workspace) % alignof(float) != 0)
      throw std::invalid_argument("Ascend EmbeddingBackward workspace must be float-aligned");
    void *host = nullptr;
    check(aclrtMallocHost(&host, count * sizeof(std::int64_t)), "Ascend EmbeddingBackward pinned control");
    std::unique_ptr<void, HostFree> control(host);
    try {
      check(aclrtMemcpyAsync(host, count * sizeof(std::int64_t), args.indices.data(),
                             count * sizeof(std::int64_t), ACL_MEMCPY_DEVICE_TO_HOST, stream),
            "Ascend EmbeddingBackward index read");
      check(aclrtSynchronizeStream(stream), "Ascend EmbeddingBackward index completion");
    } catch (...) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate();
      throw;
    }
    const auto *indices = static_cast<const std::int64_t *>(host);
    for (std::size_t i = 0; i < count; ++i) {
      if (indices[i] < 0 || std::uint64_t(indices[i]) >= args.grad_weight.size(0))
        throw std::out_of_range("Ascend EmbeddingBackward index out of range");
    }
    auto *base = static_cast<char *>(ctx.workspace);
    Tensor idx(base, args.indices.shape(), DataType::kInt32, ctx.device);
    base += count * sizeof(std::int32_t);
    Tensor grad(base, args.grad_output.shape(), DataType::kFloat32, ctx.device);
    base += args.grad_output.numel() * sizeof(float);
    Tensor out(base, args.grad_weight.shape(), DataType::kFloat32, ctx.device);
    auto input = descriptor(args.grad_output), promoted = descriptor(grad);
    auto original_index = descriptor(args.indices), index = descriptor(idx);
    auto accum = descriptor(out), output = descriptor(args.grad_weight);
    try {
      SUBMIT(aclnnCast, original_index.get(), ACL_INT32, index.get());
      SUBMIT(aclnnCast, input.get(), ACL_FLOAT, promoted.get());
      SUBMIT(aclnnEmbeddingDenseBackward, promoted.get(), index.get(),
             std::uint64_t(args.grad_weight.size(0)), std::uint64_t(attrs.padding_idx), false, accum.get());
      SUBMIT(aclnnCast, accum.get(), ACL_BF16, output.get());
      check(aclrtSynchronizeStream(stream), "Ascend EmbeddingBackward completion");
    } catch (...) {
      if (aclrtSynchronizeStream(stream) != ACL_SUCCESS) std::terminate();
      throw;
    }
  }
private:
  std::size_t bytes_;
};
#undef SUBMIT
void register_provider(sdk::Registry &registry) {
  const std::string id = std::string("ascend.aclnn.embedding_dense_backward:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
      int current = -1;
      if (ctx.device.type() != device || !ctx.stream || args.grad_output.dtype() != DataType::kBFloat16 ||
          args.indices.dtype() != DataType::kInt64 || attrs.padding_idx != -1 || attrs.scale_grad_by_freq ||
          !args.indices.numel() || !args.indices.IsContiguous() || !args.grad_output.IsContiguous() ||
          !args.grad_weight.IsContiguous() || args.grad_weight.size(0) > std::numeric_limits<std::int32_t>::max() ||
          aclrtGetDevice(&current) != ACL_SUCCESS || current != ctx.device.index())
        return Support::No("Ascend EmbeddingBackward requires nonempty BF16, int64 indices, no padding or frequency scaling");
      constexpr auto limit = std::numeric_limits<std::size_t>::max() / 4;
      if (args.indices.numel() > std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t) ||
          args.indices.numel() > limit || args.grad_output.numel() > limit - args.indices.numel() ||
          args.grad_weight.numel() > limit - args.indices.numel() - args.grad_output.numel())
        return Support::No("Ascend EmbeddingBackward workspace overflow");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
      return std::make_unique<Plan>(args);
    }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace
INFINIOPS_REGISTER_PROVIDER_SET(ascend_aclnn_embedding_dense_backward, register_provider)
