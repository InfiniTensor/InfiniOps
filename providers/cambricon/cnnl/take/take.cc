#include <infini/ops/contracts/take.h>

#include "../common/runtime.h"
#include "../common/workspace.h"
#include "launch.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using namespace cambricon;
using Contract = contracts::Take;
constexpr auto device = Device::Type::kCambricon;
constexpr std::size_t alignment = 256;

void check_runtime(cnrtRet_t result, const char *operation) {
  if (result != cnrtSuccess)
    throw std::runtime_error(std::string(operation) + " failed: " +
                             std::to_string(static_cast<int>(result)));
}

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
  using Limits = std::numeric_limits<int>;
  if (!ctx.stream || args.input.ndim() != 1 || args.index.ndim() != 1 ||
      args.out.ndim() != 1 || args.input.device() != ctx.device ||
      args.index.device() != ctx.device || args.out.device() != ctx.device ||
      !args.input.IsContiguous() || !args.index.IsContiguous() || !args.out.IsContiguous() ||
      (args.input.dtype() != DataType::kInt32 && args.input.dtype() != DataType::kInt64 &&
       args.input.dtype() != DataType::kFloat32) ||
      args.input.numel() > Limits::max() || args.index.numel() > Limits::max() - 16384)
    return Support::No("Cambricon Take requires contiguous one-dimensional int32/int64/float32 data");
  int current = -1;
  if (cnrtGetDevice(&current) != cnrtSuccess || current != ctx.device.index())
    return Support::No("Cambricon Take requires its owning current device");
  return Support::Yes();
}

class TakeKernel final : public sdk::Implementation<Contract> {
public:
  TakeKernel(const Context &ctx, const Contract::Args &args)
      : count_(args.index.numel()), input_count_(args.input.numel()) {
    if (!count_) return;
    const std::int64_t length = static_cast<std::int64_t>(count_);
    const std::int64_t input_length = static_cast<std::int64_t>(input_count_);
    constexpr std::int64_t stride = 1;
    handle_ = cnnl::create_handle<true>();
    input_ = cnnl::create_descriptor<true>(args.input.dtype(), 1, &input_length, &stride);
    index_ = cnnl::create_descriptor<true>(DataType::kInt64, 1, &length, &stride);
    output_ = cnnl::create_descriptor<true>(args.out.dtype(), 1, &length, &stride);
    set_queue(ctx);
    cnnl::check<true>(cnnlGetGatherWorkspaceSize(handle_.get(), input_.get(), index_.get(),
                     output_.get(), 0, &gather_bytes_) == CNNL_STATUS_SUCCESS,
                     "cnnlGetGatherWorkspaceSize");
    index_bytes_ = count_ * sizeof(std::int64_t);
    const auto used = index_bytes_ + sizeof(Flags);
    static_assert(std::numeric_limits<std::size_t>::digits >= 64);
    gather_offset_ = (used + alignment - 1) / alignment * alignment;
    if (gather_bytes_ > std::numeric_limits<std::size_t>::max() - gather_offset_)
      throw std::overflow_error("Cambricon Take workspace size overflow");
  }

  std::size_t workspace_size_in_bytes() const override { return gather_offset_ + gather_bytes_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!count_) return;
    auto *scratch = static_cast<std::byte *>(ctx.workspace);
    cnnl::check_workspace(ctx, workspace_size_in_bytes(), {&args.input, &args.index, &args.out});
    auto *normalized = reinterpret_cast<std::int64_t *>(scratch);
    auto *flags = reinterpret_cast<std::int32_t *>(scratch + index_bytes_);
    auto queue = static_cast<cnrtQueue_t>(ctx.stream);
    check_runtime(cambricon_normalize_take_indices(static_cast<const std::int64_t *>(args.index.data()),
                  normalized, flags, static_cast<int>(count_), static_cast<std::int64_t>(input_count_),
                  queue), "Cambricon Take index normalization");
    check_runtime(cnrtQueueSync(queue), "Cambricon Take validation completion");
    Flags result{};
    check_runtime(cnrtMemcpy(result.data(), flags, sizeof(result), cnrtMemcpyDevToHost),
                  "Cambricon Take validation flags");
    if (std::any_of(result.begin(), result.end(), [](auto flag) { return flag != 0; }))
      throw std::out_of_range("Cambricon Take index is out of bounds");
    set_queue(ctx);
    cnnl::check<true>(cnnlGather_v2(handle_.get(), 0, input_.get(), args.input.data(),
                      index_.get(), normalized, gather_bytes_ ? scratch + gather_offset_ : nullptr,
                      gather_bytes_, output_.get(), const_cast<void *>(args.out.data())) ==
                      CNNL_STATUS_SUCCESS, "cnnlGather_v2");
  }

private:
  using Flags = std::array<std::int32_t, cambricon_take_validation_tasks>;
  void set_queue(const Context &ctx) {
    cnnl::check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) ==
                      CNNL_STATUS_SUCCESS, "cnnlSetQueue");
  }

  std::size_t count_, input_count_;
  std::size_t index_bytes_ = 0, gather_offset_ = 0, gather_bytes_ = 0;
  cnnl::Handle handle_;
  cnnl::Descriptor input_, index_, output_;
};

void register_take(sdk::Registry &registry) {
  const auto id = std::string("cambricon.cnnl.take:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<TakeKernel>(ctx, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_REGISTER_PROVIDER_SET(cambricon_cnnl_take, register_take)
