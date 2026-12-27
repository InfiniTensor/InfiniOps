#include <infini/ops/contracts/mul.h>
#include <infini/ops/contracts/copy.h>

#include "../execution.h"
#include "../../common/view_copy.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Mul;
using ascend::aclnn::MulSubmission;
constexpr auto device = Device::Type::kAscend;

bool dense_or_broadcast(const Tensor &tensor) {
  std::vector<std::pair<std::size_t, std::size_t>> axes;
  for (std::size_t axis = 0; axis < tensor.ndim(); ++axis) {
    const auto size = tensor.size(axis);
    const auto stride = tensor.stride(axis);
    if (stride < 0) return false;
    if (size == 1 || stride == 0) continue;
    axes.emplace_back(static_cast<std::size_t>(stride), size);
  }
  std::sort(axes.begin(), axes.end());
  std::size_t expected = 1;
  for (const auto &[stride, size] : axes) {
    if (stride != expected || size > std::numeric_limits<std::size_t>::max() / expected)
      return false;
    expected *= size;
  }
  return true;
}

using Copy = contracts::Copy;
constexpr std::size_t alignment = 256; // Ascend workspace alignment

// Mul's public contract has already checked shape, span and non-overlap.
// ACLNN can write a dense permutation directly. A gapped read uses Copy.
Tensor contiguous_view(const Tensor &src, void *data = nullptr) {
  return {data, src.shape(), src.dtype(), src.device()};
}

std::size_t scratch(const Tensor &src) {
  if (dense_or_broadcast(src)) return 0;
  const auto bytes = src.numel() * src.element_size();
  return (bytes + alignment - 1) / alignment * alignment;
}

class MulPlan final : public sdk::Implementation<Contract> {
public:
  MulPlan(const sdk::Registry &local, const Context &context, const Contract::Args &args)
      : first_(args.out.numel() ? scratch(args.input) : 0),
        inputs_(first_ + (args.out.numel() ? scratch(args.other) : 0)),
        bytes_(inputs_ + (args.out.numel() ? scratch(args.out) : 0)),
        submission_(first_ ? contiguous_view(args.input) : args.input,
                    inputs_ > first_ ? contiguous_view(args.other) : args.other,
                    bytes_ > inputs_ ? contiguous_view(args.out) : args.out) {
    if (first_)
      input_copy_.emplace(local.prepare<Copy>(context, {args.input, contiguous_view(args.input)}, {}));
    if (inputs_ > first_)
      other_copy_.emplace(local.prepare<Copy>(context, {args.other, contiguous_view(args.other)}, {}));
  }

  std::size_t workspace_size_in_bytes() const override { return bytes_; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    auto stream = static_cast<aclrtStream>(context.stream);
    if (!bytes_) {
      submission_.run_with_workspace(stream, scratch_slot_.on(context), args.input, args.other, args.out);
      return;
    }
    // The parent owns one stream-ordered lease. Never expose staging space
    // as child scratch. Check both bindings before the first submission.
    const auto start = reinterpret_cast<std::uintptr_t>(context.workspace);
    if (!start || start % alignment || start > std::numeric_limits<std::uintptr_t>::max() - bytes_)
      throw std::invalid_argument("Ascend Mul requires aligned workspace");
    for (const auto *t : {&args.input, &args.other, &args.out}) {
      std::size_t span = 0;
      const auto address = reinterpret_cast<std::uintptr_t>(t->data());
      if (!rules::unary_detail::byte_span(*t, span) ||
          (address < start + bytes_ && start < address + span))
        throw std::invalid_argument("Ascend Mul requires disjoint workspace");
    }
    auto child = context;
    child.workspace = nullptr;
    child.workspace_size_in_bytes = 0;
    auto input = input_copy_ ? contiguous_view(args.input, context.workspace) : args.input;
    auto other = other_copy_ ? contiguous_view(args.other, static_cast<char *>(context.workspace) + first_)
                             : args.other;
    if (input_copy_) input_copy_->validate_execution(child, {args.input, input});
    if (other_copy_) other_copy_->validate_execution(child, {args.other, other});
    if (input_copy_) input_copy_->run(child, {args.input, input});
    if (other_copy_) other_copy_->run(child, {args.other, other});
    auto *staged = static_cast<char *>(context.workspace) + inputs_;
    auto out = bytes_ > inputs_ ? contiguous_view(args.out, staged) : args.out;
    submission_.run_with_workspace(stream, scratch_slot_.on(context), input, other, out);
    if (bytes_ > inputs_) ascend::aclnn::transfer_view(context, args.out, staged, true);
  }

private:
  std::size_t first_, inputs_, bytes_;
  std::optional<sdk::Plan<Copy>> input_copy_, other_copy_;
  ascend::aclnn::EagerWorkspace scratch_slot_;
  ascend::aclnn::DescriptorExecution<MulSubmission, false> submission_;
};

struct ascend_aclnn_mul final {
  static void publish(sdk::Registry &registry);
};

void ascend_aclnn_mul::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.ascend.mul.0:") + Contract::hash;
  registry.add_composed<Contract>(
      id, device,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (!context.stream || (args.out.dtype() != DataType::kFloat32 &&
                                args.out.dtype() != DataType::kBFloat16) ||
            (args.out.numel() > 4096 && !dense_or_broadcast(args.out)) ||
            (args.out.data() && (args.out.data() == args.input.data() ||
                                 args.out.data() == args.other.data())))
          return Support::No("Ascend Mul requires disjoint dense or small strided FP32/BF16 output on an explicit stream");
        if (!args.out.numel()) return Support::Yes();
        constexpr auto limit = std::numeric_limits<std::ptrdiff_t>::max();
        if (args.input.numel() > (limit - alignment) / args.input.element_size() ||
            args.other.numel() > (limit - alignment) / args.other.element_size() ||
            scratch(args.input) > limit - scratch(args.other) ||
            scratch(args.out) > limit - scratch(args.input) - scratch(args.other))
          return Support::No("Ascend Mul workspace exceeds addressable range");
        return Support::Yes();
      },
      [](const sdk::Registry &local, const Context &context,
         const Contract::Args &args, const Contract::Attrs &) {
        if (!args.out.numel()) return Support::Yes();
        for (const auto *src : {&args.input, &args.other}) {
          if (dense_or_broadcast(*src)) continue;
          auto support = local.can_prepare<Copy>(context, {*src, contiguous_view(*src)}, {});
          if (!support) return support;
        }
        return Support::Yes();
      },
      [](const sdk::Registry &local, const Context &context,
         const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<MulPlan>(local, context, args);
      });
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, ascend_aclnn_mul)
