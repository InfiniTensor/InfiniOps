#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/relu.h>
#include <infini/ops/contracts/sigmoid.h>
#include <infini/ops/contracts/silu.h>

#include "activation_kernels.h"
#include "../common/rows.h"
#include "dispatcher.h"
#include "native/cambricon/common.h"
#include "native/cambricon/data_type_.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <limits>
#include <type_traits>

namespace infini::ops {
template <class Storage>
void GeluUnion(void *, int, int, cnrtQueue_t, const void *, void *,
               const std::size_t *, const std::ptrdiff_t *, const std::size_t *,
               const std::ptrdiff_t *, std::size_t, int, bool, bool, bool);

template <class Storage>
void ReluUnion(void *, int, int, cnrtQueue_t, const void *, void *,
               const std::size_t *, const std::ptrdiff_t *, const std::ptrdiff_t *,
               std::size_t, int, bool, bool, bool);
} // namespace infini::ops

namespace {
using namespace infini::ops;
constexpr auto device = Device::Type::kCambricon;
constexpr auto layout_bytes = sizeof(std::size_t) + 2 * sizeof(std::ptrdiff_t);
using FloatingStorage = List<DataType::kFloat16, DataType::kBFloat16, DataType::kFloat32>;

template <class Contract>
Support supports(const Context &context, const typename Contract::Args &args,
                 const typename Contract::Attrs &) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  if (args.input.dtype() == DataType::kFloat64 ||
      args.input.ndim() > std::size_t(std::numeric_limits<int>::max()))
    return Support::No("Cambricon activation does not support float64 or ranks beyond its descriptor range");
  if constexpr (std::is_same_v<Contract, contracts::Relu>) {
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const auto rank = args.out.ndim();
    if (rank > limit / layout_bytes ||
        args.out.numel() > (limit - rank * layout_bytes) / args.out.element_size())
      return Support::No("Cambricon ReLU snapshot workspace exceeds its native address range");
  }
  return Support::Yes();
}

template <class Contract> class ActivationKernel final : public sdk::Implementation<Contract> {
public:
  explicit ActivationKernel(const typename Contract::Args &args)
      : shape_(args.out.shape()), input_strides_(args.input.strides()),
        out_strides_(args.out.strides()), elements_(args.out.numel()),
        element_size_(args.out.element_size()), input_contiguous_(args.input.IsContiguous()),
        out_contiguous_(args.out.IsContiguous()) {
    if (elements_)
      cnrt_utils::GetLaunchConfig(args.input.device(), &cores_, &clusters_);
    if constexpr (std::is_same_v<Contract, contracts::Relu>) {
      if (elements_) {
        rules::unary_detail::byte_span(args.input, input_bytes_);
        rules::unary_detail::byte_span(args.out, out_bytes_);
      }
    }
  }

  std::size_t workspace_size_in_bytes() const override {
    if constexpr (std::is_same_v<Contract, contracts::Gelu>) {
      if ((input_contiguous_ && out_contiguous_) || row_layout()) return 0;
      return elements_ ? shape_.size() * (layout_bytes + sizeof(std::size_t)) : 0;
    } else if constexpr (std::is_same_v<Contract, contracts::Relu>) {
      return shape_.size() * layout_bytes + elements_ * element_size_;
    } else {
      return elements_ && !(input_contiguous_ && out_contiguous_)
                 ? shape_.size() * layout_bytes : 0;
    }
  }

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    if (!elements_)
      return;
    const auto queue = static_cast<cnrtQueue_t>(context.stream);
    const cnrtDim3_t grid{static_cast<unsigned>(cores_), static_cast<unsigned>(clusters_), 1};
    const cambricon::UnaryLayout layout{shape_.data(), input_strides_.data(), out_strides_.data(),
                                      static_cast<int>(shape_.size()), elements_,
                                      input_contiguous_, out_contiguous_};
    const auto *input = args.input.data();
    auto *out = const_cast<void *>(args.out.data());
    auto *workspace = context.workspace;
    const auto dtype = args.out.dtype();
    if constexpr (std::is_same_v<Contract, contracts::Gelu>) {
      if (!attrs.tanh_approximation && dtype == DataType::kBFloat16 && input_contiguous_ && out_contiguous_ &&
          elements_ >= 4096 && elements_ <= INT32_MAX / 2)
        return cambricon::LaunchDenseGelu(queue, grid, input, out, static_cast<int>(elements_),
                                         attrs.tanh_approximation);
      DispatchFunc<device, FloatingStorage>(dtype, [&](auto tag) {
        using Storage = typename decltype(tag)::type;
        if (row_layout())
          return cambricon::gelu_rows<Storage>(queue, grid,
              {shape_[0], shape_[1], out_strides_[0], input_strides_[0], 0},
              input, out, attrs.tanh_approximation);
        GeluUnion<Storage>(workspace, cores_, clusters_, queue, input, out, layout.shape,
                           layout.input_strides, layout.shape, layout.out_strides,
                           layout.elements, input_contiguous_ && out_contiguous_ ? 0 : layout.rank,
                           attrs.tanh_approximation,
                           layout.input_contiguous, layout.out_contiguous);
      }, "CambriconBangGelu");
    } else if constexpr (std::is_same_v<Contract, contracts::Relu>) {
      const auto src = reinterpret_cast<std::uintptr_t>(input);
      const auto dst = reinterpret_cast<std::uintptr_t>(out);
      const bool exact = src == dst && input_strides_ == out_strides_;
      const bool snapshot = !exact && src < dst + out_bytes_ && dst < src + input_bytes_;
      if (dtype == DataType::kInt64) {
        cambricon::LaunchWideRelu(queue, grid, input, out, workspace, layout, snapshot);
        return;
      }
      using ReluStorage = List<DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16,
                               DataType::kInt32, DataType::kInt16, DataType::kInt8, DataType::kUInt8>;
      DispatchFunc<device, ReluStorage>(dtype, [&](auto tag) {
        using Storage = typename decltype(tag)::type;
        ReluUnion<Storage>(workspace, cores_, clusters_, queue, input, out, layout.shape,
                           layout.input_strides, layout.out_strides, layout.elements, layout.rank,
                           layout.input_contiguous, layout.out_contiguous, snapshot);
      }, "CambriconExactRelu");
    } else {
      DispatchFunc<device, FloatingStorage>(dtype, [&](auto tag) {
        using Storage = typename decltype(tag)::type;
        cambricon::LaunchSigmoidFamily<Storage, std::is_same_v<Contract, contracts::Silu>>(
            queue, grid, input, out, workspace, layout);
      }, "CambriconBangSigmoidFamily");
    }
  }

private:
  bool row_layout() const {
    return !(input_contiguous_ && out_contiguous_) && shape_.size() == 2 &&
           out_strides_[1] == 1 && input_strides_[1] == 1;
  }
  Tensor::Shape shape_;
  Tensor::Strides input_strides_, out_strides_;
  std::size_t elements_, element_size_;
  bool input_contiguous_, out_contiguous_;
  std::size_t input_bytes_ = 0, out_bytes_ = 0;
  int cores_ = 0, clusters_ = 0;
};

template <class Contract> void register_activation(sdk::Registry &registry, const char *physical_id) {
  const auto id = std::string(physical_id) + ":" + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports<Contract>,
      [](const Context &, const typename Contract::Args &args, const typename Contract::Attrs &) {
        return std::make_unique<ActivationKernel<Contract>>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}

// The fixed primary remains GeluUnion. The ordered vector path is a separate policy.
using Gelu = contracts::Gelu;
Support supports_ordered_tanh(const Context &context, const Gelu::Args &args,
                              const Gelu::Attrs &attrs) {
  int current = -1;
  if (context.device.type() != device || !context.stream ||
      cnrtGetDevice(&current) != cnrtSuccess || current < 0 ||
      static_cast<std::size_t>(current) != context.device.index())
    return Support::No("ordered tanh GELU requires the current MLU device and queue");
  if (!attrs.tanh_approximation ||
      args.input.dtype() != DataType::kBFloat16 || !args.input.IsContiguous() ||
      !args.out.IsContiguous() || args.out.numel() < 4096 || args.out.numel() > INT32_MAX / 2 ||
      args.input.ndim() > std::size_t(std::numeric_limits<int>::max()))
    return Support::No("ordered tanh GELU requires dense Cambricon BF16 within launch bounds");
  return Support::Yes();
}

class OrderedTanhGelu final : public sdk::Implementation<Gelu> {
public:
  explicit OrderedTanhGelu(const Gelu::Args &args) {
    cnrt_utils::GetLaunchConfig(args.input.device(), &cores_, &clusters_);
  }
  std::size_t workspace_size_in_bytes() const override { return 0; }
  void execute(const Context &context, const Gelu::Args &args, const Gelu::Attrs &) override {
    const cnrtDim3_t grid{static_cast<unsigned>(cores_), static_cast<unsigned>(clusters_), 1};
    cambricon::LaunchDenseGelu(static_cast<cnrtQueue_t>(context.stream), grid, args.input.data(),
                               const_cast<void *>(args.out.data()), static_cast<int>(args.out.numel()), true);
  }

private:
  int cores_ = 0, clusters_ = 0;
};

struct cambricon_bang_activations final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_activations::publish(sdk::Registry &registry) {
  register_activation<contracts::Gelu>(registry, "pilot.cambricon.gelu.0");
  registry.add_variant<Gelu>({
      "cambricon.bang.gelu.ordered_tanh_bf16", Gelu::hash, supports_ordered_tanh,
      [](const Context &, const Gelu::Args &args, const Gelu::Attrs &) {
        return std::make_unique<OrderedTanhGelu>(args);
      }, device});
#ifdef INFINIOPS_CAMBRICON_ORDERED_GELU_SWITCH
  // Read once at registry construction. Keep explicit policies and captures
  // independent, and let the SDK guard both providers on every rebind.
  const char *ordered = std::getenv("INFINIOPS_CAMBRICON_ORDERED_GELU");
  if (ordered && std::strcmp(ordered, "1") == 0) {
    registry.install_selector<Gelu>(device,
        [](const sdk::Registry &reg, const Context &ctx, const Gelu::Args &a,
           const Gelu::Attrs &attrs, sdk::Use, std::optional<bool> capture)
            -> std::optional<sdk::Plan<Gelu>> {
          const Policy policy{"cambricon.bang.gelu.ordered_tanh_bf16"};
          if (capture.value_or(false) || !attrs.tanh_approximation ||
              !reg.can_replace<Gelu>(ctx, a, attrs, policy))
            return std::nullopt;
          return reg.prepare_fixed<Gelu>(ctx, a, attrs, policy);
        });
  }
#endif
  register_activation<contracts::Relu>(registry, "pilot.cambricon.relu.0");
  register_activation<contracts::Sigmoid>(registry, "pilot.cambricon.sigmoid.0");
  register_activation<contracts::Silu>(registry, "pilot.cambricon.silu.0");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_activations)
