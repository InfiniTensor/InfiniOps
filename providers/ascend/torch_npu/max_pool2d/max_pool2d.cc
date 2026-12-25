#include "submission.h"

#include "../backend.h"

#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using MaxPool2d = contracts::MaxPool2d;
constexpr auto kValues = "ascend.torch_npu.max_pool2d.values";
#if defined(INFINIOPS_ASCEND_TORCH_NPU_LEGACY_POOLING)
constexpr auto kValuesAndCopy = "ascend.torch_npu.max_pool2d.values_and_copy";
#endif

bool floating(const Tensor &tensor) {
  return tensor.dtype() == DataType::kFloat32 || tensor.dtype() == DataType::kFloat16 ||
         tensor.dtype() == DataType::kBFloat16;
}

std::optional<InfiniOpsAscendTorchDType> torch_dtype(DataType dtype) {
  switch (dtype) {
  case DataType::kInt8: return kAscendTorchI8;
  case DataType::kInt16: return kAscendTorchI16;
  case DataType::kInt32: return kAscendTorchI32;
  case DataType::kInt64: return kAscendTorchI64;
  case DataType::kUInt8: return kAscendTorchU8;
  case DataType::kUInt16: return kAscendTorchU16;
  case DataType::kUInt32: return kAscendTorchU32;
  case DataType::kUInt64: return kAscendTorchU64;
  case DataType::kFloat16: return kAscendTorchF16;
  case DataType::kBFloat16: return kAscendTorchBf16;
  case DataType::kFloat32: return kAscendTorchF32;
  case DataType::kFloat64: return kAscendTorchF64;
  default: return std::nullopt;
  }
}

bool layout_representable(const Tensor &tensor) {
  for (const auto size : tensor.shape())
    if (size > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
      return false;
  return torch_dtype(tensor.dtype()).has_value();
}

class Layout {
public:
  explicit Layout(const Tensor &tensor)
      : shape_(tensor.shape().begin(), tensor.shape().end()),
        strides_(tensor.strides().begin(), tensor.strides().end()),
        dtype_(torch_dtype(tensor.dtype()).value()) {}

  InfiniOpsAscendTorchView bind(const Tensor &tensor) const {
    return {const_cast<void *>(tensor.data()), shape_.data(), strides_.data(), shape_.size(), dtype_};
  }

private:
  std::vector<std::int64_t> shape_, strides_;
  InfiniOpsAscendTorchDType dtype_;
};

// Private binding for the frozen hook. ATen validates the pooling and copy
// operations, including output dtype conversion, broadcasting, and aliasing.
#if defined(INFINIOPS_ASCEND_TORCH_NPU_LEGACY_POOLING)
struct PoolValuesAndCopy : MaxPool2d {
  inline static constexpr auto key = "infini.internal.max_pool2d@1:TorchValuesAndCopy";
  inline static constexpr auto hash = "torch_npu.max_pool2d.values_and_copy.v1";
  static Support validate(const Context &ctx, const Args &args, const Attrs &, bool) {
    if (args.input.device() != ctx.device || args.out.device() != ctx.device)
      return Support::No("Torch NPU pool and copy require the same device");
    if (args.indices || !layout_representable(args.input) || !layout_representable(args.out))
      return Support::No("unsupported Torch NPU pool and copy layout");
    return Support::Yes();
  }
};
#endif

template <class Contract> class AscendMaxPool final : public sdk::Implementation<Contract> {
public:
  explicit AscendMaxPool(const typename Contract::Args &args) : input_(args.input), output_(args.out) {}

  void execute(const Context &context, const typename Contract::Args &args,
               const typename Contract::Attrs &attrs) override {
    const InfiniOpsAscendPool2dAttributes pool{
        attrs.kernel.data(), attrs.kernel.size(), attrs.stride.data(), attrs.stride.size(),
        attrs.padding.data(), attrs.padding.size(), attrs.dilation.data(),
        attrs.dilation.size(), attrs.ceil_mode};
    if (infiniops_ascend_torch_max_pool2d(input_.bind(args.input), output_.bind(args.out),
                                         pool, context.device.index(), context.stream) != 0)
      throw std::runtime_error(infiniops_ascend_torch_error());
  }

  // Implicit capture is unsafe without the graph-owned Torch pool. The old
  // runtime invokes this plan inside its explicitly owned capture context.
private:
  const Layout input_, output_;
};

struct ascend_torch_npu_max_pool2d final {
  static void publish(sdk::Registry &registry);
};

void ascend_torch_npu_max_pool2d::publish(sdk::Registry &registry) {
  registry.add<MaxPool2d>({
      kValues, MaxPool2d::hash,
      [](const Context &, const MaxPool2d::Args &args, const MaxPool2d::Attrs &) {
        const bool supported = !args.indices && floating(args.input) && floating(args.out) &&
                               layout_representable(args.input) && layout_representable(args.out);
        return supported ? Support::Yes()
                         : Support::No("Torch NPU MaxPool2d supports FP16, BF16 and FP32 values");
      },
      [](const Context &, const MaxPool2d::Args &args, const MaxPool2d::Attrs &) {
        return std::make_unique<AscendMaxPool<MaxPool2d>>(args);
      },
      Device::Type::kAscend});
#if defined(INFINIOPS_ASCEND_TORCH_NPU_LEGACY_POOLING)
  registry.add<PoolValuesAndCopy>({
      kValuesAndCopy, PoolValuesAndCopy::hash,
      [](const Context &, const PoolValuesAndCopy::Args &, const PoolValuesAndCopy::Attrs &) {
        return Support::Yes();
      },
      [](const Context &, const PoolValuesAndCopy::Args &args, const PoolValuesAndCopy::Attrs &) {
        return std::make_unique<AscendMaxPool<PoolValuesAndCopy>>(args);
      },
      Device::Type::kAscend});
#endif
}
} // namespace

#if defined(INFINIOPS_ASCEND_TORCH_NPU_LEGACY_POOLING)
namespace infini::ops::ascend::torch_npu {
void pool_values_and_copy(const Context &context, const Tensor &input, const Tensor &output,
                          const MaxPool2d::Attrs &attrs) {
  const PoolValuesAndCopy::Args args{input, output, std::nullopt};
  auto plan = sdk::global_registry().prepare<PoolValuesAndCopy>(context, args, attrs, {kValuesAndCopy});
  plan.call(context, args);
}
} // namespace infini::ops::ascend::torch_npu
#endif

INFINIOPS_IMPLEMENTATION(GROUP, ascend_torch_npu_max_pool2d)
