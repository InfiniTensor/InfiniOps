#include <infini/ops/contracts/rms_norm.h>

#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::RmsNorm;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  const auto dtype = args.input.dtype();
  const auto weight_dtype = args.weight.dtype();
  if (context.device.type() != device ||
      (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32) ||
      args.out.dtype() != dtype)
    return Support::No("Cambricon RMSNorm requires matching FP16, BF16 or FP32 storage");
  const auto rank = args.input.ndim();
  if (dtype == DataType::kFloat32 && rank == 2 &&
      args.input.IsContiguous() && args.out.IsContiguous() && args.weight.IsContiguous() &&
      args.input.size(1) == 5120 && args.input.size(0) > 0 && args.input.size(0) <= 8192 &&
      (weight_dtype == DataType::kFloat32 || weight_dtype == DataType::kFloat16 ||
       weight_dtype == DataType::kBFloat16))
    return Support::Yes();
  if (weight_dtype != dtype)
    return Support::No("Cambricon mixed-weight RMSNorm requires contiguous FP32 rows of width 5120");

  // For width 5120 the fixed kernel uses 128 + (2*sizeof(T)+8)*5120
  // bytes of its 240 KiB NRAM buffer, and processes each row independently.
  // The pinned kernel stores flattened row counts and element offsets in int.
  // Restrict this long-sequence domain to contiguous BF16 tensors so its
  // maximum element offset is below 2^31 and each row occupies bounded NRAM.
  if (dtype == DataType::kBFloat16 && rank == 2 &&
      args.input.IsContiguous() && args.out.IsContiguous() && args.weight.IsContiguous() &&
      ((args.input.size(-1) == 128 && args.input.numel() > 0 &&
        args.input.numel() / 128 <= 327680) ||
       (args.input.size(1) == 5120 && args.input.size(0) > 0 &&
        args.input.size(0) <= 8192)))
    return Support::Yes();
  if ((dtype == DataType::kFloat32 || dtype == DataType::kBFloat16) && rank == 2 && args.input.IsContiguous() &&
      args.out.IsContiguous() && args.weight.IsContiguous() && args.input.size(1) == 5120 &&
      args.input.size(0) > 0 && args.input.size(0) <= 2048)
    return Support::Yes();
  if (dtype == DataType::kFloat16 && rank == 2 && args.input.IsContiguous() &&
      args.out.IsContiguous() && (args.input.size(1) == 5120 || args.input.size(1) == 128) &&
      args.input.size(0) > 0 && args.input.size(0) <= 65536 / (args.input.size(1) == 5120 ? 32 : 1))
    return Support::Yes();
  if ((rank != 2 && rank != 3) || args.input.numel() == 0 ||
      args.input.size(-1) > 2048 || args.input.numel() > 65536)
    return Support::No("pilot requires nonempty rank2/3 width<=2048 numel<=65536");
  for (const auto *tensor : {&args.input, &args.out})
    for (auto stride : tensor->strides())
      if (stride > 65536)
        return Support::No("pilot stride exceeds tested bounded native domain");
  return Support::Yes();
}

class RmsNormKernel final : public sdk::Implementation<Contract> {
public:
  explicit RmsNormKernel(const Contract::Args &args)
      : shape_(args.out.shape()), out_strides_(args.out.strides()),
        input_strides_(args.input.strides()), submission_(args.input.device(), shape_.size()) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(context.stream, context.workspace, {shape_, out_strides_, input_strides_},
                    args.input, args.weight, args.out, attrs.eps);
  }

private:
  Tensor::Shape shape_;
  Tensor::Strides out_strides_, input_strides_;
  cambricon::RmsNormSubmission<true> submission_;
};

struct cambricon_bang_rms_norm final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_rms_norm::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.rms_norm.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<RmsNormKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_rms_norm)
