#include <infini/ops/contracts/mul.h>

#include "../common/binary_geometry.h"
#include "../../cnnl/common/pointwise.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Mul;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  switch (args.out.dtype()) {
  case DataType::kFloat16:
  case DataType::kBFloat16:
  case DataType::kFloat32:
  case DataType::kInt16:
  case DataType::kInt32:
  case DataType::kUInt16:
  case DataType::kUInt32:
    return Support::Yes();
  case DataType::kInt64:
  case DataType::kUInt64:
    return Support::No("Cambricon BANG Mul 64-bit storage is not qualified");
  default:
    return Support::No("Cambricon BANG Mul does not support this dtype");
  }
}

class MulKernel final : public sdk::Implementation<Contract> {
public:
  explicit MulKernel(const Contract::Args &args)
      : geometry_(args.input, args.other, args.out), submission_(args.input.device(), true) {}

  std::size_t workspace_size_in_bytes() const override {
    if (geometry_.fast_path || !geometry_.elements ||
        cambricon::MulSubmission::is_row_layout(layout())) return 0;
    return cambricon::MulSubmission::workspace_size_in_bytes(geometry_.shape.size());
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run<true>(context.stream, context.workspace, layout(),
                    args.out.dtype(), args.input.data(), args.other.data(),
                    const_cast<void *>(args.out.data()));
  }

private:
  cambricon::MulLayout layout() const {
    const auto &g = geometry_;
    return {g.shape, g.out_strides, g.input_strides, g.other_strides,
            g.elements, g.fast_path, g.out_contiguous};
  }

  cambricon::BinaryGeometry geometry_;
  cambricon::MulSubmission submission_;
};

struct cambricon_bang_mul final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_mul::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.mul.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
        if (cambricon::cnnl::can_use_pointwise(ctx, args.input, args.other, args.out, true))
          return std::make_unique<cambricon::cnnl::PointwiseKernel<Contract>>(
              ctx, args, CNNL_OP_TENSOR_MUL, 1.0f);
        return std::make_unique<MulKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_mul)
