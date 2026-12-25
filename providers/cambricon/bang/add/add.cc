#include <infini/ops/contracts/add.h>

#include <cstdint>
#include <stdexcept>

#include "../common/binary_geometry.h"
#include "../../cnnl/common/pointwise.h"
#include "submission.h"
#include "int64_scalar.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
constexpr auto device = Device::Type::kCambricon;

bool linear_or_scalar(const Tensor &t, const Tensor &out) {
  return t.IsContiguous() && (t.numel() == 1 || t.numel() == out.numel());
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  if (context.device.type() != device)
    return Support::No("wrong provider device");
  switch (args.out.dtype()) {
  case DataType::kFloat16:
  case DataType::kBFloat16:
  case DataType::kFloat32:
  case DataType::kInt32:
    return Support::Yes();
  case DataType::kInt64:
    if (!context.stream)
      return Support::No("Cambricon int64 Add requires a valid queue");
    if (args.out.numel()) {
      for (const auto *t : {&args.input, &args.other, &args.out}) {
        std::size_t bytes = 0;
        if (!rules::unary_detail::byte_span(*t, bytes) || bytes > 0x7fffffffu)
          return Support::No("Cambricon int64 Add requires int32 byte offsets");
      }
    }
    if (attrs.alpha == 1.0 &&
        (!args.out.numel() || args.out.ndim() <= kAddPackedRank ||
         (linear_or_scalar(args.input, args.out) && linear_or_scalar(args.other, args.out) &&
          args.out.IsContiguous())))
      return Support::Yes();
    return Support::No("Cambricon int64 Add requires alpha=1 and rank <=8 for mapped views");
  default:
    return Support::No("Cambricon BANG Add does not support this dtype");
  }
}

class AddKernel final : public sdk::Implementation<Contract> {
public:
  explicit AddKernel(const Contract::Args &args)
      : geometry_(args.input, args.other, args.out),
        submission_(args.input.device()),
        int64_(args.out.dtype() == DataType::kInt64) {}

  std::size_t workspace_size_in_bytes() const override {
    if (int64_ || !geometry_.elements ||
        cambricon::AddSubmission::can_pack(geometry_.shape.size(), geometry_.fast_path))
      return 0;
    return cambricon::AddSubmission::workspace_size_in_bytes(geometry_.shape.size());
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (args.out.dtype() == DataType::kInt64) {
      if (!args.out.numel()) return;
      // The binary contract rechecks disjoint or exact aliasing on every binding.
      if (!linear_or_scalar(args.input, args.out) || !linear_or_scalar(args.other, args.out) ||
          !args.out.IsContiguous()) {
        const auto &g = geometry_;
        const auto mapping = cambricon::AddSubmission::pack(
            {g.shape, g.shape, g.shape, g.out_strides, g.input_strides, g.other_strides,
             g.elements, false, g.out_contiguous});
        return launch_cambricon_add_int64_mapped(
            args.input.data(), args.other.data(), const_cast<void *>(args.out.data()),
            static_cast<int>(g.elements), mapping, static_cast<cnrtQueue_t>(context.stream));
      }
      launch_cambricon_add_int64(
          args.input.data(), args.other.data(), const_cast<void *>(args.out.data()),
          static_cast<int>(args.out.numel()), args.input.numel() == 1, args.other.numel() == 1,
          static_cast<cnrtQueue_t>(context.stream));
      return;
    }
    const auto &g = geometry_;
    submission_.run_normalized(
        context.stream, context.workspace,
        {g.shape, g.shape, g.shape, g.out_strides, g.input_strides, g.other_strides,
         g.elements, g.fast_path, g.out_contiguous},
        args.out.dtype(), args.input.data(), args.other.data(), const_cast<void *>(args.out.data()),
        attrs.alpha);
  }

private:
  cambricon::BinaryGeometry geometry_;
  cambricon::AddSubmission submission_;
  bool int64_;
};

struct cambricon_bang_add final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_add::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
        if ((attrs.alpha == 1.0 || attrs.alpha == -1.0) &&
            cambricon::cnnl::can_use_pointwise(ctx, args.input, args.other, args.out))
          return std::make_unique<cambricon::cnnl::PointwiseKernel<Contract>>(
              ctx, args, CNNL_OP_TENSOR_ADD, static_cast<float>(attrs.alpha));
        return std::make_unique<AddKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_add)
