#include <infini/ops/contracts/add_v2.h>

#include <cstdint>
#include <stdexcept>

#include "../common/binary_geometry.h"
#include "../../cnnl/common/pointwise.h"
#include "submission.h"
#include "int64_scalar.h"

namespace {
using namespace infini::ops;
using Contract = contracts::AddV2;
constexpr auto device = Device::Type::kCambricon;

// The tile reader handles packed rows and zero-stride expansion. Reject
// gaps/transposes and use the physical span for overlap checks.
std::size_t packed_elements(const Tensor &v) {
  if (v.IsContiguous()) return v.numel();
  std::size_t elements = 1;
  for (auto d = v.ndim(); d > 0; --d) {
    const auto axis = d - 1;
    if (v.size(axis) == 1 || !v.stride(axis)) continue;
    if (v.stride(axis) != static_cast<Tensor::Stride>(elements)) return 0;
    elements *= v.size(axis);
  }
  return elements;
}

bool linear(const Tensor &v, const Tensor &out) {
  return v.IsContiguous() && (v.numel() == 1 || v.numel() == out.numel());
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
    if (attrs.alpha == 1.0 && args.out.numel() <= 0x0fffffffu &&
        ((linear(args.input, args.out) && linear(args.other, args.out)) ||
         (args.out.ndim() <= Int64AddLayout::max_rank &&
          packed_elements(args.input) && packed_elements(args.other))) &&
        args.out.IsContiguous())
      return Support::Yes();
    return Support::No("Cambricon int64 Add requires packed or expanded inputs with alpha=1 and broadcast rank <= 8");
  default:
    return Support::No("Cambricon BANG Add does not support this dtype");
  }
}

class AddKernel final : public sdk::Kernel<Contract> {
public:
  explicit AddKernel(const Contract::Args &args)
      : geometry_(args.input, args.other, args.out),
        submission_(args.input.device()) {}

  std::size_t workspace_size_in_bytes() const override {
    if (!geometry_.elements ||
        cambricon::AddSubmission::can_pack(geometry_.shape.size(), geometry_.fast_path))
      return 0;
    return cambricon::AddSubmission::workspace_size_in_bytes(geometry_.shape.size());
  }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    if (args.out.dtype() == DataType::kInt64) {
      if (!args.out.numel()) return;
      // Recheck live pointers on plan rebind. A broadcast operand must not
      // alias the destination, which may be written concurrently by tiles.
      const auto dst = reinterpret_cast<std::uintptr_t>(args.out.data());
      for (const auto *a : {&args.input, &args.other}) {
        const auto src = reinterpret_cast<std::uintptr_t>(a->data());
        if (src == dst && a->IsContiguous() && a->numel() == args.out.numel()) continue;
        if (src < dst ? dst - src < packed_elements(*a) * 8 : src - dst < args.out.numel() * 8)
          throw std::invalid_argument("Cambricon int64 Add partial/broadcast alias");
      }
      Int64AddLayout layout{};
      if (!linear(args.input, args.out) || !linear(args.other, args.out)) {
        // Pack only non-singleton axes. Dense/scalar pairs keep the flat path.
        for (std::size_t d = 0; d < geometry_.shape.size(); ++d) {
          if (geometry_.shape[d] == 1) continue;
          const int slot = layout.rank++;
          layout.extent[slot] = static_cast<int>(geometry_.shape[d]);
          layout.lhs[slot] = static_cast<int>(geometry_.input_strides[d]);
          layout.rhs[slot] = static_cast<int>(geometry_.other_strides[d]);
        }
      }
      launch_cambricon_add_int64(
          args.input.data(), args.other.data(), const_cast<void *>(args.out.data()),
          layout, static_cast<int>(args.out.numel()), args.input.numel() == 1, args.other.numel() == 1,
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
};

void register_add(sdk::Registry &registry) {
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

INFINIOPS_REGISTER_PROVIDER_SET(cambricon_bang_add, register_add)
