#include <infini/ops/contracts/mul.h>

#include "../common/binary_geometry.h"
#include "../../cnnl/common/pointwise.h"
#include "submission.h"
#include "product.h"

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

using cambricon::Product;

// Physical [heads, rows, width] output and first operand. The other
// operand is stored as [rows, heads, width] or [rows, heads, 1].
// The public rule has already validated shapes, broadcasting and aliasing.
bool tile_product(const Contract::Args &args, Product &p, bool &swap) {
  const auto &out = args.out;
  if ((out.dtype() != DataType::kFloat32 && out.dtype() != DataType::kBFloat16) ||
      out.ndim() != 4 || out.size(0) != 1 || out.size(3) != Product::width ||
      out.stride(3) != 1 || out.stride(1) != Product::width || out.size(1) < 256 ||
      out.size(1) > 384 || (out.size(2) != 8 && out.size(2) != 32) ||
      out.stride(2) != static_cast<Tensor::Stride>(out.size(1) * Product::width))
    return false;
  const auto same = [&](const Tensor &x) {
    return x.shape() == out.shape() && x.stride(1) == out.stride(1) &&
           x.stride(2) == out.stride(2) && x.stride(3) == 1;
  };
  swap = !same(args.input);
  if (swap && !same(args.other)) return false;
  const auto &rhs = swap ? args.input : args.other;
  if (rhs.ndim() != 4 || rhs.size(1) != out.size(1) || rhs.size(2) != out.size(2) ||
      !rhs.IsContiguous())
    return false;
  const bool scale = rhs.size(3) == 1;
  // Gathering individual coefficients across 32 heads costs more than
  // the CNNL workspace on some sequence lengths.
  if (scale && (out.dtype() != DataType::kFloat32 || out.size(2) != 8)) return false;
  p = {scale ? Product::scale : Product::mixed, static_cast<int>(out.size(2)),
       static_cast<int>(out.size(1))};
  return true;
}

class TiledProduct final : public sdk::Implementation<Contract> {
public:
  TiledProduct(Product p, bool swap) : product_(p), swap_(swap) {}
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    cambricon::multiply_tiles(static_cast<cnrtQueue_t>(ctx.stream), product_,
                             a.out.dtype() == DataType::kBFloat16,
                             swap_ ? a.other.data() : a.input.data(),
                             swap_ ? a.input.data() : a.other.data(),
                             const_cast<void *>(a.out.data()));
  }

private:
  Product product_;
  bool swap_;
};

class MulKernel final : public sdk::Implementation<Contract> {
public:
  explicit MulKernel(const Contract::Args &args)
      : geometry_(args.input, args.other, args.out), submission_(args.input.device(), true),
        pitched_(cambricon::MulSubmission::can_multiply_pitched(layout(), args.out.dtype())) {}

  std::size_t workspace_size_in_bytes() const override {
    if (pitched_ || geometry_.fast_path || !geometry_.elements ||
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
  bool pitched_;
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
        if (cambricon::cnnl::can_use_pointwise(ctx, args.input, args.other, args.out, true, true)) {
          Product product{};
          bool swap = false;
          if (tile_product(args, product, swap))
            return std::make_unique<TiledProduct>(product, swap);
          return std::make_unique<cambricon::cnnl::PointwiseKernel<Contract>>(
              ctx, args, CNNL_OP_TENSOR_MUL, 1.0f);
        }
        return std::make_unique<MulKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_mul)
