#include <infini/ops/contracts/copy.h>
#include "../../../common/copy/direct_copy.h"

#include "submission.h"
#include "../common/workspace.h"

#ifdef INFINIOPS_COPY_TILES
#include "tiles.h"
#include <climits>
#endif

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kCambricon;

#ifdef INFINIOPS_COPY_TILES
class TiledCopy final : public sdk::Implementation<Contract> {
  cambricon::CopyTiles tiles_;

public:
  explicit TiledCopy(cambricon::CopyTiles tiles) : tiles_(tiles) {}

  static std::unique_ptr<TiledCopy> prepare(const Args &args) {
    const auto &x = args.input;
    const auto &y = args.out;
    if ((x.dtype() != DataType::kFloat32 && x.dtype() != DataType::kBFloat16) ||
        y.numel() < 32768 || x.shape() != y.shape()) return {};

    // Bound every device offset, including the last row of pitched views.
    std::size_t span;
    if (!rules::unary_detail::byte_span(x, span) || span > INT_MAX ||
        !rules::unary_detail::byte_span(y, span) || span > INT_MAX) return {};

    // Two pitched matrices otherwise require staging the entire tensor.
    if (x.dtype() == DataType::kFloat32 && x.ndim() == 2 &&
        x.size(0) > 1 && x.size(1) >= 256 && x.stride(1) == 1 && y.stride(1) == 1) {
      const int width = int(x.size(1)) * 4;
      const int src = int(x.stride(0)) * 4, dst = int(y.stride(0)) * 4;
      if (src > width && dst > width)
        return std::make_unique<TiledCopy>(cambricon::CopyTiles{
            1, int(x.size(0)), width, 0, src, 0, dst});
    }

    // Gather interleaved heads into a view with padding between heads.
    // Leave one-sided and reverse copies to CNNL.
    if (x.dtype() == DataType::kBFloat16 && x.ndim() == 4 && x.size(0) == 1 &&
        x.size(1) >= 8 && x.size(2) >= 512 && x.size(3) >= 64 && x.size(3) <= 128 &&
        x.stride(3) == 1 && y.stride(3) == 1) {
      const int groups = int(x.size(1)), rows = int(x.size(2)), width = int(x.size(3));
      if (x.stride(1) == width && x.stride(2) == groups * width &&
          y.stride(1) > rows * width && y.stride(2) == width)
        return std::make_unique<TiledCopy>(cambricon::CopyTiles{
            groups, rows, width * 2, width * 2, groups * width * 2,
            int(y.stride(1)) * 2, width * 2});
    }
    return {};
  }

  void execute(const Context &ctx, const Args &args, const Attrs &) override {
    if (args.input.data() == args.out.data()) return; // Only exact aliases pass validation.
    cambricon::copy_tiles(tiles_, args.input.data(), const_cast<void *>(args.out.data()),
                          static_cast<cnrtQueue_t>(ctx.stream));
  }
};
#endif

class CopyKernel final : public sdk::Implementation<Contract> {
public:
  explicit CopyKernel(const Contract::Args &args)
      : submission_(args.input.dtype(), broadcast_strides(args.input, args.out), args.out) {}

  std::size_t workspace_size_in_bytes() const override {
    return submission_.workspace_size_in_bytes();
  }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (args.input.data() == args.out.data() && args.input.shape() == args.out.shape() &&
        args.input.strides() == args.out.strides())
      return;
    cambricon::cnnl::check_workspace(ctx, workspace_size_in_bytes(), {&args.input, &args.out});
    submission_.execute(ctx.stream, ctx.workspace, ctx.workspace_size_in_bytes, args.input, args.out);
  }

private:
  static Tensor::Strides broadcast_strides(const Tensor &input, const Tensor &out) {
    Tensor::Strides result(out.ndim(), 0);
    const auto leading = out.ndim() - input.ndim();
    for (std::size_t axis = 0; axis < input.ndim(); ++axis)
      if (input.size(axis) != 1)
        result[leading + axis] = input.stride(axis);
    return result;
  }

  cambricon::CopySubmission<true> submission_;
};

struct cambricon_cnnl_copy final {
  static void publish(sdk::Registry &registry);
};

void cambricon_cnnl_copy::publish(sdk::Registry &registry) {
  const std::string id = std::string("pilot.cambricon.copy.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        if (cambricon::cnnl::data_type(args.input.dtype()) == CNNL_DTYPE_INVALID)
          return Support::No("Copy dtype has no Cambricon CNNL descriptor");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
        // For a small transfer CNNL has lower submission overhead
        // than querying an RT context and creating a separate DMA plan.
        if (args.out.numel() >= 64) {
          if (auto direct = movement::DirectCopy::prepare(context, args)) return direct;
        }
#ifdef INFINIOPS_COPY_TILES
        if (auto tiled = TiledCopy::prepare(args)) return tiled;
#endif
        return std::make_unique<CopyKernel>(args);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_cnnl_copy)
