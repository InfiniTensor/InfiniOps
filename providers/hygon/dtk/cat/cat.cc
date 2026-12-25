#include <cuda_runtime.h>
#include "../../../common/copy/contiguous_cat.h"
#include "../../../common/cuda_style/copy/cat.cuh"

// Avoid conflicting HIP and CUDA compatibility headers in this device TU.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace cat = movement::contiguous_cat;
constexpr auto device = Device::Type::kHygon;

Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs) {
  auto support = cat::supports(ctx, args, attrs);
  if (!support) return support;
  int owner = -1;
  if (ctx.stream && (hipStreamGetDevice(ctx.stream, &owner) != 0 || owner != ctx.device.index()))
    return Support::No("DTK Cat requires a stream on the active device");
  return Support::Yes();
}

void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string("DTK Cat: ") + cudaGetErrorString(status));
}

// Unbalanced, empty-segment and long input lists still need at most one
// transfer per nonempty segment, independent of the number of rows.
void submit(infini::rt::runtime::Stream stream, char *dst, const char *src,
            std::size_t rows, std::size_t bytes, std::size_t pitch) {
  if (rows == 1) return cat::copy_rows(stream, dst, src, rows, bytes, pitch);
  check(cudaMemcpy2DAsync(dst, pitch, src, bytes, bytes, rows, cudaMemcpyDeviceToDevice,
                          static_cast<cudaStream_t>(stream)));
}

class Plan final : public sdk::Implementation<Contract> {
  cuda_style::cat::Geometry shape_;
  cat::Layout layout_;
public:
  Plan(const Contract::Args &args, const Contract::Attrs &attrs)
      : shape_(cuda_style::cat::Geometry::describe(args, attrs.dim)), layout_(args, attrs) {}

  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (!args.out.numel()) return;
    check(cudaGetLastError());
    if (!shape_.rows) return layout_.execute(static_cast<cat::rt::Stream>(ctx.stream), args, submit);
    shape_.launch(static_cast<cudaStream_t>(ctx.stream), args);
    check(cudaGetLastError());
  }
};

struct hygon_dtk_cat final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_cat::publish(sdk::Registry &registry) {
  const auto id = std::string("hygon.dtk.cat:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const Contract::Args &a, const Contract::Attrs &attrs) {
        return std::make_unique<Plan>(a, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_cat)
