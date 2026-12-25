#include <infini/ops/contracts/softmax.h>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/softmax/submission.h"

namespace {
using namespace infini::ops;
using Contract = contracts::Softmax;
constexpr auto device = Device::Type::kMetax;
using Backend = Runtime<device>;

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
  int current = -1;
  if (context.device.type() != device || Backend::GetDevice(&current) != Backend::kSuccess ||
      current != context.device.index())
    return Support::No("MetaX Softmax requires its owning device");
  if (args.input.dtype() != args.out.dtype())
    return Support::No("Softmax requires matching storage types");
  std::size_t axis = 0;
  if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
    return Support::No("MetaX Softmax axis is out of range");
  const auto width = args.input.size(axis);
  constexpr auto max_rows = cuda_style::softmax_grid_extent * cuda_style::softmax_grid_extent;
  if (width && args.out.numel() / width > max_rows)
    return Support::No("MetaX Softmax exceeds the row grid limit");
  return Support::Yes();
}

// Each 32-lane group owns one row. Keep the numerator in registers until
// normalization. Both halves of a MACA wave participate even on an odd tail.
template<int Items>
__global__ void row_softmax(float *out, const float *input, unsigned width, std::size_t rows) {
  const auto row = std::size_t(blockIdx.x) * 2 + threadIdx.x / 32;
  const auto lane = threadIdx.x % 32;
  float value[Items], peak = -FLT_MAX;
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    const unsigned col = j * 32 + lane;
    value[j] = row < rows && col < width ? input[row * width + col] : -INFINITY;
    peak = fmaxf(peak, value[j]);
  }
#pragma unroll
  for (int step = 16; step; step >>= 1)
    peak = fmaxf(peak, __shfl_xor_sync(~0ULL, peak, step, 32));
  float sum = 0.f;
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    value[j] = expf(value[j] - peak);
    sum += value[j];
  }
#pragma unroll
  for (int step = 16; step; step >>= 1)
    sum += __shfl_xor_sync(~0ULL, sum, step, 32);
#pragma unroll
  for (int j = 0; j < Items; ++j) {
    const unsigned col = j * 32 + lane;
    if (row < rows && col < width) out[row * width + col] = value[j] / sum;
  }
}

class SoftmaxPlan final : public sdk::Implementation<Contract> {
public:
  SoftmaxPlan(const Contract::Args &args, std::size_t axis)
      : submission_(args.input, axis, args.out) {
    if (axis + 1 == args.input.ndim() && args.input.dtype() == DataType::kFloat32 &&
        args.input.IsContiguous() && args.out.IsContiguous() && args.out.numel() &&
        args.input.size(axis) <= 512 && args.out.numel() / args.input.size(axis) <= 2 * cuda_style::softmax_grid_extent)
      width_ = unsigned(args.input.size(axis));
  }

  void execute(const Context &context, const Contract::Args &args, const Contract::Attrs &) override {
    const auto stream = static_cast<Backend::Stream>(context.stream);
    if (!width_) return submission_.run(stream, args.input, args.out);
    auto *out = static_cast<float *>(const_cast<void *>(args.out.data()));
    const auto *in = static_cast<const float *>(args.input.data());
    const auto rows = args.out.numel() / width_;
    const auto blocks = unsigned((rows + 1) / 2);
    if (width_ <= 128) row_softmax<4><<<blocks, 64, 0, stream>>>(out, in, width_, rows);
    else if (width_ <= 256) row_softmax<8><<<blocks, 64, 0, stream>>>(out, in, width_, rows);
    else row_softmax<16><<<blocks, 64, 0, stream>>>(out, in, width_, rows);
    const auto status = mcPeekAtLastError();
    if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
  }

private:
  unsigned width_ = 0;
  using Metadata = cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>;
  cuda_style::SoftmaxSubmission<Backend, Metadata, true> submission_;
};

struct metax_maca_softmax final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_softmax::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.metax.softmax.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash, supports,
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        std::size_t axis = 0;
        if (!rules::reduction_detail::axis_index(args.input, attrs.dim, axis))
          throw std::invalid_argument("MetaX Softmax axis is out of range");
        return std::make_unique<SoftmaxPlan>(args, axis);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_softmax)
