#include <infini/ops/contracts/masked_fill_scalar.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <limits>
#include <cstdint>

namespace {
using namespace infini::ops;
using Contract = contracts::MaskedFillScalar;
constexpr auto device = Device::Type::kHygon;

struct Geometry {
  std::size_t shape[4];
  std::size_t mask_stride[4];
};

template<class T>
__global__ void masked_fill(const T *input, const bool *mask, T *out,
                            std::size_t n, Geometry geometry, float value) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    auto remaining = i;
    std::size_t offset = 0;
    for (int axis = 3; axis >= 0; --axis) {
      const auto coordinate = remaining % geometry.shape[axis];
      remaining /= geometry.shape[axis];
      offset += coordinate * geometry.mask_stride[axis];
    }
    if (mask[offset]) out[i] = T(value);
    else out[i] = input[i];
  }
}

template<class T>
void launch(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs,
            const Geometry &geometry, unsigned grid) {
  masked_fill<<<grid, 256, 0, static_cast<cudaStream_t>(ctx.stream)>>>(
      static_cast<const T *>(a.input.data()), static_cast<const bool *>(a.mask.data()),
      static_cast<T *>(const_cast<void *>(a.out.data())), a.out.numel(), geometry,
      static_cast<float>(attrs.value));
}

class Plan final : public sdk::Implementation<Contract> {
public:
  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto n = a.out.numel();
    if (!n) return;
    Geometry geometry{{1, 1, 1, 1}, {0, 0, 0, 0}};
    const auto rank = a.out.ndim();
    const auto mask_pad = rank - a.mask.ndim();
    for (std::size_t i = 0; i < rank; ++i) {
      const auto axis = 4 - rank + i;
      geometry.shape[axis] = a.out.size(i);
      if (i >= mask_pad && a.mask.size(i - mask_pad) != 1)
        geometry.mask_stride[axis] = a.mask.stride(i - mask_pad);
    }
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    if (a.input.dtype() == DataType::kFloat32) launch<float>(ctx, a, attrs, geometry, grid);
    else if (a.input.dtype() == DataType::kFloat16) launch<__half>(ctx, a, attrs, geometry, grid);
    else launch<__nv_bfloat16>(ctx, a, attrs, geometry, grid);
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
};

struct hygon_dtk_masked_fill_scalar final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_masked_fill_scalar::publish(sdk::Registry &registry) {
  const auto id = std::string("hygon.dtk.masked_fill_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      const auto type = a.input.dtype();
      int current = -1;
      if (ctx.device.type() != device || a.input.device() != ctx.device ||
          a.mask.device() != ctx.device || a.out.device() != ctx.device ||
          (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16) ||
          a.input.shape() != a.out.shape() || a.out.ndim() > 4 ||
          !a.input.IsContiguous() || !a.mask.IsContiguous() || !a.out.IsContiguous() ||
          a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / a.out.element_size() ||
          cudaGetDevice(&current) != cudaSuccess || current != ctx.device.index())
        return Support::No("Hygon MaskedFill requires contiguous matching input/output, contiguous mask, rank <= 4 and active device");
      if (!ctx.stream) return Support::No("Hygon MaskedFill requires a non-null stream");
      const auto in = reinterpret_cast<std::uintptr_t>(a.input.data());
      const auto out = reinterpret_cast<std::uintptr_t>(a.out.data());
      const auto bytes = a.out.numel() * a.out.element_size();
      if (in != out && bytes && ((in < out && out - in < bytes) || (out < in && in - out < bytes)))
        return Support::No("Hygon MaskedFill does not support partial input/output overlap");
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &, const Contract::Attrs &) { return std::make_unique<Plan>(); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_masked_fill_scalar)
