#pragma once

#include "../../external_triton_rms/providers/cuda_aot.h"
#include "nine_bundle.h"
#include <infini/ops/provider_sdk.h>
#include <limits>

namespace nine {
using namespace infini::ops;

inline bool compatible(Device device, const Image *image) {
  return image && triton_cuda_aot::compatible(device, image->capability);
}

// Both generated entry points use the same matrix/vector/matrix ABI.
// The residual entry point reads and writes both matrices in place.
template <std::size_t N>
const Image *lookup(const Tensor &x, const Tensor &weight, const Tensor &y,
                    const Image (&images)[N]) {
  if (x.ndim() != 2 || !x.size(0) || x.size(0) > std::numeric_limits<int>::max() ||
      x.dtype() != DataType::kFloat32 || weight.dtype() != DataType::kFloat32 ||
      y.dtype() != DataType::kFloat32 || x.stride(1) != 1 || y.stride(1) != 1 ||
      weight.stride(0) != 1 || x.stride(0) < static_cast<std::int64_t>(x.size(1)) ||
      y.stride(0) < static_cast<std::int64_t>(x.size(1)))
    return nullptr;
  for (const auto &image : images)
    if (x.size(1) == image.width)
      return &image;
  return nullptr;
}

template<class Contract> class RowPlan : public sdk::Kernel<Contract> {
  const Image &image_;
  triton_cuda_aot::Binding binding_;
public:
  RowPlan(Device device, const Image &image, const char *entry)
      : image_(image), binding_(triton_cuda_aot::prepare(
            device, image.code, entry, image.capability)) {}
  bool capture_safe() const override { return true; }

protected:
  void launch(const Context &ctx, const Tensor &input, const Tensor &weight,
              const Tensor &output, float eps) {
    auto x = reinterpret_cast<CUdeviceptr>(input.data());
    auto w = reinterpret_cast<CUdeviceptr>(weight.data());
    auto y = reinterpret_cast<CUdeviceptr>(output.data());
    std::int64_t rows = input.size(0), sx = input.stride(0), sy = output.stride(0);
    CUdeviceptr scratch = 0;
    void *args[] = {&eps, &w, &rows, &x, &rows, &sx, &y, &rows, &sy, &scratch};
    binding_.launch(static_cast<CUstream>(ctx.stream), rows, image_.threads, image_.shared, args);
  }
};
} // namespace nine
