#include <cuda_runtime.h>
#include "../../../../../common/gpu/conv2d.h"

namespace {
// One block covers eight rows and four output channels. Adjacent lanes
// read adjacent pixels and share uniform filter addresses. Each accumulator
// follows ConvKernel's channel, kernel-row, kernel-column order.
constexpr int channel_tile = 4;
constexpr int row_threads = 256;

__global__ void ordered_3x3(const float *input, const float *weight, float *out) {
  constexpr int plane = 32 * 32;
  constexpr int channels = 64;
  const int pixel = (blockIdx.x % (plane / row_threads)) * row_threads + threadIdx.x;
  const int group = blockIdx.x / (plane / row_threads);
  const int batch = group / (channels / channel_tile);
  const int first = group % (channels / channel_tile) * channel_tile;
  const int row = pixel / 32;
  const int col = pixel % 32;
  float sums[channel_tile] = {};
  for (int c = 0; c < channels; ++c) {
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int y = row + ky - 1;
      if (static_cast<unsigned>(y) >= 32)
        continue;
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int x = col + kx - 1;
        // Skip padding, including when its weight is non-finite.
        if (static_cast<unsigned>(x) >= 32)
          continue;
        const float value = input[(batch * channels + c) * plane + y * 32 + x];
#pragma unroll
        for (int i = 0; i < channel_tile; ++i) {
          const int tap = ((first + i) * channels + c) * 9 + ky * 3 + kx;
          sums[i] = fmaf(value, weight[tap], sums[i]);
        }
      }
    }
  }
#pragma unroll
  for (int i = 0; i < channel_tile; ++i)
    out[(batch * channels + first + i) * plane + pixel] = sums[i];
}

bool use_ordered_3x3(const contracts::Conv2d::Args &a, const contracts::Conv2d::Attrs &attrs) {
  return a.input.dtype() == DataType::kFloat32 && !a.bias && attrs.groups == 1 &&
         a.input.ndim() == 4 && a.input.size(0) == 32 && a.input.size(1) == 64 &&
         a.input.size(2) == 32 && a.input.size(3) == 32 && a.weight.size(0) == 64 &&
         a.weight.size(2) == 3 && a.weight.size(3) == 3 &&
         attrs.stride[0] == 1 && attrs.stride[1] == 1 &&
         attrs.padding[0] == 1 && attrs.padding[1] == 1 &&
         attrs.dilation[0] == 1 && attrs.dilation[1] == 1 &&
         a.input.IsContiguous() && a.weight.IsContiguous() && a.out.IsContiguous();
}

struct HygonConv2d final : Logical<contracts::Conv2d> {
  void execute(const Context &ctx, const Args &a, const Attrs &v) override {
    if (!use_ordered_3x3(a, v)) {
      Native{}.execute(ctx, a, v);
      return;
    }
    const auto grid = static_cast<unsigned>(a.out.numel() / (row_threads * channel_tile));
    ordered_3x3<<<grid, row_threads, 0, static_cast<Stream>(ctx.stream)>>>(
        static_cast<const float *>(a.input.data()), static_cast<const float *>(a.weight.data()),
        static_cast<float *>(const_cast<void *>(a.out.data())));
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(PRIMARY, HygonConv2d)
