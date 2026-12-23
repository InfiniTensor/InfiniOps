#include "../../../../providers/common/cuda_style/convolution/metadata.h"

#include <infini/ops/contracts/convolution.h>

#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

namespace {
struct Coordinates {
  unsigned x;
};
Coordinates blockIdx{}, blockDim{128}, threadIdx{};
}

namespace infini::ops {
template <Device::Type> struct Caster {
  template <class T, class V> static T Cast(V value) {
    return static_cast<T>(value);
  }
};
}

#define __global__
#define __device__
#define __forceinline__ inline
#define INFINI_OPS_CUDA_CASTER_CUH_
#define INFINI_OPS_CUDA_KERNEL_COMMONS_CUH_
#include "native/cuda/ops/convolution/kernel.cuh"
#undef __forceinline__
#undef __device__
#undef __global__

namespace {
using namespace infini::ops;
using Contract = contracts::Convolution;
void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}
} // namespace

int main() {
  constexpr auto backend = Device::Type::kHygon;
  const Device device(backend, 0);
  constexpr auto f32 = DataType::kFloat32;
  std::array<float, 10> input{1, 2, 3, 4, 5, 2, -1, 3, 0, 4};
  std::array<float, 4> weight{2, -1, 0.5f, 1}, bias{0.25f, -99.f, -0.5f, -99.f};
  std::array<float, 12> output;
  output.fill(-37.f);
  const Contract::Args args{
      Tensor(input.data(), {1, 2, 5}, f32, device),
      Tensor(weight.data(), {2, 1, 2}, f32, device),
      Tensor(bias.data(), {2}, f32, device, {2}),
      Tensor(output.data(), {1, 2, 5}, f32, device, {12, 6, 1})};
  const Contract::Attrs attrs{{1}, {1}, {2}, 2};
  require(bool(Contract::validate(Context(device), args, attrs, true)), "valid grouped case");
  alignas(std::int64_t) std::array<std::byte, 512> memory{};
  std::size_t written = 0;
  const auto upload = [&](const std::byte *source, std::size_t size) {
    if (size > memory.size())
      throw std::runtime_error("metadata exceeds fixture storage");
    std::memcpy(memory.data(), source, size);
    written = size;
    return memory.data();
  };
  const auto views = cuda_style::stage_convolution_metadata(
      args.input, args.weight, args.bias, args.out, attrs.stride, attrs.padding,
      attrs.dilation, upload);
  require(written == 3 * 3 * sizeof(Tensor::Size) + 10 * sizeof(Tensor::Stride) +
                         3 * sizeof(std::int64_t),
          "the rank-three metadata contains only the active extents");
  for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x)
    ConvKernel<backend, float, 128>(
        output.data(), input.data(), weight.data(), bias.data(), views.input_shape,
        views.weight_shape, views.out_shape, views.input_strides, views.weight_strides,
        views.out_strides, views.bias_stride, views.padding, views.stride, views.dilation,
        args.out.numel(), 1, 2, 2, true);
  std::array<float, 12> expected;
  expected.fill(-37.f);
  for (int channel = 0; channel < 2; ++channel)
    for (int i = 0; i < 5; ++i) {
      float result = bias[2 * channel];
      if (i > 0)
        result += input[5 * channel + i - 1] * weight[2 * channel];
      if (i + 1 < 5)
        result += input[5 * channel + i + 1] * weight[2 * channel + 1];
      expected[6 * channel + i] = result;
    }
  require(output == expected, "pinned grouped convolution must preserve output padding");

  const Tensor shape_only(nullptr, {1, 1, 4, 4, 4}, f32, device);
  const auto axes = std::vector<std::int64_t>{1, 2, 3};
  const auto rank_five = cuda_style::stage_convolution_metadata(
      shape_only, shape_only, std::nullopt, shape_only, axes, {0, 0, 0}, {1, 1, 1}, upload);
  require(rank_five.bias_stride[0] == 0 && rank_five.weight_shape[4] == 4 &&
              std::equal(axes.begin(), axes.end(), rank_five.stride),
          "rank-five metadata has all axes and a zero stride for absent bias");
  std::cout << "HYGON_CONVOLUTION_METADATA_AND_PINNED_KERNEL_SIMULATION_PASSED\n";
}
