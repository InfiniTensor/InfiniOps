#include "kernel.h"
#include "native/cuda/moore/ops/per_channel_quant_i8/quantize_row.cuh"
#include "native/cuda/moore/polyfills.cuh"
namespace infini::ops {
namespace {
template <int G>
__global__ void Activate(const uint4* x, uint2* out, float* scales, int rows,
                         int groups, bool transpose) {
  const int id = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (id >= rows * groups) return;
  const int row = id / groups, col = id % groups;
  const int i = (row * 2 * groups + col) * (G / 8) + lane;
  const uint4 a = lane < G / 8 ? x[i] : uint4{};
  const uint4 b = lane < G / 8 ? x[i + groups * (G / 8)] : uint4{};
  float v[8], peak = 0;
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const float g =
        __bfloat162float(reinterpret_cast<const __mt_bfloat16*>(&a)[j]);
    const float u =
        __bfloat162float(reinterpret_cast<const __mt_bfloat16*>(&b)[j]);
    const float sigmoid = __frcp_rn(__fadd_rn(1.f, __expf(-g)));
    float z = __fmul_rn(__fmul_rn(g, sigmoid), u);
    // Preserve the original Moore BF16 activation boundary on Qwen.
    if constexpr (G == 192) z = __bfloat162float(__float2bfloat16_rn(z));
    v[j] = z;
    peak = fmaxf(peak, fabsf(z));
  }
  peak = moore_per_channel_i8_detail::WarpMax(peak);
  const float scale =
      G == 192 ? fmaxf(peak, 1e-12f) / 127.f : fmaxf(peak / 127.f, 0x1p-23f);
  if (!lane) scales[transpose ? col * rows + row : id] = scale;
  if (lane >= G / 8) return;
  uint32_t bytes[2] = {};
#pragma unroll
  for (int j = 0; j < 8; j++) {
    const int q = __float2int_rn(fminf(127.f, fmaxf(-127.f, v[j] / scale)));
    bytes[j / 4] |= uint32_t(uint8_t(q)) << ((j % 4) * 8);
  }
  out[id * (G / 8) + lane] = make_uint2(bytes[0], bytes[1]);
}
}  // namespace
void Operator<SiluAndMulPerBlockQuant, Device::Type::kMoore>::operator()(
    Tensor x, std::optional<Tensor> bound, int64_t group, DataType dtype,
    bool transpose, Tensor y, Tensor scales) const {
  if (!supports(x, bound, group, dtype, transpose, y, scales))
    throw std::invalid_argument("Unsupported Moore SiLU block quantization");
  auto launch = [&](auto g) {
    Activate<decltype(g)::value><<<(scales.numel() + 3) / 4, 128, 0,
                                   static_cast<musaStream_t>(stream_)>>>(
        static_cast<const uint4*>(x.data()), static_cast<uint2*>(y.data()),
        static_cast<float*>(scales.data()), x.size(0), scales.size(1),
        transpose);
  };
  if (group == 192)
    launch(std::integral_constant<int, 192>{});
  else if (group == 128)
    launch(std::integral_constant<int, 128>{});
  else
    launch(std::integral_constant<int, 64>{});
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
