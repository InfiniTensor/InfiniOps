
#include "native/cuda/moore/ops/linear/packed.h"
#include "native/cuda/moore/packed_projection.cuh"
namespace infini::ops {
namespace {
using Layout = internal::PackedDownConfig;
bool Valid(Tensor t, Device device) {
  return t.device() == device && device.type() == Device::Type::kMoore &&
         t.dtype() == DataType::kBFloat16 && t.IsContiguous() && Aligned(t) &&
         t.ndim() == 2;
}

__global__ void Down(const V4* a, const V2* b, const unsigned* flags, BF* out,
                     int depth) {
  constexpr int W = 4;
  const int t = threadIdx.x, l = t % 32, half = t / 32 % W, z = t / (32 * W),
            h = blockIdx.x * W + half;
  C d = Accumulate<0>(a, b, flags, h, l, z, depth);
  __shared__ __align__(256) float sm[2][W][128];
  w::store_matrix_sync(&sm[z][half][0], d, 8, w::mem_row_major);
  __syncthreads();
#pragma unroll
  for (int u = t; u < 128 * W; u += 32 * W * 2) {
    int tile = u / 128, row = u % 128 / 8;
    float sum = sm[0][tile][u % 128] + sm[1][tile][u % 128];
    out[row * kWidth + (blockIdx.x * W + tile) * 8 + u % 8] =
        __float2bfloat16_rn(sum);
  }
}
}  // namespace
void internal::PackedDownConfig::Prepare(Tensor source, Tensor storage,
                                         void* stream) {
  if (!Valid(source, source.device()) || !Valid(storage, source.device()) ||
      source.size(0) != kWidth || !source.size(1) ||
      source.size(1) > kMaxChannels || source.size(1) % 16 ||
      storage.shape() != Tensor::Shape{kWidth, Width(source.size(1))} ||
      source.data() == storage.data())
    throw std::invalid_argument("Invalid BF16 down weight layout");
  const int padded = storage.size(1) - 4;
  auto data = static_cast<V2*>(storage.data());
  auto flags = reinterpret_cast<unsigned*>(data + kWidth * padded / 4);
  auto s = static_cast<musaStream_t>(stream);
  auto status = musaMemsetAsync(flags, 0, kWidth * 8, s);
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
  Encode<<<dim3(padded / 64, kWidth / 8), 32, 0, s>>>(
      static_cast<const BF*>(source.data()), data, flags, source.size(1),
      padded / 64);
  CheckLaunch();
}

bool Operator<Linear, Device::Type::kMoore, 1>::supports(
    const Config& config, Tensor input, Tensor weight,
    std::optional<Tensor> bias, Tensor out) {
  return dynamic_cast<const Layout*>(&config) && !bias &&
         Valid(input, input.device()) && Valid(weight, input.device()) &&
         Valid(out, input.device()) && input.size(0) == 16 &&
         input.size(1) > 4 && input.size(1) <= Layout::kMaxChannels + 4 &&
         (input.size(1) - 4) % 128 == 0 &&
         weight.shape() == Tensor::Shape{kWidth, input.size(1)} &&
         out.shape() == Tensor::Shape{16, kWidth};
}

void Operator<Linear, Device::Type::kMoore, 1>::operator()(
    Tensor input, Tensor weight, std::optional<Tensor> bias, Tensor out) const {
  if (!config_ptr_ || !supports(*config_ptr_, input, weight, bias, out))
    throw std::invalid_argument("Invalid packed Linear operands");
  const int padded = weight.size(1) - 4;
  auto data = static_cast<const V2*>(weight.data());
  auto flags = reinterpret_cast<const unsigned*>(data + kWidth * padded / 4);
  Down<<<kWidth / 32, 256, 0, static_cast<musaStream_t>(stream_)>>>(
      static_cast<const V4*>(input.data()), data, flags,
      static_cast<BF*>(out.data()), padded / 64);
  CheckLaunch();
}
}  // namespace infini::ops

#include "sequence.cuh"
