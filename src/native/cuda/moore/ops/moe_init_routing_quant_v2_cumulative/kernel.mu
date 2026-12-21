#include "kernel.h"
#include "native/cuda/moore/ops/moe_permute/scan.cuh"
#include "native/cuda/moore/ops/per_channel_quant_i8/quantize_row.cuh"
namespace infini::ops {
namespace {
// The complete route list fits in a block. Count smaller expert ids and
// break ties by input order. Each block owns one output row and the first
// 128 blocks also emit an inclusive expert end. No inter-block dependency.
__global__ void RouteAndQuantize(const uint4* input, const int* ids,
                                 uint2* packed, int* inverse, int* ends,
                                 float* scales, int rows) {
  const int route = blockIdx.x, lane = threadIdx.x;
  const uint4 data = input[(route / 8) * 512 + lane];
  __shared__ int target;
  // Compute two counts in one warp. The max reduction below already
  // synchronizes all lanes before they use the resulting destination.
  if (lane < 32) {
    const unsigned expert = ids[route];
    unsigned counts = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int j = i * 32 + lane;
      const unsigned other = j < rows ? static_cast<unsigned>(ids[j]) : 128u;
      counts += (other < expert || (other == expert && j < route)) +
                ((other <= static_cast<unsigned>(route)) << 16);
    }
#pragma unroll
    for (int d = 16; d; d /= 2)
      counts += __shfl_down_sync(0xffffffff, counts, d);
    if (lane == 0) {
      if (route < 128) ends[route] = counts >> 16;
      target = expert < 128 ? static_cast<int>(counts & 0xffff) : -1;
      inverse[route] = target;
    }
  }
  float scale;
  const uint2 result =
      moore_per_channel_i8_detail::QuantizeVector<512>(data, scale);
  const int dst = target;
  if (dst < 0) return;
  if (lane == 0) scales[dst] = scale;
  packed[dst * 512 + lane] = result;
}
}  // namespace

void Operator<MoeInitRoutingQuantV2Cumulative,
              Device::Type::kMoore>::operator()(Tensor x, Tensor ids,
                                                Tensor packed, Tensor inv,
                                                Tensor ends,
                                                Tensor scales) const {
  if (!supports(x, ids, packed, inv, ends, scales))
    throw std::invalid_argument(
        "Unsupported Moore cumulative routing quantization");
  using moore_per_channel_i8_detail::QuantizeRow;
  using moore_routing_detail::Scan;
  const auto stream = static_cast<musaStream_t>(stream_);
  const int rows = ids.numel();
  auto* inverse = static_cast<int*>(inv.data());
  auto* counts = static_cast<int*>(ends.data());
  auto* routes = static_cast<const int*>(ids.data());
  auto* src = static_cast<const uint4*>(x.data());
  auto* codes = static_cast<uint2*>(packed.data());
  auto* scale = static_cast<float*>(scales.data());
  if (rows >= 128 && rows <= 256) {
    RouteAndQuantize<<<rows, 512, 0, stream>>>(src, routes, codes, inverse,
                                               counts, scale, rows);
  } else if (rows < 128) {
    Scan<false, true>
        <<<1, 256, 0, stream>>>(routes, counts, inverse, rows, 128);
    QuantizeRow<512, 1><<<rows, 512, 0, stream>>>(src, codes, scale, inverse);
  } else {
    Scan<true, true><<<1, 256, 0, stream>>>(routes, counts, inverse, rows, 128);
    QuantizeRow<512, 8>
        <<<rows / 8, 512, 0, stream>>>(src, codes, scale, inverse);
  }
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
