#include "kernel.h"
#include "native/cuda/moore/ops/moe_permute/scan.cuh"
#include "native/cuda/moore/ops/per_channel_quant_i8/quantize_row.cuh"
namespace infini::ops {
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
  if (rows <= 256) {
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
