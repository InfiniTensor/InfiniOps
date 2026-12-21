#include "native/cuda/moore/ops/grouped_int8_scaled_mm/expert_int8.cuh"
#include "native/cuda/moore/ops/moe_grouped_matmul/kernel.h"

namespace infini::ops {
// Reuse the same INT32 reduction and scaling order for cumulative ends.
// No leading zero tensor or extra fill kernel is needed in the decode graph.
void Operator<MoeGroupedMatmul, Device::Type::kMoore>::operator()(
    Tensor a, Tensor b, std::optional<Tensor> sb, std::optional<Tensor> sa,
    Tensor ends, int64_t type, Tensor out) const {
  if (!supports(a, b, sb, sa, ends, type, out))
    throw std::invalid_argument("Unsupported Moore grouped matmul");
  const auto stream = static_cast<musaStream_t>(stream_);
  auto* x = static_cast<const signed char*>(a.data());
  auto* w = static_cast<const signed char*>(b.data());
  auto* sx = static_cast<const float*>(sa->data());
  auto* sw = static_cast<const float*>(sb->data());
  auto* scan = static_cast<const int*>(ends.data());
  auto* dst = static_cast<BF*>(out.data());
  const int rows = a.size(0);
  if (b.size(1) == 384 && workspace_ && workspace_size_in_bytes_ >= bytes_ &&
      reinterpret_cast<uintptr_t>(workspace_) % 4 == 0) {
    auto* part = static_cast<int*>(workspace_);
    ExpertInt8<8, true><<<dim3(48, 128), 128, 0, stream>>>(
        x, w, sx, sw, scan, dst, 384, 4096, rows, part);
    Merge<8, true><<<rows, 384, 0, stream>>>(part, sx, sw, scan, dst);
  } else if (b.size(2) == 192 && rows > 32) {
    Down192<true>
        <<<dim3(64, 128), 128, 0, stream>>>(x, w, sx, sw, scan, dst, rows);
  } else {
    ExpertInt8<1, true><<<dim3(b.size(1) / 64, 128), 128, 0, stream>>>(
        x, w, sx, sw, scan, dst, b.size(1), b.size(2), rows);
  }
  const auto status = musaGetLastError();
  if (status != musaSuccess)
    throw std::runtime_error(musaGetErrorString(status));
}
}  // namespace infini::ops
