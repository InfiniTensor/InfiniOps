// InfiniOps 664ad7a9 (MIT), packed FP32 state recurrence.
#pragma once
#include "native/cuda/nvidia/caster.cuh"
#include "../../../common/cuda_style/recurrent_gated_delta_rule/packed.cuh"
#include <infini/ops/rules/state_pool_v1.h>
#include <array>
#include <climits>

namespace infini::ops::nvidia_recurrent_delta {
using PackedViews = std::array<const Tensor *, 10>;

inline bool packed_supported(const PackedViews &a, bool storage) {
  const auto &q = *a[0], &k = *a[1], &v = *a[2], &g = *a[3], &beta = *a[4];
  const auto &state = *a[5], &cu = *a[6], &read = *a[7], &write = *a[8], &out = *a[9];
  using namespace rules::state_pool_detail;
  for (const auto *t : a)
    if (t->device() != q.device() || t->strides().size() != t->ndim()) return false;
  if (q.ndim() != 4 || q.size(0) != 1 || !q.size(1) || q.size(1) > INT64_MAX ||
      q.size(3) != 128 || !q.size(2) ||
      k.shape() != q.shape() || v.ndim() != 4 || v.size(0) != 1 ||
      v.size(1) != q.size(1) || v.size(3) != 128 || !v.size(2) ||
      v.size(2) % q.size(2) || v.size(2) > 65535 || out.shape() != v.shape() ||
      !floating(q.dtype()) || k.dtype() != q.dtype() || v.dtype() != q.dtype() ||
      out.dtype() != q.dtype() || g.shape() != Tensor::Shape{1, q.size(1), v.size(2)} ||
      beta.shape() != g.shape() || beta.dtype() != DataType::kFloat32 ||
      g.dtype() != DataType::kFloat32 || state.dtype() != DataType::kFloat32 ||
      state.ndim() != 4 || state.size(0) > INT64_MAX || state.size(1) != v.size(2) ||
      state.size(2) != 128 || state.size(3) != 128 ||
      cu.ndim() != 1 || cu.size(0) < 2 || cu.size(0) > INT_MAX ||
      read.shape() != Tensor::Shape{cu.size(0) - 1} || write.shape() != read.shape())
    return false;
  for (const auto *t : {&cu, &read, &write})
    if (!index_type(t->dtype()) || !t->IsContiguous()) return false;
  for (const auto *t : {&q, &k, &v, &out})
    if (t->stride(3) != 1) return false;
  return bool(rules::state_pool_detail::storage(
      {&q, &k, &v, &g, &beta, &state, &cu, &read, &write}, state, out, std::nullopt, true, storage));
}

template <class Data>
void submit_packed(const PackedViews &v, bool norm, cudaStream_t stream) {
    auto ptr = [&](size_t i) { return const_cast<void *>(v[i]->data()); };
    auto stride = [&](size_t i, size_t j) { return v[i]->stride(j); };
    // One warp per value row: 4 rows per block, grid.z tiles the head dim.
    constexpr int kWarps = 4;
    dim3 grid(static_cast<unsigned int>(v[7]->numel()),
              static_cast<unsigned int>(v[2]->size(2)), 128 / kWarps);
    packed_recurrent_detail::PackedRecurrentGatedDeltaRuleKernel<
        Device::Type::kNvidia, Data, 128, kWarps>
        <<<grid, kWarps * 32, kWarps * 128 * sizeof(float), stream>>>(
            static_cast<const Data*>(ptr(0)), static_cast<const Data*>(ptr(1)),
            static_cast<const Data*>(ptr(2)), static_cast<const float*>(ptr(3)),
            static_cast<const float*>(ptr(4)), ptr(6), ptr(7), ptr(8),
            v[6]->dtype() == DataType::kInt64,
            v[7]->dtype() == DataType::kInt64,
            v[8]->dtype() == DataType::kInt64, norm,
            static_cast<float*>(ptr(5)), static_cast<Data*>(ptr(9)),
            stride(0, 1), stride(0, 2), stride(1, 1), stride(1, 2),
            stride(2, 1), stride(2, 2), stride(3, 1), stride(3, 2),
            stride(4, 1), stride(4, 2), stride(5, 0), stride(5, 1),
            stride(5, 2), stride(5, 3), stride(9, 1), stride(9, 2),
            static_cast<int64_t>(v[0]->size(1)), static_cast<int64_t>(v[5]->size(0)),
            static_cast<int>(v[1]->size(2)));
}
} // namespace infini::ops::nvidia_recurrent_delta
