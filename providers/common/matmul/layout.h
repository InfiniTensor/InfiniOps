#pragma once
#include <infini/ops/contracts/matmul.h>

namespace infini::ops::matmul_detail {
// Native slot 0, derived from InfiniOps 4d32ac4 CPU/CUDA Matmul. Resolve
// broadcast axes and vector promotion once, before binding any addresses.
using Op = contracts::Matmul;
inline constexpr size_t max_rank = 16;

inline Support supported(const Op::Args &a) {
  if (a.input.ndim() > max_rank || a.other.ndim() > max_rank ||
      a.out.ndim() > max_rank)
    return Support::No("native Matmul supports ranks up to 16");
  return Support::Yes();
}

struct Layout {
  size_t extent[max_rank]{}, left[max_rank]{}, right[max_rank]{}, out[max_rank]{};
  size_t rank, count, k, left_k, right_k;

  explicit Layout(const Op::Args &a)
      : rank(a.out.ndim()), count(a.out.numel()), k(a.input.size(-1)),
        left_k(a.input.stride(-1)), right_k(a.other.stride(a.other.ndim() > 1 ? -2 : -1)) {
    const bool rows = a.input.ndim() > 1, cols = a.other.ndim() > 1;
    const size_t batch = rank - rows - cols;
    for (size_t i = 0; i < rank; ++i) {
      extent[i] = a.out.size(i);
      out[i] = a.out.stride(i);
    }
    auto expand = [batch](const Tensor &v, size_t *strides) {
      for (size_t i = 0; i + 2 < v.ndim(); ++i)
        if (v.size(i) > 1) strides[batch - (v.ndim() - 2) + i] = v.stride(i);
    };
    expand(a.input, left);
    expand(a.other, right);
    if (rows) left[batch] = a.input.stride(-2);
    if (cols) right[rank - 1] = a.other.stride(-1);
  }

  struct Offsets { size_t lhs, rhs, dst; };
#if defined(__CUDACC__)
  __host__ __device__
#endif
  Offsets offsets(size_t index) const {
    Offsets result{};
    for (size_t axis = rank; axis-- > 0;) {
      const auto coord = index % extent[axis];
      index /= extent[axis];
      result.lhs += coord * left[axis];
      result.rhs += coord * right[axis];
      result.dst += coord * out[axis];
    }
    return result;
  }
};
} // namespace infini::ops::matmul_detail
