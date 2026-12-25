#pragma once
#include "numeric.h"

struct BangProduct {
  BangArray left, right, bias, out;
  int count, rows, cols, depth;
  float alpha, beta;
};

#ifdef INFINIOPS_BANG_DEVICE
namespace {
__mlu_global__ void matrix_product(BangProduct a) {
  for (int i = taskId; i < a.count; i += taskDim) {
    const int batch = i / a.cols / a.rows;
    float value = 0.f;
    if (a.alpha != 0 && a.depth) {
      const int left = i / a.cols * a.depth;
      const int right = batch * a.depth * a.cols + i % a.cols;
      float sum = 0.f;
      for (int j = 0; j < a.depth; ++j)
        sum += load(a.left, left + j) * load(a.right, right + j * a.cols);
      value = a.alpha * sum;
    }
    if (a.beta != 0) value += a.beta * load(a.bias, i);
    store(a.out, i, value);
  }
}
} // namespace
#else
namespace {
// Batch dimensions are right-aligned. A missing or broadcast dimension
// receives zero stride. A vector is promoted by inserting a singleton axis.
inline BangArray matrix_view(const Tensor &x, const Tensor &out, int batches, bool left, bool trans) {
  BangArray m{};
  m.data = output_of(x);
  m.type = storage_type(x);
  m.rank = batches + 2;
  for (int d = 0; d < batches; ++d) {
    const int axis = d + int(x.ndim()) - m.rank;
    m.shape[d] = out.size(d);
    if (axis >= 0 && x.size(axis) != 1) m.stride[d] = x.stride(axis);
  }
  for (int j = 0; j < 2; ++j) {
    const int axis = int(x.ndim()) - 2 + (trans ? 1-j : j);
    if (x.ndim() == 1) {
      const bool vector_axis = left ? j == 1 : j == 0;
      m.shape[batches+j] = vector_axis ? x.size(0) : 1;
      m.stride[batches+j] = vector_axis ? x.stride(0) : 0;
    } else {
      m.shape[batches+j] = x.size(axis);
      m.stride[batches+j] = x.stride(axis);
    }
  }
  return m;
}

template<class C> struct MatrixProduct : Numeric<C> {
  using Args = typename C::Args;
  static Support accepts(const Context &ctx, const Args &a, const Tensor &x,
                         const Tensor &out, bool trans = false) {
    const auto k = x.size(trans ? -2 : -1);
    if (k && out.numel() > (1u << 22) / k)
      return Support::No("bounded FP32-accumulating matrix products only");
    return Numeric<C>::domain(ctx, a);
  }
  static BangProduct describe(const Tensor &x, const Tensor &y, const Tensor &out,
                              const Tensor *bias, float alpha, float beta,
                              bool ta = false, bool tb = false) {
    const int batches = int(out.ndim()) - int(x.ndim() > 1) - int(y.ndim() > 1);
    const auto left = matrix_view(x, out, batches, true, ta);
    const auto right = matrix_view(y, out, batches, false, tb);
    return {left, right, bias ? array_of(*bias, &out) : BangArray{}, array_of(out),
            int(out.numel()), left.shape[batches], right.shape[batches+1],
            left.shape[batches+1], alpha, beta};
  }
};
} // namespace
#endif
