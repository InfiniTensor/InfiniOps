#pragma once

#include "runtime.h"
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <algorithm>
#include <array>
#include <climits>
#include <utility>
#include <vector>

namespace infini::ops::cambricon::cnnl {

inline bool is_dense_broadcast(const Tensor &tensor) {
  std::array<std::pair<Tensor::Stride, std::size_t>, CNNL_DIM_MAX> axes{};
  std::size_t count = 0;
  for (std::size_t dim = 0; dim < tensor.ndim(); ++dim) {
    if (tensor.size(dim) > 1 && tensor.stride(dim) != 0)
      axes[count++] = {tensor.stride(dim), tensor.size(dim)};
  }
  std::sort(axes.begin(), axes.begin() + count);
  std::int64_t next_stride = 1;
  for (std::size_t dim = 0; dim < count; ++dim) {
    const auto [stride, extent] = axes[dim];
    if (stride != next_stride)
      return false;
    next_stride *= extent;
  }
  return true;
}

inline std::size_t represented_extent(const Tensor &tensor, std::size_t axis_from_end) {
  if (axis_from_end > tensor.ndim())
    return 1;
  const auto dim = tensor.ndim() - axis_from_end;
  return tensor.stride(dim) == 0 ? 1 : tensor.size(dim);
}

inline bool can_use_pointwise(const Context &ctx, const Tensor &a, const Tensor &b,
                              const Tensor &out, bool allow_pitched = false,
                              bool allow_permuted_output = false) {
  const auto dtype = out.dtype();
  if (!ctx.stream || !out.numel() || out.numel() > INT_MAX || out.ndim() > CNNL_DIM_MAX ||
      a.ndim() > out.ndim() || b.ndim() > out.ndim() ||
      (dtype != DataType::kFloat16 && dtype != DataType::kBFloat16 && dtype != DataType::kFloat32))
    return false;
  if (!out.IsContiguous() &&
      (!allow_permuted_output || !is_dense_broadcast(out) || !rules::unary_detail::nonoverlapping(out)))
    return false;
  for (std::size_t axis = 1; axis <= out.ndim(); ++axis) {
    const auto extent = out.size(out.ndim() - axis);
    if (represented_extent(a, axis) != extent && represented_extent(b, axis) != extent)
      return false;
  }
  const auto supported_input = [allow_pitched](const Tensor &t) {
    if (is_dense_broadcast(t)) return true;
    // A packed projection can expose a contiguous inner slice with a row pitch.
    std::size_t span = 0;
    return allow_pitched && t.ndim() >= 2 && t.stride(t.ndim() - 1) == 1 &&
           rules::unary_detail::byte_span(t, span) && span <= INT_MAX &&
           rules::unary_detail::nonoverlapping(t);
  };
  int current = -1;
  return cnrtGetDevice(&current) == cnrtSuccess && current == ctx.device.index() &&
         supported_input(a) && supported_input(b);
}

struct OpTensorDeleter {
  void operator()(cnnlOpTensorDescriptor_t desc) const noexcept {
    (void)cnnlDestroyOpTensorDescriptor(desc);
  }
};

template <class Contract> class PointwiseKernel final : public sdk::Implementation<Contract> {
public:
  PointwiseKernel(const Context &ctx, const typename Contract::Args &args,
                  cnnlOpTensorDesc_t operation, float scale)
      : handle_(create_handle<true>()),
        a_(describe(args.input, args.out)), b_(describe(args.other, args.out)),
        out_(describe(args.out, args.out)), scale_(scale) {
    cnnlOpTensorDescriptor_t raw = nullptr;
    const auto status = cnnlCreateOpTensorDescriptor(&raw);
    check<true>(status == CNNL_STATUS_SUCCESS && raw, "cnnlCreateOpTensorDescriptor");
    op_.reset(raw);
    check<true>(cnnlSetOpTensorDescriptor(op_.get(), operation, CNNL_DTYPE_FLOAT,
                                        CNNL_PROPAGATE_NAN) == CNNL_STATUS_SUCCESS,
                "cnnlSetOpTensorDescriptor");
    bind_queue(ctx);
    check<true>(cnnlGetOpTensorWorkspaceSize(handle_.get(), a_.get(), b_.get(), out_.get(),
                                          &workspace_) == CNNL_STATUS_SUCCESS,
                "cnnlGetOpTensorWorkspaceSize");
  }

  std::size_t workspace_size_in_bytes() const override { return workspace_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &ctx, const typename Contract::Args &args,
               const typename Contract::Attrs &) override {
    bind_queue(ctx);
    constexpr float one = 1.0f, zero = 0.0f;
    check<true>(cnnlOpTensor(handle_.get(), op_.get(), &one, a_.get(), args.input.data(), &scale_,
                            b_.get(), args.other.data(), ctx.workspace, workspace_, &zero,
                            out_.get(), const_cast<void *>(args.out.data())) == CNNL_STATUS_SUCCESS,
                "cnnlOpTensor");
  }

private:
  void bind_queue(const Context &ctx) const {
    check<true>(cnnlSetQueue(handle_.get(), static_cast<cnrtQueue_t>(ctx.stream)) == CNNL_STATUS_SUCCESS,
                "cnnlSetQueue for OpTensor");
  }

  static Descriptor describe(const Tensor &tensor, const Tensor &output) {
    const auto output_rank = output.ndim();
    const auto rank = output_rank ? output_rank : 1;
    std::vector<std::int64_t> shape(rank, 1), strides(rank, 1);
    const auto leading = rank - tensor.ndim();
    for (std::size_t dim = 0; dim < tensor.ndim(); ++dim) {
      if (tensor.size(dim) > 1 && tensor.stride(dim) != 0) {
        shape[leading + dim] = tensor.size(dim);
        strides[leading + dim] = tensor.stride(dim);
      }
    }
    // OpTensor expects a contiguous destination. Relabel all operands in the
    // same physical axis order, preserving broadcast extents and data pointers.
    if (!output.IsContiguous()) {
      std::array<std::size_t, CNNL_DIM_MAX> order{};
      for (std::size_t i = 0; i < rank; ++i) order[i] = i;
      std::sort(order.begin(), order.begin() + rank, [&](std::size_t i, std::size_t j) {
        return output.stride(i) > output.stride(j);
      });
      const auto original_shape = shape;
      const auto original_strides = strides;
      for (std::size_t i = 0; i < rank; ++i) {
        shape[i] = original_shape[order[i]];
        strides[i] = original_strides[order[i]];
      }
    }
    for (std::size_t dim = rank - 1; dim > 0; --dim) {
      if (shape[dim - 1] == 1)
        strides[dim - 1] = strides[dim] * shape[dim];
    }
    return create_descriptor<true>(tensor.dtype(), static_cast<int>(rank), shape.data(), strides.data());
  }

  Handle handle_;
  Descriptor a_, b_, out_;
  std::unique_ptr<std::remove_pointer_t<cnnlOpTensorDescriptor_t>, OpTensorDeleter> op_;
  float scale_;
  std::size_t workspace_ = 0;
};

} // namespace infini::ops::cambricon::cnnl
