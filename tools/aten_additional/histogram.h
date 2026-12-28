#pragma once

#include <ATen/Dispatch.h>
#include <ATen/ops/aminmax.h>
#include <ATen/ops/bucketize.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/linspace.h>
#include <ATen/ops/ones_like.h>
#include <ATen/ops/where.h>
#include <ATen/ops/zeros.h>
#include <ATen/ops/zeros_like.h>
#include <cmath>
#include <limits>

namespace infini::ops::aten_ops::composition {
inline at::Tensor uniform_edges(const at::Tensor &x, std::int64_t bins,
                                const std::optional<std::vector<double>> &bounds,
                                const Tensor &counts) {
  TORCH_CHECK(bins > 0 && bins < std::numeric_limits<std::int64_t>::max() &&
              counts.ndim() == 1 && counts.size(0) == static_cast<std::uint64_t>(bins),
              "invalid histogram bin count");
  double lo, hi;
  if (bounds) {
    TORCH_CHECK(bounds->size() == 2, "histogram range must have two endpoints");
    lo = bounds->front();
    hi = bounds->back();
  } else {
    // Scalar linspace needs both endpoints on the host. Write the reductions
    // into adjacent slots so one blocking transfer suffices, without a pack
    // kernel or a device-side conversion to double.
    auto extrema = at::empty({2}, x.options());
    auto minimum = extrema.select(0, 0);
    auto maximum = extrema.select(0, 1);
    at::aminmax_out(minimum, maximum, x);
    const auto host = extrema.cpu();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf, at::kBFloat16, host.scalar_type(), "histogram_range", [&] {
      const auto *p = host.const_data_ptr<scalar_t>();
      lo = static_cast<double>(p[0]);
      hi = static_cast<double>(p[1]);
    });
  }
  TORCH_CHECK(std::isfinite(lo) && std::isfinite(hi) && lo <= hi, "invalid histogram range");
  if (lo == hi) {
    lo -= 0.5;
    hi += 0.5;
  }
  return at::linspace(lo, hi, bins + 1, x.options());
}

template <class Args>
void histogram(const Args &a, const at::Tensor &input, const at::Tensor &edges, bool density) {
  TORCH_CHECK(edges.dim() == 1 && edges.numel() > 1 && edges.scalar_type() == input.scalar_type(),
              "expected a vector of bin edges with the input dtype");
  const auto bins = edges.numel() - 1;
  const auto lower = edges.slice(0, 0, bins);
  const auto upper = edges.slice(0, 1);
  TORCH_CHECK(upper.gt(lower).all().item<bool>(), "histogram edges must be strictly increasing");
  const auto x = input.reshape({-1});
  auto weight = a.input_weight ? view(*a.input_weight) : at::ones_like(input);
  TORCH_CHECK(weight.sizes() == input.sizes() && weight.scalar_type() == input.scalar_type(),
              "weight must match input shape and dtype");
  // Upper bound assigns an exact internal edge to the bin on its right.
  // Include the final edge by clamping its index. Mask out-of-range values
  // before scatter, without multiplying NaN or infinite weights by zero.
  auto index = at::bucketize(x, edges, false, true).sub(1).clamp(0, bins - 1);
  auto inside = x.ge(edges.select(0, 0)).logical_and(x.le(edges.select(0, bins)));
  auto src = at::where(inside, weight.reshape({-1}), at::zeros_like(x));
  auto counts = at::zeros({bins}, input.options());
  counts.scatter_add_(0, index, src);
  if (density) {
    counts.div_(counts.sum());
    counts.div_(upper.sub(lower));
  }
  boxed::Results result;
  result.check(a.out0, counts);
  result.check(a.out1, edges);
  result.commit();
}
} // namespace infini::ops::aten_ops::composition
