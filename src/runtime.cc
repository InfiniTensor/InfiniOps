#include <infini/ops/runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace infini::ops {
TensorMetadata::TensorMetadata(const Tensor &tensor)
    : shape(tensor.shape().begin(), tensor.shape().end()),
      strides(tensor.strides().begin(), tensor.strides().end()),
      dtype(tensor.dtype()), device(tensor.device()) {}

namespace detail {
namespace {
std::size_t checked_mul(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::invalid_argument("tensor extent overflow");
  return a * b;
}
std::size_t checked_add(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::invalid_argument("tensor extent overflow");
  return a + b;
}
std::size_t numel(const Tensor &tensor) {
  std::size_t n = 1;
  for (auto dim : tensor.shape())
    n = checked_mul(n, dim);
  return n;
}
std::size_t storage_span(const Tensor &tensor) {
  if (!numel(tensor))
    return 0;
  std::size_t span = 1;
  for (std::size_t i = 0; i < tensor.ndim(); ++i)
    span = checked_add(span,
                       checked_mul(tensor.size(i) - 1,
                                   static_cast<std::size_t>(tensor.stride(i))));
  const auto bytes = checked_mul(span, sizeof(float));
  if (bytes >
      static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()))
    throw std::invalid_argument("tensor span exceeds pointer indexing range");
  return bytes;
}
bool overlaps(const Tensor &a, const Tensor &b) {
  const auto as = storage_span(a), bs = storage_span(b);
  if (!as || !bs || !a.data() || !b.data())
    return false;
  const auto ap = reinterpret_cast<std::uintptr_t>(a.data());
  const auto bp = reinterpret_cast<std::uintptr_t>(b.data());
  if (ap > std::numeric_limits<std::uintptr_t>::max() - as ||
      bp > std::numeric_limits<std::uintptr_t>::max() - bs)
    throw std::invalid_argument("tensor address range overflow");
  return ap < bp + bs && bp < ap + as;
}
bool injective_output(const Tensor &tensor) {
  if (!numel(tensor))
    return true;
  std::vector<std::pair<std::size_t, std::size_t>> dimensions;
  for (std::size_t i = 0; i < tensor.ndim(); ++i)
    if (tensor.size(i) > 1)
      dimensions.emplace_back(static_cast<std::size_t>(tensor.stride(i)),
                              tensor.size(i));
  std::sort(dimensions.begin(), dimensions.end());
  std::size_t covered = 1;
  for (const auto &dim : dimensions) {
    if (dim.first < covered)
      return false;
    covered = checked_add(covered, checked_mul(dim.second - 1, dim.first));
  }
  return true;
}
} // namespace

Support validate_binary_broadcast_f32(const Context &context, const Tensor &a,
                                      const Tensor &b, const Tensor &out,
                                      double alpha, bool require_storage) {
  try {
    if (context.device.type() != Device::Type::kCpu ||
        context.device.index() != 0)
      return Support::No("S1 supports CPU device 0 only");
    if (context.stream != nullptr)
      return Support::No("S1 synchronous CPU context requires null stream");
    if (!std::isfinite(alpha) ||
        std::abs(alpha) > std::numeric_limits<float>::max())
      return Support::No("alpha must be within the finite float32 range");
    for (const Tensor *tensor : {&a, &b, &out}) {
      if (tensor->device() != context.device)
        return Support::No("tensor and context devices differ");
      if (tensor->dtype() != DataType::kFloat32)
        return Support::No("S1 Add requires float32 tensors");
      if (tensor->shape().size() != tensor->strides().size())
        return Support::No("shape/stride cardinality mismatch");
      for (auto stride : tensor->strides())
        if (stride < 0)
          return Support::No("negative strides are not supported");
      const auto bytes = storage_span(*tensor);
      if (require_storage && bytes && !tensor->data())
        return Support::No("nonempty execution tensor has null storage");
      if (bytes && tensor->data() &&
          reinterpret_cast<std::uintptr_t>(tensor->data()) % alignof(float))
        return Support::No("unaligned float32 storage");
    }
    if (out.ndim() != std::max(a.ndim(), b.ndim()))
      return Support::No("output rank is not the broadcast result rank");
    for (std::size_t i = 0; i < out.ndim(); ++i) {
      const auto ad =
          i < out.ndim() - a.ndim() ? 1 : a.size(i + a.ndim() - out.ndim());
      const auto bd =
          i < out.ndim() - b.ndim() ? 1 : b.size(i + b.ndim() - out.ndim());
      if (ad != bd && ad != 1 && bd != 1)
        return Support::No("inputs are not broadcast-compatible");
      const auto expected = ad == 1 ? bd : ad;
      if (out.size(i) != expected)
        return Support::No("output shape does not match broadcasting");
    }
    if (!injective_output(out))
      return Support::No("overlapping output strides");
    if (overlaps(a, out) || overlaps(b, out))
      return Support::No("S1 output must not alias inputs");
    return Support::Yes();
  } catch (const std::invalid_argument &error) {
    return Support::No(error.what());
  }
}

std::size_t strided_offset(const Tensor &tensor, std::size_t index) {
  std::size_t offset = 0;
  for (std::size_t i = tensor.ndim(); i > 0; --i) {
    const auto coord = index % tensor.size(i - 1);
    index /= tensor.size(i - 1);
    offset += coord * static_cast<std::size_t>(tensor.stride(i - 1));
  }
  return offset;
}
std::size_t broadcast_offset(const Tensor &input, const Tensor &out,
                             std::size_t index) {
  std::size_t offset = 0;
  for (std::size_t i = out.ndim(); i > 0; --i) {
    const auto coord = index % out.size(i - 1);
    index /= out.size(i - 1);
    if (i > out.ndim() - input.ndim()) {
      const auto axis = i - 1 - (out.ndim() - input.ndim());
      if (input.size(axis) != 1)
        offset += coord * static_cast<std::size_t>(input.stride(axis));
    }
  }
  return offset;
}
} // namespace detail
} // namespace infini::ops
