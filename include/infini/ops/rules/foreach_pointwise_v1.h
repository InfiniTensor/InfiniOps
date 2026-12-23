#pragma once
#include <infini/ops/rules/unary_pointwise_v1.h>

#include <cmath>
#include <iterator>

namespace infini::ops::rules {
namespace foreach_detail {
struct Range {
  std::uintptr_t begin, end;
  std::size_t entry;
};

inline Support tensor(const Context &context, const Tensor &value, bool require_storage) {
  if (value.device() != context.device || value.dtype() != DataType::kFloat32 ||
      !value.IsContiguous())
    return Support::No("foreach requires contiguous FP32 tensors on the Context device");
  std::size_t count = 0;
  if (!unary_detail::element_count(value, count))
    return Support::No("foreach element count exceeds the addressable range");
  return unary_detail::validate_storage(value, value, require_storage,
                                        unary_detail::Aliasing::ExactInput);
}

inline bool append_range(const Tensor &tensor, std::size_t entry, std::vector<Range> &ranges) {
  // Storage validation has already checked count, alignment and address overflow.
  if (!tensor.numel() || !tensor.data()) return false;
  const auto begin = reinterpret_cast<std::uintptr_t>(tensor.data());
  ranges.push_back({begin, begin + tensor.numel() * sizeof(float), entry});
  return true;
}

template<class Tensors>
Support self(const Context &context, const Tensors &values, double alpha,
             bool require_storage, std::vector<Range> &ranges) {
  if (values.empty()) return Support::No("foreach requires a nonempty tensor list");
  if (!std::isfinite(alpha) || !std::isfinite(static_cast<float>(alpha)))
    return Support::No("foreach coefficient must be finite and representable as finite FP32");
  ranges.reserve(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) {
    auto valid = tensor(context, values[i], require_storage);
    if (!valid) return valid;
    append_range(values[i], i, ranges);
  }
  std::sort(ranges.begin(), ranges.end(), [](const auto &a, const auto &b) {
    return a.begin < b.begin;
  });
  for (std::size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].begin < ranges[i - 1].end)
      return Support::No("foreach self entries must have disjoint storage");
  return Support::Yes();
}
} // namespace foreach_detail

template <unsigned Version, class Args, class Attrs>
Support foreach_mul_scalar(const Context &context, const Args &args, const Attrs &attrs,
                           bool require_storage, bool) {
  static_assert(Version == 1, "unsupported foreach scalar multiplication rule version");
  std::vector<foreach_detail::Range> ranges;
  return foreach_detail::self(context, args.self, attrs.alpha, require_storage, ranges);
}

namespace foreach_detail {
template<class Tensors>
Support reads(const Context &context, const Tensors &self, const Tensors &inputs,
              const std::vector<Range> &writes, bool require_storage, bool allow_exact = true) {
  if (self.size() != inputs.size())
    return Support::No("foreach lists must have identical length");
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto &other = inputs[i];
    if (other.shape() != self[i].shape())
      return Support::No("foreach pairs must have identical shape");
    auto valid = tensor(context, other, require_storage);
    if (!valid) return valid;
    if (!other.numel() || !other.data()) continue;
    const auto begin = reinterpret_cast<std::uintptr_t>(other.data());
    const auto end = begin + other.numel() * sizeof(float);
    auto first = std::lower_bound(writes.begin(), writes.end(), begin,
        [](const auto &range, std::uintptr_t address) { return range.begin < address; });
    if (first != writes.begin() && std::prev(first)->end > begin)
      return Support::No("foreach rejects partial or cross-entry read/write overlap");
    for (; first != writes.end() && first->begin < end; ++first)
      if (!allow_exact || first->entry != i || first->begin != begin || first->end != end)
        return Support::No("foreach permits only exact same-entry alias");
  }
  return Support::Yes();
}
} // namespace foreach_detail

template <unsigned Version, class Args, class Attrs>
Support foreach_add(const Context &context, const Args &args, const Attrs &attrs,
                    bool require_storage, bool) {
  static_assert(Version == 1, "unsupported foreach addition rule version");
  std::vector<foreach_detail::Range> writes;
  auto valid = foreach_detail::self(context, args.self, attrs.alpha, require_storage, writes);
  if (!valid) return valid;
  return foreach_detail::reads(context, args.self, args.other, writes, require_storage);
}

template <unsigned Version, class Args, class Attrs>
Support foreach_ternary(const Context &context, const Args &args, const Attrs &attrs,
                        bool require_storage, bool) {
  static_assert(Version == 1, "unsupported foreach ternary rule version");
  std::vector<foreach_detail::Range> writes;
  auto valid = foreach_detail::self(context, args.self, attrs.alpha, require_storage, writes);
  if (!valid) return valid;
  valid = foreach_detail::reads(context, args.self, args.other, writes, require_storage);
  if (!valid) return valid;
  return foreach_detail::reads(context, args.self, args.third, writes, require_storage);
}

template <unsigned Version, class Args, class Attrs>
Support foreach_sqrt(const Context &context, const Args &args, const Attrs &,
                     bool require_storage, bool) {
  static_assert(Version == 1, "unsupported foreach sqrt rule version");
  std::vector<foreach_detail::Range> writes;
  auto valid = foreach_detail::self(context, args.self, 1.0, require_storage, writes);
  if (!valid) return valid;
  return foreach_detail::reads(context, args.self, args.other, writes, require_storage, false);
}

template <unsigned Version, class Args, class Attrs>
Support foreach_div_scalar(const Context &context, const Args &args, const Attrs &attrs,
                           bool require_storage, bool mutation) {
  if (static_cast<float>(attrs.alpha) == 0.0f)
    return Support::No("foreach division requires a nonzero FP32 divisor");
  return foreach_mul_scalar<Version>(context, args, attrs, require_storage, mutation);
}
} // namespace infini::ops::rules
