#pragma once
#include "../reduced.h"
#include <aclnnop/aclnn_add.h>
#include <aclnnop/aclnn_mul.h>

namespace infini::ops::ascend::spatial {
using aclnn::at_offset;
using aclnn::copy_bytes;
using aclnn::transfer_view;
using aclnn::check;
using reduced::submit;

class Slots {
  std::size_t pitch_;
  WorkspaceLease lease_;
public:
  Slots(const Context &c, std::size_t bytes, std::size_t slots)
      : pitch_((bytes + 255) & ~std::size_t{255}), lease_(c.acquire_workspace(slots * pitch_)) {
    if (!lease_.data || lease_.size_in_bytes < pitch_ * slots)
      throw std::runtime_error("insufficient Ascend vision workspace");
  }
  char *operator[](std::size_t slot) const {
    return static_cast<char *>(lease_.data.get()) + pitch_ * slot;
  }
};

// Both the general NC spatial operator and its rank-four FP32 restriction
// use the same tap order, grouped input mapping and accumulation semantics.
template<class C>
class DirectConvolution final : public sdk::Implementation<C> {
public:
  using Args = typename C::Args;
  using Attrs = typename C::Attrs;
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    if (!reduced::available(c, {})) return Support::No("Ascend stream and scratch required");
    if (!a.out.numel()) return Support::Yes();
    const auto taps = a.weight.numel() / a.weight.size(0);
    if (!taps || taps > 64 || a.out.numel() > 4096 / taps)
      return Support::No("Ascend direct convolution exceeds the device copy budget");
    for (std::size_t j = 0; j < v.stride.size(); ++j)
      if (v.stride[j] > INT32_MAX || v.padding[j] > INT32_MAX || v.dilation[j] > INT32_MAX)
        return Support::No("Ascend direct convolution geometry exceeds int32");
    return Support::Yes();
  }

  void execute(const Context &c, const Args &a, const Attrs &v) override {
    auto n = a.out.numel();
    if (!n) return;
    const auto taps = a.weight.numel() / a.weight.size(0);
    const auto channels = a.out.size(1), plane = n / channels / a.out.size(0);
    const auto width = a.out.element_size();
    const auto type = ToAclDtype(a.out.dtype());
    Slots s(c, n * sizeof(float), 6);
    std::vector<std::int64_t> shape{static_cast<std::int64_t>(n)};
    AclTensorCache raw(shape, type, nullptr), x(shape, ACL_FLOAT, nullptr), w(shape, ACL_FLOAT, nullptr),
                   product(shape, ACL_FLOAT, nullptr), sum(shape, ACL_FLOAT, nullptr);
    auto *acc = sum.get(s[0]);
    auto *term = product.get(s[1]);
    auto one = reduced::scalar(1.0f, ACL_FLOAT);
    auto clear = [&](void *p, std::size_t bytes) {
      check(aclrtMemsetAsync(p, bytes, 0, bytes, static_cast<aclrtStream>(c.stream)), "zero convolution padding");
    };
    auto convert = [&](void *src, aclTensor *dest) {
      submit<aclnnCastGetWorkspaceSize, aclnnCast>(c, "cast convolution operands", raw.get(src), ACL_FLOAT, dest);
    };
    if (a.bias) {
      auto *b = width == 4 ? s[0] : s[2];
      for (std::size_t i = 0; i < n; ++i)
        copy_bytes(c, b + i * width, at_offset(*a.bias, i / plane % channels * a.bias->stride(0)), width);
      if (width != 4) convert(b, acc);
    } else clear(s[0], n * sizeof(float));

    // Bias first, then input channel and row-major spatial tap. Cast once
    // after the complete FP32 reduction, including for grouped BF16/FP16.
    for (std::size_t t = 0; t < taps; ++t) {
      clear(s[2], n * width);
      clear(s[3], n * width);
      for (std::size_t i = 0; i < n; ++i) {
        auto q = i, k = t;
        std::size_t xo = 0, wo = 0;
        bool valid = true;
        for (auto d = a.out.ndim(); d-- > 2;) {
          const auto src = (q % a.out.size(d)) * v.stride[d-2] + (k % a.weight.size(d)) * v.dilation[d-2];
          const auto pad = static_cast<std::size_t>(v.padding[d-2]);
          if (src < pad || src - pad >= a.input.size(d)) { valid = false; break; }
          xo += (src - pad) * a.input.stride(d);
          wo += (k % a.weight.size(d)) * a.weight.stride(d);
          q /= a.out.size(d);
          k /= a.weight.size(d);
        }
        if (!valid) continue;
        const auto oc = q % channels, group = oc / (channels / v.groups);
        xo += (q / channels) * a.input.stride(0) + (group * a.weight.size(1) + k) * a.input.stride(1);
        wo += oc * a.weight.stride(0) + k * a.weight.stride(1);
        copy_bytes(c, s[2] + i * width, at_offset(a.input, xo), width);
        copy_bytes(c, s[3] + i * width, at_offset(a.weight, wo), width);
      }
      auto *lhs = x.get(width == 4 ? s[2] : s[4]);
      auto *rhs = w.get(width == 4 ? s[3] : s[5]);
      if (width != 4) { convert(s[2], lhs); convert(s[3], rhs); }
      submit<aclnnMulGetWorkspaceSize, aclnnMul>(c, "convolution product", lhs, rhs, term);
      submit<aclnnInplaceAddGetWorkspaceSize, aclnnInplaceAdd>(c, "convolution accumulation", acc, term, one.get());
    }
    if (width != 4)
      submit<aclnnCastGetWorkspaceSize, aclnnCast>(c, "cast convolution result", acc, type, raw.get(s[2]));
    transfer_view(c, a.out, width == 4 ? s[0] : s[2], true);
  }
};

} // namespace infini::ops::ascend::spatial
