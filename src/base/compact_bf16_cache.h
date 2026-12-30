#pragma once
#include "operator.h"
#include "tensor.h"

namespace infini::ops {
// For exclusive head-major cache pages. Restore before varlen attention
// (-1), pack after it (+1) and append one token per sequence (0).
class CompactBf16Cache : public Operator<CompactBf16Cache> {
 public:
  CompactBf16Cache(Tensor q, const int64_t mode, const Tensor k, const Tensor v,
                   const std::optional<Tensor> bias, const Tensor positions,
                   const Tensor rope, const Tensor slots, const Tensor lengths,
                   const Tensor pages, const std::optional<Tensor> offsets,
                   Tensor cache, Tensor tags, Tensor out) {
    auto check = [](bool ok) {
      if (!ok)
        throw std::invalid_argument("Invalid Mars compact cache metadata");
    };
    auto local = [&](const Tensor t, DataType type) {
      return t.device() == q.device() && t.dtype() == type && t.IsContiguous();
    };
    auto bf = DataType::kBFloat16;
    check(mode >= -1 && mode <= 1 && q.ndim() == 3 && q.size(1) == 8 &&
          q.size(2) == 128 && q.size(0) > 0 && q.size(0) <= 65536);
    for (auto t : {q, k, v})
      check(t.device() == q.device() && t.dtype() == bf &&
            t.shape() == q.shape() && t.stride(0) % 8 == 0 &&
            t.stride(0) >= 1024 && t.stride(0) <= INT32_MAX &&
            t.stride(1) == 128 && t.stride(2) == 1);
    check(cache.device() == q.device() && cache.dtype() == bf &&
          cache.ndim() == 5 && cache.size(0) == 2 && cache.size(1) > 0 &&
          cache.size(1) <= 4096 && cache.size(2) == 256 && cache.size(3) == 8 &&
          cache.size(4) == 128);
    check(cache.stride(4) == 1 && cache.stride(3) == 32768 &&
          cache.stride(2) == 128 && cache.stride(1) == 262144 &&
          cache.stride(0) == static_cast<int64_t>(cache.size(1)) * 262144);
    check(local(tags, DataType::kInt32) &&
          tags.numel() == cache.size(1) * 4096);
    check(local(lengths, DataType::kInt32) && lengths.ndim() == 1 &&
          lengths.numel() >= 1 && lengths.numel() <= 16);
    auto batch = lengths.numel();
    check(pages.device() == q.device() && pages.dtype() == DataType::kInt32 &&
          pages.ndim() == 2 && pages.size(0) == batch && pages.size(1) > 0 &&
          pages.size(1) <= 32 && pages.stride(1) == 1 &&
          pages.stride(0) >= static_cast<int64_t>(pages.size(1)) &&
          pages.stride(0) <= INT32_MAX);
    if (mode == 0) {
      check(q.size(0) == batch && local(out, bf) && out.shape() == q.shape());
      if (bias) check(local(*bias, bf) && bias->numel() == 3072);
      for (auto t : {slots, positions})
        check(local(t, DataType::kInt64) && t.numel() == batch);
      check(local(rope, bf) && rope.ndim() == 2 && rope.size(0) > 0 &&
            rope.size(1) == 128);
      bytes_ = batch * 8 * 128 * 129 * sizeof(float);
    } else {
      check(offsets && local(*offsets, DataType::kInt32) &&
            offsets->numel() == batch + 1);
    }
  }
  virtual void operator()(Tensor q, const int64_t mode, const Tensor k,
                          const Tensor v, const std::optional<Tensor> bias,
                          const Tensor positions, const Tensor rope,
                          const Tensor slots, const Tensor lengths,
                          const Tensor pages,
                          const std::optional<Tensor> offsets, Tensor cache,
                          Tensor tags, Tensor out) const = 0;
  std::size_t workspace_size_in_bytes() const override { return bytes_; }

 private:
  size_t bytes_ = 0;
};
}  // namespace infini::ops
