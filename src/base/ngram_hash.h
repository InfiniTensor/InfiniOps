#pragma once
#include <climits>
#include <cmath>
#include <stdexcept>

#include "operator.h"
namespace infini::ops {
// Each live slot occupies one contiguous run. Position zero starts fresh;
// otherwise history [slots,N-1] carries compressed IDs newest first. The
// result is [layers,T,(N-1)*heads]. Negative slots mark padding.
class NgramHash : public Operator<NgramHash> {
 public:
  NgramHash(const Tensor tokens, const Tensor slots, const Tensor positions,
            const Tensor vocab, const Tensor multipliers, const Tensor primes,
            const Tensor offsets, int64_t pad, Tensor history, Tensor context,
            Tensor out) {
    if (tokens.ndim() != 1 || tokens.size(0) > INT_MAX ||
        (tokens.dtype() != DataType::kInt64 &&
         tokens.dtype() != DataType::kInt32) ||
        slots.shape() != tokens.shape() ||
        positions.shape() != tokens.shape() ||
        slots.dtype() != DataType::kInt32 ||
        positions.dtype() != DataType::kInt32 || vocab.ndim() != 1 ||
        vocab.dtype() != DataType::kInt32 || pad < 0 ||
        pad >= int64_t(vocab.size(0)) || multipliers.ndim() != 2 ||
        multipliers.dtype() != DataType::kInt64 || !multipliers.size(0) ||
        multipliers.size(1) < 2 || multipliers.size(1) > INT_MAX ||
        primes.ndim() != 3 || primes.dtype() != DataType::kInt64 ||
        offsets.dtype() != DataType::kInt64 ||
        offsets.shape() != primes.shape() ||
        primes.size(0) != multipliers.size(0) ||
        primes.size(1) != multipliers.size(1) - 1 || !primes.size(2))
      throw std::invalid_argument(
          "NgramHash: invalid tokens, compressed vocabulary or hash "
          "parameters");
    if (history.ndim() != 2 || history.dtype() != DataType::kInt32 ||
        !history.size(0) || history.size(1) != primes.size(1) ||
        context.ndim() != 2 || context.dtype() != DataType::kInt32 ||
        context.size(0) != tokens.size(0) ||
        context.size(1) != multipliers.size(1) || out.ndim() != 3 ||
        out.dtype() != DataType::kInt64 || out.size(0) != primes.size(0) ||
        out.size(1) != tokens.size(0) ||
        out.size(2) != primes.size(1) * primes.size(2))
      throw std::invalid_argument(
          "NgramHash: invalid history, scratch or output");
    for (const auto& t : {tokens, slots, positions, vocab, multipliers, primes,
                          offsets, history, context, out})
      if (!t.IsContiguous() || t.device() != tokens.device())
        throw std::invalid_argument(
            "NgramHash requires contiguous tensors on one device");
  }
  virtual void operator()(const Tensor tokens, const Tensor slots,
                          const Tensor positions, const Tensor vocab,
                          const Tensor multipliers, const Tensor primes,
                          const Tensor offsets, int64_t pad, Tensor history,
                          Tensor context, Tensor out) const = 0;
};
}  // namespace infini::ops
