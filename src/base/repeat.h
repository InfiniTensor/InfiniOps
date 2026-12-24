#pragma once

#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "operator.h"

namespace infini::ops {

// PyTorch v2.10 Tensor.repeat
// Defaults are resolved by the caller. Tuple outputs use caller-owned storage.
class Repeat : public Operator<Repeat> {
 public:
  Repeat(const Tensor input,
         const std::vector<int64_t> repeats,
         Tensor out) {
    if (repeats.size() < input.ndim() || out.ndim() != repeats.size())
      throw std::invalid_argument("invalid repeat rank");
    const size_t pad = repeats.size() - input.ndim();
    for (size_t i = 0; i < repeats.size(); ++i) {
      const size_t size = i < pad ? 1 : input.size(i - pad);
      if (repeats[i] < 0 || (size && static_cast<size_t>(repeats[i]) >
          std::numeric_limits<size_t>::max() / size) || out.size(i) != size * repeats[i])
        throw std::invalid_argument("invalid repeat dimension");
    }
  }

  virtual void operator()(const Tensor input,
                          const std::vector<int64_t> repeats,
                          Tensor out) const = 0;
};

}  // namespace infini::ops
