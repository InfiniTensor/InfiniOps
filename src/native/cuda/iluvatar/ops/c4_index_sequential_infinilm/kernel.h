#pragma once

#include "base/c4_index_sequential_infinilm.h"
#include "native/cuda/iluvatar/ops/c4_index_infinilm/kernel.h"

namespace infini::ops {

template <>
class Operator<C4IndexSequentialInfinilm, Device::Type::kIluvatar>
    : public C4IndexSequentialInfinilm {
 public:
  static bool supports(Tensor key, Tensor slots, Tensor pages, Tensor lengths,
                       Tensor cache, Tensor out) {
    return v4_c4::supports_cache(key, slots, pages, lengths, cache, out);
  }

  Operator(Tensor key, Tensor slots, Tensor pages, Tensor lengths, Tensor cache,
           Tensor out)
      : C4IndexSequentialInfinilm(key, slots, pages, lengths, cache, out) {
    if (!supports(key, slots, pages, lengths, cache, out))
      throw std::invalid_argument(
          "Invalid DeepSeek V4 sequential C4 index geometry");
  }

  bool capture_safe() const override { return true; }

  void operator()(Tensor key, Tensor slots, Tensor pages, Tensor lengths,
                  Tensor cache, Tensor out) const override {
    if (!supports(key, slots, pages, lengths, cache, out))
      throw std::invalid_argument(
          "Invalid DeepSeek V4 sequential C4 index execution");

    static_assert(kMaxCandidates == v4_c4::kTop);
    const auto stream = static_cast<cudaStream_t>(stream_);
    v4_c4::write_key_cache(key, slots, cache, stream);
    v4_c4::sequential_indices(pages, lengths, cache, out, stream);
    if (cudaGetLastError() != cudaSuccess)
      throw std::runtime_error("DeepSeek V4 sequential C4 index launch failed");
  }
};

}  // namespace infini::ops
