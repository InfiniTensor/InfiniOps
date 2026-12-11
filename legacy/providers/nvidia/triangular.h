#pragma once

#include <infini/ops/compat/generated.h>
#include <infini/ops/compat/provider.h>

#include "../../../providers/nvidia/cuda/triangular/submission.h"

namespace infini::ops {

template <class Key, bool Upper>
class NvidiaTriangular final : public Key {
public:
  NvidiaTriangular(Tensor input, std::int64_t diagonal, Tensor out)
      : Key(input, diagonal, out), metadata_(triangular_detail::Validate(input, diagonal, out)) {}

  bool capture_safe() const override { return true; }

  void operator()(Tensor input, std::int64_t, Tensor out) const override {
    nvidia_triangular::submit<Upper>(
        input, out, metadata_, static_cast<cudaStream_t>(this->stream_));
  }

private:
  triangular_detail::Metadata metadata_;
};

} // namespace infini::ops
