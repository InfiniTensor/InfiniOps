#pragma once

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "../../../common/cuda_style/mul/submission.h"

namespace infini::ops::metax {

class MulSubmission final {
  using Backend = Runtime<Device::Type::kMetax>;

public:
  MulSubmission(const Tensor &input, const Tensor &other, const Tensor &out)
      : implementation_(input, other, out) {}

  MulSubmission(const Tensor &out, const Tensor::Strides &input_strides,
                const Tensor::Strides &other_strides, bool input_contiguous, bool other_contiguous)
      : implementation_(out, input_strides, other_strides, input_contiguous, other_contiguous) {}

  INFINIOPS_INTERNAL void run(Backend::Stream stream, const void *input, const void *other,
                             void *out) const;

private:
  cuda_style::MulSubmission<Backend, cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>, true> implementation_;
};

}
