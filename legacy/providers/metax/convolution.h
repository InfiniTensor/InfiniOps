#pragma once

#include <infini/ops/compat/generated.h>

#include "native/cuda/metax/runtime_.h"
#include "../../../providers/metax/maca/convolution/submission.h"
#include "../../../providers/metax/maca/convolution/legacy_metadata.h"

#include <vector>

namespace infini::ops::compat {
class MetaXConvolution final : public Convolution {
  using Backend = Runtime<Device::Type::kMetax>;

public:
  MetaXConvolution(Tensor input, Tensor weight, std::optional<Tensor> bias,
                   std::vector<std::int64_t> stride, std::vector<std::int64_t> padding,
                   std::vector<std::int64_t> dilation, bool transposed,
                   std::vector<std::int64_t> output_padding, std::int64_t groups, Tensor out)
      : Convolution(input, weight, bias, stride, padding, dilation, transposed,
                    output_padding, groups, out),
        metadata_owner_(metadata_) {}

  void operator()(Tensor input, Tensor weight, std::optional<Tensor> bias,
                  std::vector<std::int64_t>, std::vector<std::int64_t>,
                  std::vector<std::int64_t>, bool, std::vector<std::int64_t>, std::int64_t,
                  Tensor out) const override {
    const auto &m = metadata_;
    if (!m.output_size)
      return;
    metax::submit_convolution(stream_, metadata_owner_.views(),
                              {m.output_size, m.spatial_ndim, m.kernel_size, m.groups,
                               m.out_type, m.has_bias},
                              input.data(), weight.data(), bias ? bias->data() : nullptr, out.data());
  }

private:
  metax::LegacyConvolutionMetadata<Backend> metadata_owner_;
};
} // namespace infini::ops::compat
