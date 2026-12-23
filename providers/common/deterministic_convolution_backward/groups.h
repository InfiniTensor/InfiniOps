#pragma once

namespace infini::ops::convolution_detail {
// The public contract checks dimensionality and spatial geometry.
// The strided kernels handle one filter per channel or a dense convolution.
template <class Args, class Attrs>
bool supported_groups(const Args &a, const Attrs &attrs) {
  return attrs.groups == 1 ||
         (attrs.groups > 1 && attrs.groups == a.input.size(1) &&
          a.weight.size(0) == a.input.size(1) && a.weight.size(1) == 1);
}
} // namespace infini::ops::convolution_detail
