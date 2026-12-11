#pragma once

#include <cmath>
#include <cstddef>
#include <limits>

namespace infini::ops::metax::linked_torch {
template <class Attrs>
bool fits_attention_abi(const Attrs &attrs) {
  constexpr auto integer_max = std::numeric_limits<int>::max();
  return attrs.window_size[0] <= integer_max && attrs.window_size[1] <= integer_max &&
         (!attrs.softmax_scale || std::abs(*attrs.softmax_scale) <= std::numeric_limits<float>::max());
}

inline constexpr std::size_t attention_page_alignment = 256;
} // namespace infini::ops::metax::linked_torch
