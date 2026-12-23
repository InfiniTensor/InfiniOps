#pragma once

#include "device.h"
#ifdef TEST_MODERN_ONLY
#include <infini/ops/runtime.h>
#else
#include <infini/ops.h>
#endif

namespace cambricon_test {
using infini::ops::DataType;
using infini::ops::Device;
using infini::ops::Tensor;

struct Layout {
  Tensor::Shape shape;
  Tensor::Strides strides;
  std::size_t words;
};

inline Layout read_layout(std::istream &fixture) {
  std::size_t rank, words;
  require(bool(fixture >> rank >> words), "missing buffer dimensions");
  auto shape = read_words<std::size_t>(fixture, rank);
  auto strides = read_words<std::size_t>(fixture, rank);
  return {Tensor::Shape(shape.begin(), shape.end()),
          Tensor::Strides(strides.begin(), strides.end()), words};
}

template <class Word> struct InputPair {
  InputPair(std::istream &fixture, DataType dtype, Device device)
      : layout(read_layout(fixture)), initial(read_words<Word>(fixture, layout.words)),
        first(initial.size() * sizeof(Word)), second(first.bytes),
        a(first.data, layout.shape, dtype, device, layout.strides),
        b(second.data, layout.shape, dtype, device, layout.strides) {
    first.put(initial);
    second.put(initial);
  }
  Layout layout;
  std::vector<Word> initial;
  Buffer first, second;
  const Tensor a, b;
};

} // namespace cambricon_test
