#pragma once
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <vector>
namespace infini::ops {
inline int metadata_reads=0;
struct Tensor {
  using Size = std::size_t;
  using Shape = std::vector<Size>;
  using Strides = std::vector<std::ptrdiff_t>;
  void *address; Shape dims; Strides steps; int type=0;
  Shape shape() const { ++metadata_reads; return dims; }
  Strides strides() const { ++metadata_reads; return steps; }
  Size ndim() const { ++metadata_reads; return dims.size(); }
  Size size(int i) const { ++metadata_reads; return dims.at(i < 0 ? int(dims.size())+i : i); }
  int dtype() const { return type; }
  void *data() const { return address; }
};
}
