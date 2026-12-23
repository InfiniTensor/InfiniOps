#pragma once
#include <cstdint>
namespace infini::ops::cuda_style {
struct RmsNormLaunch {
  std::size_t heads, width; std::uint32_t rows;
  std::int64_t in_batch, in_head, out_batch, out_head; int block_size;
};
struct Observed {
  RmsNormLaunch launch{}; int constructions=0, runs=0;
  void *stream=nullptr, *input=nullptr, *weight=nullptr, *output=nullptr;
  float eps=0;
};
inline Observed observed;
template <class Backend, bool FrozenNative> class RmsNormSubmission {
public:
  explicit RmsNormSubmission(const RmsNormLaunch &layout) : layout_(layout) {
    static_assert(FrozenNative, "legacy adapter must use frozen policy");
    observed.launch=layout_; ++observed.constructions;
  }
  void run(typename Backend::Stream stream, const Tensor &input, const Tensor &weight,
           float eps, const Tensor &out) const {
    ++observed.runs; observed.launch=layout_; observed.stream=stream;
    observed.input=input.data(); observed.weight=weight.data(); observed.output=out.data(); observed.eps=eps;
  }
private:
  RmsNormLaunch layout_;
};
}
