#pragma once

#include "../../copy/inline_layout.h"
#include <infini/ops/contracts/copy.h>

namespace infini::ops::cuda_style::inline_copy {
using Layout = movement::InlineCopyLayout;

template <class Word>
__global__ void copy_strided(Word *__restrict__ out, const Word *__restrict__ input,
                             Layout layout) {
  std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= layout.count) return;
  std::size_t src = 0, dst = 0;
#pragma unroll
  for (unsigned d = movement::inline_copy_max_rank - 1; d > 0; --d) {
    if (d >= layout.rank) continue;
    const auto coord = i % layout.shape[d];
    i /= layout.shape[d];
    src += coord * layout.src[d];
    dst += coord * layout.dst[d];
  }
  // The outer coordinate is the remaining quotient. For a one-element
  // broadcast both offsets are zero, including when all axes were squeezed.
  out[dst + i * layout.dst[0]] = input[src + i * layout.src[0]];
}

template <class Word, class Stream>
inline void launch(Layout layout, Stream stream, const Tensor &input, const Tensor &out) {
  constexpr unsigned threads = 256;
  const auto blocks = (layout.count - 1) / threads + 1;
  copy_strided<<<blocks, threads, 0, stream>>>(
      static_cast<Word *>(const_cast<void *>(out.data())),
      static_cast<const Word *>(input.data()), layout);
}

using Copy = contracts::Copy;
using Submit = void (*)(const Context &, const Copy::Args &, const Layout &);

struct Stateless {
  void operator()(const Context &) const {}
};

template <Submit submit, bool CaptureSafe = false, class Validate = Stateless>
class Plan final : public sdk::Implementation<Copy> {
public:
  explicit Plan(Layout layout) : layout_(layout) {}
  bool capture_safe() const override { return CaptureSafe; }

  void execute(const Context &ctx, const Copy::Args &args, const Copy::Attrs &) override {
    validate_(ctx);
    // Distinct overlapping views were rejected by the Copy rule.
    if (args.input.data() != args.out.data()) submit(ctx, args, layout_);
  }

private:
  Validate validate_;
  Layout layout_;
};

} // namespace infini::ops::cuda_style::inline_copy
