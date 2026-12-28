#pragma once
#include "execution.h"

namespace infini::ops::aten_ops {
using OutFirst = at::Tensor &(*)(at::Tensor &, const at::Tensor &);
using OutLast = at::Tensor &(*)(const at::Tensor &, at::Tensor &);

// The public pointwise rule has already validated layouts, aliasing, dtype
// and sizes. Never let an out overload infer or resize the caller's output.
template<class C, auto Op, DataType... Excluded>
struct UnaryOut : Kernel<C> {
  static Support accepts(const typename C::Args &args, const typename C::Attrs &) {
    if (((args.input.dtype() == Excluded) || ...))
      return Support::No("ATen unary dtype disabled for this backend");
    return Support::Yes();
  }

  static void run(const typename C::Args &args, const typename C::Attrs &) {
    if (!args.out.numel()) return;
    const auto input = view(args.input);
    auto out = view(args.out);
    if constexpr (std::is_same_v<decltype(Op), OutFirst>)
      Op(out, input);
    else
      Op(input, out);
    if (out.data_ptr() != args.out.data())
      throw std::runtime_error("ATen unary replaced caller-owned output");
  }
};
} // namespace infini::ops::aten_ops
