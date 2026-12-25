#pragma once
#include "transfer.h"
#include <infini/ops/contracts/fill.h>
#include <infini/ops/online.h>
#include <cmath>

namespace {
// Positive zero has an all-zero representation for every Fill storage type.
// Preserve signed zero, padding and all nonzero conversions in the typed kernel.
template <auto CheckStream>
struct RuntimeZeroFill final : infini::ops::sdk::Implementation<infini::ops::contracts::Fill> {
  static infini::ops::Support supports(const infini::ops::Context &ctx, const Args &args, const Attrs &v) {
    if (v.value != 0 || std::signbit(v.value) || !args.out.IsContiguous() || !args.out.numel() ||
        args.out.numel() > SIZE_MAX / args.out.element_size())
      return infini::ops::Support::No("RT zero fill requires dense nonempty output and positive zero");
    return CheckStream(ctx);
  }
  void execute(const infini::ops::Context &ctx, const Args &a, const Attrs &) override {
    namespace api = infini::rt::runtime;
    if (api::MemsetAsync(const_cast<void *>(a.out.data()), 0, a.out.numel() * a.out.element_size(),
                         static_cast<api::Stream>(ctx.stream)) != api::kSuccess)
      throw std::runtime_error("InfiniRT asynchronous zero fill failed");
  }
};
using ZeroFill = RuntimeZeroFill<infini::ops::movement::transfer::supports>;
} // namespace
