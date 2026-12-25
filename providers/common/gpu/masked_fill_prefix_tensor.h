#pragma once
#include "logical.h"
#include <infini/ops/contracts/masked_fill_prefix_tensor.h>
namespace {
__global__ void fill_prefix(View x, View mask, View scalar, View out, Size width) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < x.count; i += gridDim.x * blockDim.x) {
    const bool fill = mask.at<bool>(i / (x.count / mask.count));
    auto src = fill ? static_cast<const char *>(scalar.ptr)
                    : static_cast<const char *>(x.ptr) + x.offset(i) * width;
    auto dst = static_cast<char *>(out.ptr) + out.offset(i) * width;
    for (Size j = 0; j < width; ++j) dst[j] = src[j];
  }
}
struct Native final : Logical<contracts::MaskedFillPrefixTensor> {
  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    if (!a.out.numel()) return;
    fill_prefix<<<blocks(a.out.numel()), 256, 0, static_cast<Stream>(ctx.stream)>>>(
        View(a.input), View(a.mask), View(a.value), View(a.out), a.out.element_size());
    check_launch();
  }
};
} // namespace
