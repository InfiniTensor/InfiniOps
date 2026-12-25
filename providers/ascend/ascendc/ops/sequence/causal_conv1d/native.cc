#ifdef INFINIOPS_ASCEND_KERNEL
extern "C" __global__ __aicore__ void infini_causal_conv1d(
    GM_ADDR x, GM_ADDR w, GM_ADDR state, GM_ADDR bias, GM_ADDR bounds, GM_ADDR init,
    GM_ADDR dest, GM_ADDR y, GM_ADDR final_state, int64_t requests, int64_t tokens, int64_t channels,
    int64_t width, int64_t pool, int dtype, int it, int ot, int bt, int64_t w0, int64_t w2,
    int64_t xs0, int64_t xs1, int64_t xs2,
    int64_t ys0, int64_t ys1, int64_t ys2,
    int64_t ss0, int64_t ss1, int64_t ss2,
    int64_t fs0, int64_t fs1, int64_t fs2) {
  using namespace infini_vector;
  for (int64_t r = 0; r < requests; ++r) {
    int64_t begin = bounds ? index(bounds, r, bt) : 0;
    int64_t end = bounds ? index(bounds, r + 1, bt) : tokens;
    int64_t src = init ? index(init, r, it) : r;
    int64_t dst = dest ? index(dest, r, ot) : r;
    if (begin < 0 || end > tokens || begin > end || src < 0 || src >= pool ||
        dst < 0 || (dest && dst >= pool)) continue;
    int64_t batch = bounds ? 0 : r;
    for (int64_t ch = 0; ch < channels; ++ch) {
      for (int64_t t = begin; t < end; ++t) {
        float sum = bias ? read(bias, ch, dtype) : 0.f;
        for (int64_t j = 0; j <= width; ++j) {
          int64_t p = t + j - width;
          float value = p < begin ? read(state, src*ss0 + ch*ss1 + (p + width - begin)*ss2, dtype)
                                  : read(x, batch*xs0 + p*xs1 + ch*xs2, dtype);
          sum += value * read(w, ch*w0 + j*w2, dtype);
        }
        write(y, batch*ys0 + t*ys1 + ch*ys2, dtype, sum);
      }
      for (int64_t j = 0; j < width; ++j) {
        int64_t p = end - width + j;
        float value = p < begin ? read(state, src*ss0 + ch*ss1 + (p + width - begin)*ss2, dtype)
                                : read(x, batch*xs0 + p*xs1 + ch*xs2, dtype);
        write(final_state, dst*fs0 + ch*fs1 + j*fs2, dtype, value);
      }
    }
  }
}
#else
#include "../../launch.h"
#include <infini/ops/contracts/causal_conv1d.h>
#include "aclrtlaunch_infini_causal_conv1d.h"

namespace {
using namespace infini::ops;
using namespace infini::ops::ascend::vector;
struct Native final : sdk::Implementation<contracts::CausalConv1d> {
  static Support supports(const Context &c, const Args &a, const Attrs &v) {
    return active(c) && ((!a.bias || a.bias->IsContiguous()) && (!a.cu_seqlens || a.cu_seqlens->IsContiguous()) &&
                        (!a.initial_state_indices || a.initial_state_indices->IsContiguous()) &&
                        (!a.final_state_indices || a.final_state_indices->IsContiguous()))
        ? Support::Yes() : Support::No("AscendC CausalConv1d requires a supported Ascend910B2C binding");
  }
  void execute(const Context &c, const Args &a, const Attrs &v) override {
    const auto &src = a.initial_state_indices;
    const auto &dst = a.final_state_indices;
    const auto &final = a.final_conv_state ? *a.final_conv_state : a.conv_state;
    check(aclrtlaunch_infini_causal_conv1d(1, static_cast<aclrtStream>(c.stream),
        ptr(a.input), ptr(a.weight), ptr(a.conv_state), a.bias ? ptr(*a.bias) : nullptr,
        a.cu_seqlens ? ptr(*a.cu_seqlens) : nullptr, src ? ptr(*src) : nullptr,
        dst ? ptr(*dst) : nullptr, ptr(a.out), ptr(final), a.cu_seqlens ? a.cu_seqlens->numel() - 1 : a.input.size(0),
        a.input.size(1), a.input.size(2), a.weight.size(2) - 1, a.conv_state.size(0),
        type(a.input), src ? type(*src) : 0, dst ? type(*dst) : 0,
        a.cu_seqlens ? type(*a.cu_seqlens) : 0, a.weight.strides()[0], a.weight.strides()[2],
        a.input.strides()[0], a.input.strides()[1], a.input.strides()[2],
        a.out.strides()[0], a.out.strides()[1], a.out.strides()[2],
        a.conv_state.strides()[0], a.conv_state.strides()[1], a.conv_state.strides()[2],
        final.strides()[0], final.strides()[1], final.strides()[2]));
  }
};
} // namespace

#endif
INFINIOPS_IMPLEMENTATION(PRIMARY, Native)
