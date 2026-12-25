#include "../training_backend.h"
#include "../../../common/cuda_style/paged_attention/submit.cuh"

#include <stdexcept>
#include <string>

namespace infini::ops::cuda_style::paged {
namespace {
struct Native : metax_training::Backend {
  using Half = __half;
  __device__ static float down(float x, int n) { return __shfl_down_sync(~0ULL, x, n, lanes); }
  __device__ static float first(float x) { return __shfl_sync(~0ULL, x, 0, lanes); }
};
} // namespace

template<> bool Runtime<Native::device>::current(const Context &ctx, Owner &owner) {
  const auto check = [](mcError_t status, const char *api) {
    if (status != mcSuccess)
      throw std::runtime_error(std::string(api) + " failed: " + std::to_string(status));
  };
  int index = -1;
  check(mcGetDevice(&index), "mcGetDevice");
  if (index != ctx.device.index())
    return false;
  mcCtx_t current{};
  check(mcCtxGetCurrent(&current), "mcCtxGetCurrent");
  if (!current)
    return false;
  if (ctx.stream) {
    mcCtx_t stream_context{};
    check(mcStreamGetCtx(static_cast<Native::Stream>(ctx.stream), &stream_context), "mcStreamGetCtx");
    if (stream_context != current)
      return false;
  }
  owner.context = current;
  return true;
}

template<> bool Runtime<Native::device>::capture_safe() { return false; }

template<> void Runtime<Native::device>::attention(const Context &ctx, const Layout &g,
                                                    Inputs x, DataType dtype) {
  submit<Native>(ctx, g, x, dtype);
}

template<> void Runtime<Native::device>::write(const Context &ctx, const Write::Args &a) {
  submit_write<Native>(ctx, a);
}

namespace {
struct metax_maca_paged_attention final {
  static void publish(sdk::Registry &r);
};

void metax_maca_paged_attention::publish(sdk::Registry &r) {
  add<Write, Native::device>(r, "metax.maca.paged_write");
  add<Prefill, Native::device>(r, "metax.maca.paged_prefill");
  add<Decode, Native::device>(r, "metax.maca.paged_decode");
}
} // namespace
} // namespace infini::ops::cuda_style::paged

using metax_maca_paged_attention = infini::ops::cuda_style::paged::metax_maca_paged_attention;
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_paged_attention)
