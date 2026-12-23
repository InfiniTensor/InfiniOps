#include "../training_backend.h"
#include "../../../common/cuda_style/paged_attention/submit.cuh"

namespace infini::ops::cuda_style::paged {
namespace {
struct Native : metax_training::Backend {
  using Half = __half;
  __device__ static float down(float x, int n) { return __shfl_down_sync(~0ULL, x, n, lanes); }
  __device__ static float first(float x) { return __shfl_sync(~0ULL, x, 0, lanes); }
};
} // namespace

template<> bool Runtime<Native::device>::current(const Context &ctx, Owner &owner) {
  mcCtx_t current{};
  if (!Native::current(ctx) || mcCtxGetCurrent(&current) != mcSuccess || !current)
    return false;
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
void register_provider(sdk::Registry &r) {
  add<Write, Native::device>(r, "metax.maca.paged_write");
  add<Prefill, Native::device>(r, "metax.maca.paged_prefill");
  add<Decode, Native::device>(r, "metax.maca.paged_decode");
}
} // namespace
} // namespace infini::ops::cuda_style::paged

INFINIOPS_REGISTER_PROVIDER_SET(metax_maca_paged_attention, infini::ops::cuda_style::paged::register_provider)
