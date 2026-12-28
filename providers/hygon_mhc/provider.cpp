#include <ATen/ATen.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <infini/ops/hygon_mhc.h>

// The DAS wheels export these C++ entry points, not dispatcher schemas.
namespace at::native {
std::tuple<Tensor, Tensor, Tensor> hc_mix_stats_sinkhorn_deepgemm(
    const Tensor&, const std::vector<Tensor>&, const Tensor&, const Tensor&,
    long, double, double, long);
}
namespace deepgemm::mega_mhc {
using T = at::Tensor;
using Opt = const std::optional<T>&;
T mega_mhc_prepare_fn(const T&);
void mega_mhc(const T&, const T&, Opt, const T&, const T&, const T&, const T&,
              const T&, const int&, const float&, const float&, const float&,
              const float&, const int&, const T&, const float&, const float&,
              const T&, Opt, const T&, const T&, Opt, Opt, Opt, Opt, Opt, Opt,
              const int&);
}  // namespace deepgemm::mega_mhc

namespace {
using T = at::Tensor;
#if __has_include(<ATen/hip/MemPool.h>)
using Guard = c10::cuda::CUDAStreamGuard;
using c10::cuda::getStreamFromExternal;
#else
using Guard = c10::hip::HIPStreamGuard;
using c10::hip::getStreamFromExternal;
#endif
using Stream = decltype(getStreamFromExternal(nullptr, 0));
constexpr int H = 5120;
struct Plan {
  Stream stream;
  std::vector<T> parts;
  T fn, packed;
  T view(const void* p, at::IntArrayRef shape,
         at::ScalarType dtype = at::kFloat) const {
    return at::from_blob(
        const_cast<void*>(p), shape,
        at::TensorOptions().device(stream.device()).dtype(dtype));
  }
};

template <class Fn>
const char* invoke(Fn fn) {
  try {
    fn();
    auto err = hipGetLastError();
    if (err != hipSuccess) throw std::runtime_error(hipGetErrorString(err));
    return nullptr;
  } catch (const std::exception& e) {
    thread_local std::string message;
    message = e.what();
    return message.c_str();
  }
}
}  // namespace

const char* infiniops_hcu_mhc_create(void** plan, int device, void* stream,
                                     const void* attention, const void* ffn) {
  return invoke([&] {
    auto external =
        getStreamFromExternal(static_cast<hipStream_t>(stream), device);
    Guard guard(external);
    Plan p{external};
    auto weight = p.view(attention, {24, 4 * H});
    // Truncated TF32 high part and a compensated residual, as in LightOp.
    auto high = at::bitwise_and(weight.view(at::kInt), -8192).view(at::kFloat);
    p.parts = {high, weight - high};
    p.fn = p.view(ffn, {24, 4 * H});
    p.packed = deepgemm::mega_mhc::mega_mhc_prepare_fn(p.fn);
    *plan = new Plan(std::move(p));
  });
}

void infiniops_hcu_mhc_destroy(void* plan) { delete static_cast<Plan*>(plan); }

const char* infiniops_hcu_mhc_project(void* plan, int rows, const void* streams,
                                      const void* scale, const void* bias,
                                      float rms_eps, float hc_eps, int iters,
                                      void* intermediate) {
  return invoke([&] {
    const auto& p = *static_cast<Plan*>(plan);
    Guard guard(p.stream);
    auto [pre, post, comb] = at::native::hc_mix_stats_sinkhorn_deepgemm(
        p.view(streams, {rows, 4 * H}, at::kBFloat16), p.parts,
        p.view(scale, {3}), p.view(bias, {24}), iters, rms_eps, hc_eps, 4);
    auto out = p.view(intermediate, {rows * 24LL});
    at::cat_out(out, {pre.flatten(), post.flatten(), comb.flatten()}, 0);
  });
}

const char* infiniops_hcu_mhc_boundary(void* plan, int rows,
                                       const void* streams, const void* branch,
                                       const void* intermediate,
                                       const void* scale, const void* bias,
                                       const void* norm, float rms_eps,
                                       float hc_eps, int iters, void* updated,
                                       void* next, void* normalized) {
  return invoke([&] {
    const auto& p = *static_cast<Plan*>(plan);
    Guard guard(p.stream);
    auto gates = static_cast<const float*>(intermediate);
    auto pre = p.view(gates, {rows, 4, 1});
    auto post = p.view(gates + rows * 4LL, {rows, 4, 1});
    auto comb = p.view(gates + rows * 8LL, {rows, 4, 4});
    auto new_pre = at::empty_like(pre);
    auto new_post = at::empty_like(post);
    auto new_comb = at::empty_like(comb);
    // Shifted mode: collapse with the *input* pre, preserve new_pre for
    // the following attention. Null pre would select unshifted semantics.
    deepgemm::mega_mhc::mega_mhc(
        p.view(branch, {rows, H}, at::kBFloat16),
        p.view(streams, {rows, 4, H}, at::kBFloat16), pre, post, comb, p.fn,
        p.view(scale, {3}), p.view(bias, {24}), 4, rms_eps, hc_eps, 2.f, hc_eps,
        iters, p.view(norm, {H}, at::kBFloat16), rms_eps, 1.f,
        p.view(updated, {rows, 4, H}, at::kBFloat16), new_pre, new_post,
        new_comb, p.view(normalized, {rows, H}, at::kBFloat16), {}, {}, {}, {},
        p.packed, 0);
    auto out = p.view(next, {rows, 24});
    at::cat_out(
        out, {new_pre.flatten(1), new_post.flatten(1), new_comb.flatten(1)}, 1);
  });
}
