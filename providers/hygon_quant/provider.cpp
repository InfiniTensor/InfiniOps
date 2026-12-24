#include <ATen/ATen.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <infini/ops/hygon_quant.h>
#include <rocblas/rocblas.h>

#include <map>
#include <stdexcept>
#include <string>

#include "kernels.h"

// Optional DTK provider. Resolve these against the matching HCU wheels at link
// time so an incompatible installation fails when the provider is opened.
namespace deepgemm {
at::Tensor m_grouped_marlin_w4a8_gemm_nt_masked_hipc(at::Tensor, at::Tensor,
                                                     at::Tensor, at::Tensor,
                                                     at::Tensor, at::Tensor,
                                                     int, int, int);
}
namespace at::native {
void fuse_silu_mul_clamp_quant_ep(at::Tensor&, at::Tensor&, at::Tensor&, double,
                                  const at::Tensor&, int, bool,
                                  const std::optional<at::Tensor>&);
void fuse_silu_mul_clamp_quant(at::Tensor&, at::Tensor&, at::Tensor&, double,
                               bool, const std::optional<at::Tensor>&,
                               const std::optional<at::Tensor>&, int);
}  // namespace at::native
namespace {
using T = at::Tensor;
#if __has_include(<ATen/hip/MemPool.h>)
using Guard = c10::cuda::CUDAStreamGuard;
using c10::cuda::getStreamFromExternal;
#else
using Guard = c10::hip::HIPStreamGuard;
using c10::hip::getStreamFromExternal;
#endif
void check(rocblas_status status) {
  if (status != rocblas_status_success)
    throw std::runtime_error("rocBLAS INT8: " + std::to_string(status));
}
struct Blas {
  rocblas_handle h{};
  Blas() { check(rocblas_create_handle(&h)); }
  ~Blas() { rocblas_destroy_handle(h); }
};

struct Invocation {
  hipStream_t stream;
  int device;
  Guard guard;
  Invocation(int d, void* s)
      : stream(reinterpret_cast<hipStream_t>(s)),
        device(d),
        guard(getStreamFromExternal(stream, d)) {}
  T alloc(at::IntArrayRef shape, at::ScalarType type) const {
    return at::empty(shape,
                     at::TensorOptions().device(at::kCUDA, device).dtype(type));
  }
  T wrap(const void* ptr, at::IntArrayRef shape, at::ScalarType type) const {
    return at::from_blob(
        const_cast<void*>(ptr), shape,
        at::TensorOptions().device(at::kCUDA, device).dtype(type));
  }
  void linear(int m, int k, int n, void* q, const float* sx, const void* w,
              const float* sw, void* y) const {
    // One handle per thread and device. The engine owns the active HIP stream.
    thread_local std::map<int, Blas> handles;
    auto handle = handles[device].h;
    check(rocblas_set_stream(handle, stream));
    int one = 1, zero = 0;
    auto acc = alloc({m, n}, at::kInt);
    check(rocblas_gemm_ex(
        handle, rocblas_operation_transpose, rocblas_operation_none, n, m, k,
        &one, w, rocblas_datatype_i8_r, k, q, rocblas_datatype_i8_r, k, &zero,
        acc.data_ptr(), rocblas_datatype_i32_r, n, acc.data_ptr(),
        rocblas_datatype_i32_r, n, rocblas_datatype_i32_r,
        rocblas_gemm_algo_standard, 0, 0));
    hcu::dequantize(stream, m, n, acc.data_ptr<int>(), sx, sw, y);
  }
};
template <class F>
const char* execute(int device, void* stream, F run) {
  try {
    Invocation ctx(device, stream);
    run(ctx);
    auto status = hipGetLastError();
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    return nullptr;
  } catch (const std::exception& e) {
    static thread_local std::string error;
    error = e.what();
    return error.c_str();
  }
}
}  // namespace

extern "C" const char* infiniops_hcu_w8a8(int device, void* stream, int m,
                                          int k, int n, const void* x,
                                          const void* w, const void* scale,
                                          void* y) {
  return execute(device, stream, [&](const Invocation& ctx) {
    TORCH_CHECK(m > 0 && m <= 65535 && k > 0 && k % 4 == 0 && n > 0 && x && w &&
                    scale && y,
                "Invalid W8A8 inputs");
    auto q = ctx.alloc({m, k}, at::kChar), s = ctx.alloc({m}, at::kFloat);
    hcu::quantize(ctx.stream, m, k, x, q.data_ptr(), s.data_ptr<float>());
    ctx.linear(m, k, n, q.data_ptr(), s.data_ptr<float>(), w,
               static_cast<const float*>(scale), y);
  });
}

extern "C" const char* infiniops_hcu_w4a8_moe(
    int device, void* stream, int m, int h, int i, int k, int e, int first,
    int expected, float limit, const void* x, const void* ids, const void* prob,
    const void* w13, const void* s13, const void* w2, const void* s2,
    const void* shared, const void* shared_scales, void* y) {
  return execute(device, stream, [&](const Invocation& ctx) {
    TORCH_CHECK(m > 0 && m <= 65535 && k > 0 && e > 0 && first >= 0 &&
                    expected > 0 && h > 0 && i > 0 && h % 128 == 0 &&
                    i % 128 == 0 && limit > 0 && x && ids && prob && w13 &&
                    s13 && w2 && s2 && y && bool(shared) == bool(shared_scales),
                "Invalid W4A8 inputs");
    // Top-k indices are unique within each token. One expert can receive all
    // tokens, even if expected is much smaller. Never truncate a hot expert.
    int cap = (m + 255) / 256 * 256;
    auto q = ctx.alloc({m, h}, at::kChar), sx = ctx.alloc({m}, at::kFloat);
    hcu::quantize(ctx.stream, m, h, x, q.data_ptr(), sx.data_ptr<float>());
    auto counts = ctx.alloc({e}, at::kInt).zero_(),
         slots = ctx.alloc({m, k}, at::kInt);
    auto qx = ctx.alloc({e, cap, h}, at::kChar),
         qs = ctx.alloc({e, cap, 1}, at::kFloat);
    hcu::dispatch(ctx.stream, m, h, k, e, first, cap,
                  static_cast<const int*>(ids), q.data_ptr(),
                  sx.data_ptr<float>(), counts.data_ptr<int>(),
                  slots.data_ptr<int>(), qx.data_ptr(), qs.data_ptr<float>());
    auto gemm = [&](const T& a, const T& scale, const void* w, const void* s,
                    int n) {
      auto out = ctx.alloc({e, cap, n}, at::kBFloat16);
      auto b = ctx.wrap(w, {e, n / 32, a.size(2) * 16}, at::kChar);
      auto sw = ctx.wrap(s, {e, n, 1}, at::kFloat);
      // DTK 26.04 masked HIPC modes for small and large row counts.
      int mode = expected <= 16    ? 1161
                 : expected <= 32  ? 1322
                 : expected <= 128 ? 1642
                                   : 1644;
      deepgemm::m_grouped_marlin_w4a8_gemm_nt_masked_hipc(
          a, b, out, scale, sw, counts, expected, mode, 0);
      return out;
    };
    auto gate = gemm(qx, qs, w13, s13, 2 * i);
    auto qa = ctx.alloc({e, cap, i}, at::kChar),
         sa = ctx.alloc({e, cap, 1}, at::kFloat);
    at::native::fuse_silu_mul_clamp_quant_ep(gate, qa, sa, limit, counts,
                                             expected, false, std::nullopt);
    auto down = gemm(qa, sa, w2, s2, h);
    T shared_out;
    if (shared) {
      auto gu = ctx.alloc({m, 2 * i}, at::kBFloat16);
      auto sc = static_cast<const float*>(shared_scales);
      ctx.linear(m, h, 2 * i, q.data_ptr(), sx.data_ptr<float>(), shared, sc,
                 gu.data_ptr());
      auto aq = ctx.alloc({m, i}, at::kChar),
           as = ctx.alloc({m, 1}, at::kFloat);
      at::native::fuse_silu_mul_clamp_quant(gu, aq, as, limit, false,
                                            std::nullopt, std::nullopt, -1);
      shared_out = ctx.alloc({m, h}, at::kBFloat16);
      ctx.linear(m, i, h, aq.data_ptr(), as.data_ptr<float>(),
                 static_cast<const int8_t*>(shared) + 2LL * h * i, sc + 2 * i,
                 shared_out.data_ptr());
    }
    hcu::combine(ctx.stream, m, h, k, static_cast<const float*>(prob),
                 slots.data_ptr<int>(), down.data_ptr(),
                 shared ? shared_out.data_ptr() : nullptr,
                 static_cast<float*>(y));
  });
}
