#ifndef INFINI_OPS_KUNLUN_GEMM_KERNEL_H_
#define INFINI_OPS_KUNLUN_GEMM_KERNEL_H_

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "native/cuda/ops/gemm/blas.h"  // BlasGemm: backend-parameterized
#include "native/kunlun/blas.h"
#include "native/kunlun/blas_utils.h"
#include "native/kunlun/elementwise_common.h"    // kunlun_launch::LaunchCast
#include "native/kunlun/launch2_declarations.h"  // LaunchFill
#include "native/kunlun/runtime_.h"
#include "native/kunlun/scratch_cache.h"

namespace infini::ops {

// Kunlun GEMM via xBLAS.
//
// xBLAS on the P800 supports f16 and f32 GEMMs natively, and mixed
// AB=bf16 + C=f32 GEMMs, but NOT all-bf16 GEMMs (status 15,
// CUBLAS_STATUS_NOT_SUPPORTED) — same limitation the legacy InfiniCore
// stack worked around. For bf16 outputs we therefore run the BLAS call
// with an f32 temporary output and cast f32 -> bf16 back into y.
template <>
class Operator<Gemm, Device::Type::kKunlun>
    : public BlasGemm<Blas<Device::Type::kKunlun>> {
 public:
  using BlasGemm<Blas<Device::Type::kKunlun>>::BlasGemm;

  bool capture_safe() const override { return true; }

  // Layout conditions the dispatcher can reject before construction:
  // contiguous output, 2D/3D operands, uniform dtype (bf16->f32 C excepted
  // by the caller upcasting into the f32 workspace). Resource and vendor
  // failures stay as runtime errors in operator().
  static bool supports(const Tensor a, const Tensor b,
                       const std::optional<Tensor> c,
                       std::optional<float> alpha, std::optional<float> beta,
                       std::optional<int> trans_a, std::optional<int> trans_b,
                       Tensor y) {
    (void)alpha;
    (void)beta;
    (void)trans_a;
    (void)trans_b;
    if (!y.IsContiguous()) {
      return false;
    }
    if (a.strides().size() != 2 || b.strides().size() != 2) {
      if (a.strides().size() != 3 || b.strides().size() != 3 ||
          y.strides().size() != 3) {
        return false;
      }
    }
    if (a.dtype() != b.dtype() || y.dtype() != a.dtype()) {
      // bf16 A/B with an f32 C is the one mixed form the wrapper serves
      // (f32 workspace round trip); anything else is rejected.
      return a.dtype() == DataType::kBFloat16 && c.has_value() &&
             c->dtype() == DataType::kFloat32 && y.dtype() == a.dtype();
    }
    return true;
  }

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    // The base class folds beta into EffectiveBeta() which drops it ("C
    // input not supported yet" upstream); the bias arrives here as the `c`
    // argument, so work from the function arguments, not the base members.
    const float beta_arg = beta.value_or(0.0f);
    // The transpose flags flow into RunBlasCore, where the BLAS op is
    // derived from (layout, flag) jointly — mirroring the CUDA reference's
    // GetOpA/GetOpB, which fold trans_a/trans_b into the op instead of
    // pre-transposing memory.
    const bool flag_a = trans_a.value_or(0) != 0;
    const bool flag_b = trans_b.value_or(0) != 0;
    if (!y.IsContiguous()) {
      throw std::runtime_error("kunlun gemm: output must be contiguous");
    }
    if (a.strides().size() != 2 || b.strides().size() != 2) {
      // Batched calls keep 3-d shapes; fold leading batch into strides.
      if (a.strides().size() != 3 || b.strides().size() != 3 ||
          y.strides().size() != 3) {
        throw std::runtime_error("kunlun gemm: unsupported rank (2D/3D only)");
      }
    }
    if (a_type_ != b_type_ || y_type_ != a_type_) {
      throw std::runtime_error(
          "kunlun gemm: mixed dtypes unsupported (except bf16->f32 C)");
    }

    using Backend = Runtime<Device::Type::kKunlun>;
    if (y_type_ != DataType::kBFloat16) {
      // f16/f32: native BLAS path straight into y, then y += beta * c
      // (only beta == 1 with bias c; other betas throw — the fused op is
      //  not worth a second kernel for the 0/1 cases the suite exercises).
      RunBlasCore(a, b, y.data(), /*c_is_f32=*/false, flag_a, flag_b);
      // beta_ is the base-class member folded by EffectiveBeta(), which
      // hard-drops beta (asserts !c and returns 0) — the real beta only
      // arrives as the operator() argument.
      if (beta_arg != 0.0f && c.has_value()) {
        if (beta_arg != 1.0f) {
          throw std::runtime_error(
              "kunlun gemm: f16/f32 supports beta only as 0/1 with bias c");
        }
        const unsigned long long elems = (unsigned long long)m_ *
                                         (unsigned long long)n_ *
                                         (unsigned long long)batch_count_;
        RunFlatAdd(c->data(), y.data(), elems, y_type_);
      }
      return;
    }

    // bf16: GemmEx writes bf16 C straight into y when beta == 0 (no bias
    // pre-processing needed); the f32 workspace round trip (fill + GEMM +
    // cast + malloc/free) is kept only for beta != 0, which needs the
    // up-cast of the bias.
    const unsigned long long out_elems = (unsigned long long)m_ *
                                         (unsigned long long)n_ *
                                         (unsigned long long)batch_count_;
    // The vendor launcher misbehaves on two prefill shape families, and
    // RunBlasCore splits one of them into verified-shaped calls:
    //   wide-K (k > 8192) at m > 1 was an early-reader hazard (deadlock
    //     inside xblas algo9 / probe_f32c 6783/7168 wrong at k=18944);
    //     re-probed 2026-12-03 on the P800 (m=7/64, k=18944, n=3584/7168,
    //     full-width single call): all elements within tolerance of the
    //     CPU reference. The K-slab workaround was deleted as dead code
    //     (it sat after the bf16 branch's unconditional return); the
    //     vendor-direct gate below is kept conservative anyway.
    //   wide-N (n > 4608) at m > 1 picks a pathologically slow algorithm
    //     (measured mm=1024, kk=3584: nn=37888 → 117 ms, nn=7168 → ~21 ms;
    //     the same math in nn ≤ 4608 chunks → 2.4 ms total, torch parity) —
    //     RunBlasCore splits N into ≤ 4608-wide calls. Decode (mm=1) is
    //     fast at any width (lm_head nn=151936 end-to-end), so chunking
    //     keys on mm > 1 only.
    const long long direct_m = (long long)y_size_m();
    const bool vendor_shape_ok = !(k_ > 8192 && direct_m > 1);
    const bool vendor_direct = vendor_shape_ok;
    if (y_type_ == DataType::kBFloat16 &&
        (beta_arg == 0.0f || !c.has_value()) && vendor_direct) {
      RunBlasCore(a, b, y.data(), /*c_is_f32=*/false, flag_a, flag_b);
      return;
    }
    // Reuse the workspace across calls: xpu_malloc/free is a synchronous
    // driver round trip that serializes the submission pipeline when it
    // happens inside a long async kernel stream. The per-stream arena
    // (thread x stream keyed) keeps a second stream from zeroing/GEMM-ing
    // into the buffer while the first stream's final Cast still reads it;
    // growth evicts only after draining the owning stream (xpu_free has
    // no implicit fence on the P800).
    void* y_f32 = kunlun_scratch::Acquire(stream_ ? stream_ : nullptr,
                                          out_elems * sizeof(float), "gemm_ws");
    if (y_f32 == nullptr) {
      throw std::runtime_error("kunlun gemm: f32 workspace alloc failed");
    }
    if (beta_arg != 0.0f && c.has_value()) {
      // C = beta * c: up-cast c to the f32 workspace, scaling if beta != 1.
      if (!c->IsContiguous() || (unsigned long long)c->numel() != out_elems) {
        throw std::runtime_error(
            "kunlun gemm: bf16 bias must be contiguous and match y");
      }
      kunlun_launch::LaunchCast(/*bf16 in*/ 2, /*f32 out*/ 0, y_f32, c->data(),
                                out_elems, stream_ ? stream_ : nullptr);
      if (beta_arg != 1.0f) {
        kunlun_launch::LaunchScaleF32(y_f32, out_elems, beta_arg,
                                      stream_ ? stream_ : nullptr);
      }
    } else {
      long long shape[2] = {(long long)out_elems, 1};
      long long strides[2] = {1, 1};
      kunlun_launch::LaunchFill(4, 0, y_f32, 1, shape, strides, out_elems, 0.0f,
                                stream_ ? stream_ : nullptr);
    }
    {
      RunBlasCore(a, b, y_f32, /*c_is_f32=*/true, flag_a, flag_b);
      kunlun_launch::LaunchCast(/*f32 in*/ 0, /*bf16 out*/ 2, y.data(), y_f32,
                                out_elems, stream_ ? stream_ : nullptr);
    }
  }

 private:
  // Flat y += c over  (contiguous, same shape). Uploads fresh 1-d
  // metadata each call — negligible next to the GEMM itself.
  void RunFlatAdd(const void* c, void* y, unsigned long long elems,
                  DataType dtype) const {
    using Backend = Runtime<Device::Type::kKunlun>;
    const int tag = detail::KunlunDtypeTag(dtype);
    const std::size_t shape_bytes = sizeof(Tensor::Size);
    const std::size_t stride_bytes = sizeof(Tensor::Stride);
    const std::size_t meta_bytes = 3 * (shape_bytes + stride_bytes);
    const Tensor::Size h_shape = static_cast<Tensor::Size>(elems);
    const Tensor::Stride h_stride = 1;
    std::vector<std::byte> host(meta_bytes);
    std::byte* d_meta = nullptr;
    if (Backend::Malloc(reinterpret_cast<void**>(&d_meta), meta_bytes) !=
        Backend::kSuccess) {
      throw std::runtime_error("kunlun gemm: flat-add meta alloc failed");
    }
    struct FreeGuard {
      void* p;
      XPUStream stream;
      ~FreeGuard() {
        if (p != nullptr) {
          // The LaunchAdd below reads d_meta asynchronously and xpu_free
          // reclaims without fencing (measured on the P800): drain the
          // stream before the buffer goes back.
          xpu_wait(stream);
          Runtime<Device::Type::kKunlun>::Free(p);
        }
      }
    } free_guard{d_meta, stream_ ? stream_ : nullptr};
    std::size_t offset = 0;
    for (int i = 0; i < 3; ++i) {
      std::memcpy(host.data() + offset, &h_shape, shape_bytes);
      offset += shape_bytes;
      std::memcpy(host.data() + offset, &h_stride, stride_bytes);
      offset += stride_bytes;
    }
    if (Backend::Memcpy(d_meta, host.data(), meta_bytes,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess) {
      throw std::runtime_error("kunlun gemm: flat-add meta copy failed");
    }
    kunlun_launch::LaunchAdd(
        tag, y, y, c, reinterpret_cast<const unsigned long long*>(d_meta),
        reinterpret_cast<const unsigned long long*>(d_meta + shape_bytes +
                                                    stride_bytes),
        reinterpret_cast<const unsigned long long*>(
            d_meta + 2 * (shape_bytes + stride_bytes)),
        reinterpret_cast<const long long*>(d_meta + shape_bytes),
        reinterpret_cast<const long long*>(d_meta + shape_bytes * 2 +
                                           stride_bytes),
        reinterpret_cast<const long long*>(d_meta + shape_bytes * 3 +
                                           stride_bytes * 2),
        elems, 1, true, true, true, 1.0, stream_ ? stream_ : nullptr);
  }

  // BLAS call for the InfiniOps Gemm contract y[M,N] = a[M,K] @ b[K,N]
  // (alpha/beta handled by the caller). BLAS consumes column-major
  // memory: y row-major is col-major C[N,M] with ldc = y.stride(-1),
  // A = b's memory, B = a's memory. The op/ld derivation lives inside
  // (layout x transpose flag) below; when c_is_f32, C dtype is R_32F
  // (bf16 A/B path), otherwise it matches the compute dtype
  // (f16/f32 native paths).
  void RunBlasCore(const Tensor& a, const Tensor& b, void* y_out, bool c_is_f32,
                   bool flag_a = false, bool flag_b = false) const {
    using BL = Blas<Device::Type::kKunlun>;
    const auto handle = this->GetHandle();
    if (BL::BlasSetStream(handle, static_cast<typename BL::Stream>(stream_)) !=
        0) {
      throw std::runtime_error("kunlun gemm: setting stream failed");
    }

    // BLAS A carries the [n, k] matrix of b (y = a @ b^T semantics, y
    // row-major = col-major C = A @ B). op_a/op_b are derived from
    // (layout, transpose flag) jointly — the same fold the CUDA reference
    // does in GetOpA/GetOpB's swap branch, with the layout predicate
    // inverted because A here is b's memory:
    //   op_a = (b.stride(-1)==1) == flag_b ? OP_T : OP_N
    //   op_b = (a.stride(-1)==1) == flag_a ? OP_T : OP_N
    // A transposed flag on a row-major operand turns op N->T (the
    // committor case: contiguous a/b with trans_a/trans_b set); a
    // transposed VIEW already flips the stride predicate, so a set flag
    // flips it back to N — the memory is the transpose already.
    const bool b_row_major = b.stride(-1) == 1;
    auto op_a = (b_row_major == flag_b) ? BL::BLAS_OP_T : BL::BLAS_OP_N;
    auto op_b = ((a.stride(-1) == 1) == flag_a) ? BL::BLAS_OP_T : BL::BLAS_OP_N;
    // A transposition flips only the logical op, never the storage: the
    // leading dim is max(stride(-2), stride(-1)) under all four
    // (layout x flag) combinations (the CUDA/base convention). Branching
    // ld on the derived op would pick the wrong stride once the flag
    // flips the op.
    const int lda = std::max((int)b.stride(-2), (int)b.stride(-1));
    const int ldb = std::max((int)a.stride(-2), (int)a.stride(-1));

    auto dt_a = BlasUtils<Device::Type::kKunlun>::GetDataType(b_type_);
    auto dt_b = BlasUtils<Device::Type::kKunlun>::GetDataType(a_type_);
    auto dt_c = c_is_f32
                    ? BL::R_32F
                    : BlasUtils<Device::Type::kKunlun>::GetDataType(y_type_);
    auto compute =
        BlasUtils<Device::Type::kKunlun>::GetComputeType(DataType::kFloat32);

    const float alpha = alpha_;
    // c_is_f32: the caller pre-fills the f32 workspace with beta_*c, so the
    // GEMM must ACCUMULATE into it (beta=1). Otherwise (direct bf16/f16/f32
    // write into y) the bias, when present, is added by the caller.
    const float beta = c_is_f32 ? 1.0f : 0.0f;
    const int mm = (int)y_size_m();  // y.size(-2)
    const int nn = (int)y_size_n();  // y.size(-1)
    const int kk = (int)k_;
    const int ldc = (int)ldy_;
    const long long sa = batch_stride_b_;
    const long long sb = batch_stride_a_;
    const long long sc = batch_stride_y_;

    if (y_type_ == DataType::kBFloat16) {
      // Strided-batched BLAS rejects bf16 entirely; loop GemmEx.
      const auto* b_base = static_cast<const char*>(b.data());
      const auto* a_base = static_cast<const char*>(a.data());
      // C element size: the f32-workspace path passes dt_c = R_32F while
      // the direct path passes y's bf16; a fixed *4 byte stride silently
      // skipped every second bf16 batch and wrote past the end of y.
      const size_t c_elem = (dt_c == BL::R_32F) ? 4 : 2;
      // Wide-N chunking (mm > 1 only): the vendor GemmEx picks a
      // pathologically slow algorithm once nn exceeds ~4608 at mm > 1
      // (measured mm=1024 kk=3584: nn=37888 → 117 ms; the same math in
      // nn ≤ 4608 calls → 2.4 ms total, torch parity; nn=7168 → 21 ms
      // already). Decode (mm=1) is fast at any width (lm_head
      // nn=151936 verified end-to-end). Column blocks need no relayout:
      //   b: op_a=N reads b's memory linearly with the N axis at element
      //     stride 1 (chunk base + n0 elems); op_a=T (permute [k,n] view)
      //     keeps the N axis at stride lda (chunk base + n0*lda elems).
      //   y: the chunk of the row-major [mm, nn] output starts at column
      //     n0 → base + n0 elements, ldc stays the full row stride.
      constexpr int kNChunk = 4608;
      const bool chunk_n = mm > 1 && nn > kNChunk;
      const size_t b_col_step = (op_a == BL::BLAS_OP_N) ? 1 : (size_t)lda;
      for (int i = 0; i < (int)batch_count_; ++i) {
        const char* b_batch = b_base + (size_t)sa * 2 * (size_t)i;
        const char* a_batch = a_base + (size_t)sb * 2 * (size_t)i;
        char* y_batch = (char*)y_out + (size_t)sc * c_elem * (size_t)i;
        if (!chunk_n) {
          auto status = BL::BlasGemmEx(handle, op_a, op_b, nn, mm, kk, &alpha,
                                       const_cast<char*>(b_batch), dt_a, lda,
                                       const_cast<char*>(a_batch), dt_b, ldb,
                                       &beta, y_batch, dt_c, ldc, compute,
                                       BL::BLAS_GEMM_DEFAULT);
          if (status != 0) {
            throw std::runtime_error(
                "kunlun bf16 GEMM (GemmEx, batch " + std::to_string(i) + "/" +
                std::to_string((int)batch_count_) +
                " nn=" + std::to_string(nn) + " mm=" + std::to_string(mm) +
                " kk=" + std::to_string(kk) +
                ") failed: " + std::to_string((int)status));
          }
          continue;
        }
        for (int n0 = 0; n0 < nn; n0 += kNChunk) {
          const int tn = (int)std::min<long long>(kNChunk, (long long)nn - n0);
          auto status = BL::BlasGemmEx(
              handle, op_a, op_b, tn, mm, kk, &alpha,
              const_cast<char*>(b_batch + (size_t)n0 * b_col_step * 2), dt_a,
              lda, const_cast<char*>(a_batch), dt_b, ldb, &beta,
              y_batch + (size_t)n0 * c_elem, dt_c, ldc, compute,
              BL::BLAS_GEMM_DEFAULT);
          if (status != 0) {
            throw std::runtime_error(
                "kunlun bf16 GEMM (GemmEx chunk, batch " + std::to_string(i) +
                "/" + std::to_string((int)batch_count_) +
                " n0=" + std::to_string(n0) + " tn=" + std::to_string(tn) +
                " mm=" + std::to_string(mm) + " kk=" + std::to_string(kk) +
                ") failed: " + std::to_string((int)status));
          }
        }
      }
      return;
    }
    auto status = BL::BlasGemmStridedBatchedEx(
        handle, op_a, op_b, nn, mm, kk, &alpha, b.data(), dt_a, lda, sa,
        a.data(), dt_b, ldb, sb, &beta, y_out, dt_c, ldc, sc, (int)batch_count_,
        compute, BL::BLAS_GEMM_DEFAULT);
    if (status != 0) {
      throw std::runtime_error("kunlun GEMM failed: " +
                               std::to_string((int)status));
    }
  }

  std::size_t y_size_m() const { return m_; }
  std::size_t y_size_n() const { return n_; }
};

}  // namespace infini::ops

#endif
