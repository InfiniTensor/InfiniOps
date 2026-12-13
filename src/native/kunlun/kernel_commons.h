#ifndef INFINI_OPS_KUNLUN_KERNEL_COMMONS_H_
#define INFINI_OPS_KUNLUN_KERNEL_COMMONS_H_

// Kunlun XPU shared device layer: dtype tags, bit converters, storage traits,
// float-domain elementwise functors, generic elementwise kernels, the tag
// dispatchers, and by-value shape metadata. Header-only: every
// `ops/<op>/kernel.xpu` translation unit includes it, and the XTDK clang++
// instantiates the templates it uses (the same include model as the CUDA
// backend's `kernel.cuh` files).
//
// Conventions:
//   - fp16/bf16 flow as `unsigned short` payloads; compute happens in float
//     through the DtTraits bit-conversion traits.
//   - Launch syntax: <<<clusters, cores_per_cluster, stream>>>.
//   - XTDK device code has a 32-bit size_t; metadata crossing into device
//     code is carried explicitly (int by value, long long for strides).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

// clang-format off
#include <xpu/runtime.h>
#include <xpu/kernel/xtdk.h>
#include <xpu/kernel/xtdk_atomic_sm_xpu3.h>
#include <xpu/kernel/xtdk_bf16.h>
#include <xpu/kernel/xtdk_fp16.h>
#include <xpu/kernel/xtdk_math.h>
#include <xpu/kernel/xtdk_simd.h>
#include <xpu/kernel/xtdk_trigonometric.h>
// clang-format on

#include "native/kunlun/launch2_declarations.h"

namespace infini::ops {
namespace {

constexpr int kTagF32 = 0;
constexpr int kTagF16 = 1;
constexpr int kTagBF16 = 2;
constexpr int kTagI32 = 3;
constexpr int kTagI64 = 4;
constexpr int kTagI16 = 5;

// Host-side bit converters (bit-exact round-to-nearest-even; used by the
// binary launchers for alpha and by LaunchFill). Mirrors the kl2 ones.
inline unsigned short FloatToF16BitsHost(float f) {
  unsigned int bits;
  std::memcpy(&bits, &f, 4);
  const unsigned int sign = (bits >> 16) & 0x8000;
  int exponent = (int)((bits >> 23) & 0xFF) - 127;
  unsigned int mantissa = bits & 0x7FFFFF;
  if (exponent >= 16) {
    return (unsigned short)(sign | 0x7C00 |
                            ((exponent == 128 && mantissa) ? 0x200 : 0));
  }
  if (exponent >= -14) {
    unsigned int m = mantissa + 0x1000;
    if (m & 0x800000) {
      m >>= 1;
      ++exponent;
      if (exponent >= 16) return (unsigned short)(sign | 0x7C00);
    }
    return (unsigned short)(sign | ((exponent + 15) << 10) | (m >> 13));
  }
  if (exponent >= -25) {
    unsigned int m = (mantissa | 0x800000) >> (-14 - exponent);
    m = (m + 0xFFF) >> 13;
    return (unsigned short)(sign | (m < 0x400 ? m : 0x3FF));
  }
  return (unsigned short)sign;
}

inline unsigned short FloatToBF16BitsHost(float f) {
  unsigned int bits;
  std::memcpy(&bits, &f, 4);
  return (unsigned short)((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

// ---------------------------------------------------------------------------
// dtype views: fp16/bf16 as raw 16-bit payloads.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float F16ToFloat(unsigned short bits) {
  __half_raw hr;
  hr.x = bits;
  return __half2float(__half(hr));
}

__device__ __forceinline__ unsigned short FloatToF16Bits(float f) {
  __half h = __float2half(f);
  __half_raw hr = static_cast<__half_raw>(h);
  return hr.x;
}

__device__ __forceinline__ float BF16ToFloat(unsigned short bits) {
  __xpu_bfloat16_raw br;
  br.x = bits;
  return static_cast<float>(__xpu_bfloat16(br));
}

__device__ __forceinline__ unsigned short FloatToBF16Bits(float f) {
  __xpu_bfloat16 h = __float2bfloat16(f);
  __xpu_bfloat16_raw br = static_cast<__xpu_bfloat16_raw>(h);
  return br.x;
}
// ---------------------------------------------------------------------------
// Elementwise op functors over the three compute types:
//   float          (kTagF32)
//   F16View<T>     (kTagF16)  -- 16-bit payload wrapper
//   BF16View<T>    (kTagBF16)
// ---------------------------------------------------------------------------

template <int kTag>
struct DtTraits;

template <>
struct DtTraits<kTagF32> {
  using Storage = float;
  static __device__ __forceinline__ float ToFloat(Storage v) { return v; }
  static __device__ __forceinline__ Storage FromFloat(float f) { return f; }
};

template <>
struct DtTraits<kTagF16> {
  using Storage = unsigned short;
  static __device__ __forceinline__ float ToFloat(Storage v) {
    return F16ToFloat(v);
  }
  static __device__ __forceinline__ Storage FromFloat(float f) {
    return FloatToF16Bits(f);
  }
};

template <>
struct DtTraits<kTagBF16> {
  using Storage = unsigned short;
  static __device__ __forceinline__ float ToFloat(Storage v) {
    return BF16ToFloat(v);
  }
  static __device__ __forceinline__ Storage FromFloat(float f) {
    return FloatToBF16Bits(f);
  }
};

// Integer payloads pass through unchanged; ToFloat/FromFloat are unused for
// the pure pass-through ops (Add) but must exist for the templates.
template <>
struct DtTraits<kTagI16> {
  using Storage = short;
  static __device__ __forceinline__ float ToFloat(Storage v) {
    return static_cast<float>(v);
  }
  static __device__ __forceinline__ Storage FromFloat(float f) {
    return static_cast<short>(f);
  }
};

template <>
struct DtTraits<kTagI32> {
  using Storage = int;
  static __device__ __forceinline__ float ToFloat(Storage v) {
    return static_cast<float>(v);
  }
  static __device__ __forceinline__ Storage FromFloat(float f) {
    return static_cast<int>(f);
  }
};

template <>
struct DtTraits<kTagI64> {
  using Storage = long long;
  static __device__ __forceinline__ float ToFloat(Storage v) {
    return static_cast<float>(v);
  }
  static __device__ __forceinline__ Storage FromFloat(float f) {
    return static_cast<long long>(f);
  }
};

template <template <typename> class F, int kTag>
__device__ __forceinline__ typename DtTraits<kTag>::Storage ApplyBinary(
    typename DtTraits<kTag>::Storage a, typename DtTraits<kTag>::Storage b) {
  return DtTraits<kTag>::FromFloat(
      F<float>{}(DtTraits<kTag>::ToFloat(a), DtTraits<kTag>::ToFloat(b)));
}

// Alpha-scaled variant: a + alpha * b semantics via an extra scale on b.
template <template <typename> class F, int kTag>
__device__ __forceinline__ typename DtTraits<kTag>::Storage ApplyBinary(
    typename DtTraits<kTag>::Storage a, typename DtTraits<kTag>::Storage b,
    float alpha) {
  return DtTraits<kTag>::FromFloat(F<float>{}(
      DtTraits<kTag>::ToFloat(a), alpha * DtTraits<kTag>::ToFloat(b)));
}

// Per-element unary transforms expressed in float.
template <template <typename> class F, int kTag, typename... Args>
__device__ __forceinline__ typename DtTraits<kTag>::Storage ApplyUnary(
    typename DtTraits<kTag>::Storage x, Args... args) {
  return DtTraits<kTag>::FromFloat(
      F<float>{}(DtTraits<kTag>::ToFloat(x), args...));
}

// Float-domain elementwise ops.
template <typename T>
struct SigmoidF {
  __device__ T operator()(T x) const {
    return static_cast<T>(1.0f / (1.0f + exp(-static_cast<float>(x))));
  }
};

template <typename T>
struct ReluF {
  __device__ T operator()(T x) const {
    // NaN must pass through (IEEE semantics, torch.relu(nan) == nan).
    // XTDK may not honor (x != x) reliably, so test the bit pattern:
    // NaN has exponent all-ones AND nonzero mantissa.
    unsigned int bits = __builtin_bit_cast(unsigned int, x);
    const unsigned int isNaN =
        ((bits & 0x7f800000u) == 0x7f800000u) && ((bits & 0x007fffffu) != 0u);
    if (isNaN) return x;
    // Return x as-is for >= 0 so that signed zeros keep their sign
    // (torch.relu(-0.0) == -0.0, and the suite asserts signbit equality).
    return (x < T(0)) ? T(0) : x;
  }
};

// XTDK exposes no device-side erf; approximate it with the Abramowitz &
// Stegun 7.1.26 rational polynomial (abs error < 1.5e-7 in erf, accumulated
// in double so the GELU result stays far below the 1e-6 test tolerance).
__device__ __forceinline__ float KlErf(float x) {
  const double t = 1.0 / (1.0 + 0.3275911 * (x < 0 ? -x : x));
  const double y =
      1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t -
              0.284496736) *
                 t +
             0.254829592) *
                t * exp(-(double)x * (double)x);
  return (float)(x < 0 ? -y : y);
}

template <typename T>
struct GeluF {
  __device__ T operator()(T x) const {
    const float f = static_cast<float>(x);
    const float cdf = 0.5f * (1.0f + KlErf(f * 0.7071067811865475f));
    return static_cast<T>(f * cdf);
  }
};

template <typename T>
struct GeluTanhF {
  __device__ T operator()(T x) const {
    const float f = static_cast<float>(x);
    const float cdf =
        0.5f * (1.0f + static_cast<float>(tanh(0.7978845608028654 *
                                               (f + 0.044715 * f * f * f))));
    return static_cast<T>(f * cdf);
  }
};

template <typename T>
struct SiluF {
  __device__ T operator()(T x) const {
    const float f = static_cast<float>(x);
    return static_cast<T>(f / (1.0f + static_cast<float>(exp(-f))));
  }
};

template <typename T>
struct AddF {
  __device__ T operator()(T a, T b) const { return a + b; }
};

template <typename T>
struct SubF {
  __device__ T operator()(T a, T b) const { return a - b; }
};

template <typename T>
struct MulF {
  __device__ T operator()(T a, T b) const { return a * b; }
};

constexpr unsigned int kClusters = 64;
constexpr unsigned int kCores = 64;

// Batch-2 kernels address the storage traits through the shorter `Dt` name.
template <int kTag>
using Dt = DtTraits<kTag>;

// Host-side bit converters (mirror the device ones; used by LaunchFill2).
// 32-bit shape/stride metadata, passed to kernels by value. Strides are
// element strides; offsets accumulate in unsigned long long.
struct ShapeMeta {
  int ndim;
  int rows;  // last-two-dims row count for triangular ops
  unsigned long long total;
  int shape[8];
  int strides[8];
  int out_strides[8];
};

__device__ __forceinline__ unsigned long long FlatToOffset(
    unsigned long long flat, int ndim, const int* shape, const int* strides) {
  unsigned long long off = 0;
  for (int i = ndim; i-- > 0;) {
    off +=
        (flat % (unsigned long long)shape[i]) * (unsigned long long)strides[i];
    flat /= (unsigned long long)shape[i];
  }
  return off;
}

template <typename T>
__global__ void CopyKernel(T* out, const T* in, ShapeMeta meta) {
  const unsigned long long tid =
      (unsigned long long)cluster_id() * kCores + core_id();
  const unsigned long long nth = (unsigned long long)cluster_num() * kCores;
  for (unsigned long long i = tid; i < meta.total; i += nth) {
    unsigned long long in_off =
        FlatToOffset(i, meta.ndim, meta.shape, meta.strides);
    unsigned long long out_off =
        FlatToOffset(i, meta.ndim, meta.shape, meta.out_strides);
    out[out_off] = in[in_off];
  }
}

// Host-side builder for the by-value metadata struct (per-op launchers).
inline ShapeMeta MakeMeta(int ndim, const long long* shape,
                          const long long* strides,
                          const long long* out_strides,
                          unsigned long long total, int rows) {
  ShapeMeta meta;
  meta.ndim = ndim;
  meta.rows = rows;
  meta.total = total;
  for (int i = 0; i < ndim && i < 8; ++i) {
    meta.shape[i] = (int)shape[i];
    meta.strides[i] = (int)strides[i];
    meta.out_strides[i] = (int)out_strides[i];
  }
  return meta;
}

// ---------------------------------------------------------------------------
// Kernels. XPU infers plain pointer params as address-space-1 pointers;
// 16-bit payloads and floats copy fine between AS1 and generic via plain
// assignment, so storage types stay builtin.
// ---------------------------------------------------------------------------
template <typename T, int kTag, template <typename> class Op>
__global__ void UnaryEWKernel(
    T* out, const T* input, const unsigned long long* out_shape,
    const unsigned long long* input_shape, const long long* out_strides,
    const long long* input_strides, unsigned long long output_size,
    unsigned long long ndim, bool out_contiguous, bool input_contiguous) {
  const std::size_t thread_id = cluster_id() * 64 + core_id();
  const std::size_t nthreads = cluster_num() * 64;

  for (std::size_t idx = thread_id; idx < output_size; idx += nthreads) {
    std::size_t out_idx = 0;
    std::size_t in_idx = 0;
    if (!out_contiguous) {
      std::size_t rem = idx;
      for (std::size_t i = ndim; i-- > 0;) {
        out_idx +=
            (rem % out_shape[i]) * static_cast<std::size_t>(out_strides[i]);
        rem /= out_shape[i];
      }
    } else {
      out_idx = idx;
    }
    if (!input_contiguous) {
      std::size_t rem = idx;
      for (std::size_t i = ndim; i-- > 0;) {
        in_idx +=
            (rem % input_shape[i]) * static_cast<std::size_t>(input_strides[i]);
        rem /= input_shape[i];
      }
    } else {
      in_idx = idx;
    }
    out[out_idx] = ApplyUnary<Op, kTag>(input[in_idx]);
  }
}

template <typename T, int kTag, template <typename> class Op>
__global__ void BinaryEWKernel(
    T* out, const T* a, const T* b, const unsigned long long* out_shape,
    const unsigned long long* a_shape, const unsigned long long* b_shape,
    const long long* out_strides, const long long* a_strides,
    const long long* b_strides, unsigned long long output_size,
    unsigned long long ndim, bool out_contiguous, bool a_contiguous,
    bool b_contiguous, float alpha) {
  const std::size_t thread_id = cluster_id() * 64 + core_id();
  const std::size_t nthreads = cluster_num() * 64;

  for (std::size_t idx = thread_id; idx < output_size; idx += nthreads) {
    std::size_t out_idx = out_contiguous ? idx : 0;
    std::size_t a_idx = a_contiguous ? idx : 0;
    std::size_t b_idx = b_contiguous ? idx : 0;
    if (!out_contiguous) {
      std::size_t rem = idx;
      for (std::size_t i = ndim; i-- > 0;) {
        out_idx +=
            (rem % out_shape[i]) * static_cast<std::size_t>(out_strides[i]);
        rem /= out_shape[i];
      }
    }
    if (!a_contiguous) {
      // a_strides are broadcast strides relative to the output layout, so
      // the decomposition divides by out_shape (never a_shape: broadcast
      // operands may have fewer dims than the output).
      std::size_t rem = idx;
      for (std::size_t i = ndim; i-- > 0;) {
        a_idx += (rem % out_shape[i]) * static_cast<std::size_t>(a_strides[i]);
        rem /= out_shape[i];
      }
    }
    if (!b_contiguous) {
      std::size_t rem = idx;
      for (std::size_t i = ndim; i-- > 0;) {
        b_idx += (rem % out_shape[i]) * static_cast<std::size_t>(b_strides[i]);
        rem /= out_shape[i];
      }
    }
    out[out_idx] = ApplyBinary<Op, kTag>(a[a_idx], b[b_idx], alpha);
  }
}

// Contiguous binary fast path: 4 bf16/f16 elems per 64-bit word. The generic
// BinaryEWKernel's scalar u16 loop runs at ~5x slower device rate for the same
// bytes (measured 39.6us vs 7.65us on a 3584-elem add, 8 clusters). Decode is
// dominated by contiguous [1, 3584] adds/muls, so route them here.
template <int kTag, template <typename> class Op>
__global__ void BinaryContigPackedKernel(unsigned long long* out,
                                         const unsigned long long* a,
                                         const unsigned long long* b,
                                         unsigned long long words,
                                         float alpha) {
  const unsigned long long tid =
      (unsigned long long)cluster_id() * 64 + core_id();
  const unsigned long long nth = (unsigned long long)cluster_num() * 64;
  for (unsigned long long w = tid; w < words; w += nth) {
    unsigned long long av = a[w];
    unsigned long long bv = b[w];
    unsigned long long rv = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const unsigned short ae = (unsigned short)((av >> (e * 16)) & 0xffffu);
      const unsigned short be = (unsigned short)((bv >> (e * 16)) & 0xffffu);
      const unsigned short re =
          (unsigned short)ApplyBinary<Op, kTag>(ae, be, alpha);
      rv |= (unsigned long long)re << (e * 16);
    }
    out[w] = rv;
  }
}

// f32 variant: 1 elem per word, direct.
template <template <typename> class Op>
__global__ void BinaryContigPackedKernelF32(float* out, const float* a,
                                            const float* b,
                                            unsigned long long elems,
                                            float alpha) {
  const unsigned long long tid =
      (unsigned long long)cluster_id() * 64 + core_id();
  const unsigned long long nth = (unsigned long long)cluster_num() * 64;
  for (unsigned long long i = tid; i < elems; i += nth) {
    out[i] = Op<float>{}(a[i], alpha * b[i]);
  }
}

template <typename T, int kTag>
__global__ void SiluAndMulKernel(T* out, const T* in, unsigned long long rows,
                                 unsigned long long cols,
                                 long long in_row_stride,
                                 long long out_row_stride, bool in_c,
                                 bool out_c) {
  const std::size_t thread_id = cluster_id() * 64 + core_id();
  const std::size_t nthreads = cluster_num() * 64;
  const std::size_t total = rows * cols;
  for (std::size_t idx = thread_id; idx < total; idx += nthreads) {
    const std::size_t row = idx / cols;
    const std::size_t col = idx % cols;
    // in row stride covers a full gate+up pair (2*cols logical elements)
    const std::size_t in_row_base =
        in_c ? row * cols * 2 : static_cast<std::size_t>(row * in_row_stride);
    const T g = in[in_row_base + col];
    const T u = in[in_row_base + cols + col];
    const std::size_t out_idx =
        out_c ? idx : static_cast<std::size_t>(row * out_row_stride) + col;
    out[out_idx] = ApplyBinary<MulF, kTag>(ApplyUnary<SiluF, kTag>(g), u);
  }
}

// Contiguous packed SiluAndMul: rows of [gate | up] with 4 bf16/f16 elems per
// 64-bit word. Scalar u16 loops run ~5x slower for the same bytes on XPU;
// the decode MLP shape [1, 18944] is contiguous, so route it here from the
// launcher. One thread handles one output word (4 elems).
template <int kTag>
__global__ void SiluAndMulPackedKernel(unsigned long long* out,
                                       const unsigned long long* in,
                                       unsigned long long rows,
                                       unsigned long long words) {
  const unsigned long long tid =
      (unsigned long long)cluster_id() * 64 + core_id();
  const unsigned long long nth = (unsigned long long)cluster_num() * 64;
  const unsigned long long in_row_words = words * 2;
  for (unsigned long long idx = tid; idx < rows * words; idx += nth) {
    const unsigned long long row = idx / words;
    const unsigned long long w = idx % words;
    const unsigned long long gw = in[row * in_row_words + w];
    const unsigned long long uw = in[row * in_row_words + words + w];
    unsigned long long rv = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const unsigned short ge = (unsigned short)((gw >> (e * 16)) & 0xffffu);
      const unsigned short ue = (unsigned short)((uw >> (e * 16)) & 0xffffu);
      const unsigned short re = (unsigned short)ApplyBinary<MulF, kTag>(
          ApplyUnary<SiluF, kTag>(ge), ue);
      rv |= (unsigned long long)re << (e * 16);
    }
    out[idx] = rv;
  }
}

// ---------------------------------------------------------------------------
// Host launchers.
// ---------------------------------------------------------------------------

template <template <typename> class Op>
void LaunchUnaryTag(int tag, void* out, const void* in,
                    const unsigned long long* out_shape,
                    const unsigned long long* in_shape,
                    const long long* out_strides, const long long* in_strides,
                    unsigned long long output_size, unsigned long long ndim,
                    bool out_c, bool in_c, void* stream) {
  auto* s = static_cast<XPUStream>(stream);
  if (tag == kTagF32) {
    UnaryEWKernel<float, kTagF32, Op><<<kClusters, kCores, s>>>(
        static_cast<float*>(out), static_cast<const float*>(in), out_shape,
        in_shape, out_strides, in_strides, output_size, ndim, out_c, in_c);
  } else if (tag == kTagF16) {
    UnaryEWKernel<unsigned short, kTagF16, Op><<<kClusters, kCores, s>>>(
        reinterpret_cast<unsigned short*>(out),
        reinterpret_cast<const unsigned short*>(in), out_shape, in_shape,
        out_strides, in_strides, output_size, ndim, out_c, in_c);
  } else if (tag == kTagBF16) {
    UnaryEWKernel<unsigned short, kTagBF16, Op><<<kClusters, kCores, s>>>(
        reinterpret_cast<unsigned short*>(out),
        reinterpret_cast<const unsigned short*>(in), out_shape, in_shape,
        out_strides, in_strides, output_size, ndim, out_c, in_c);
  } else if (tag == kTagI16) {
    UnaryEWKernel<short, kTagI16, Op><<<kClusters, kCores, s>>>(
        static_cast<short*>(out), static_cast<const short*>(in), out_shape,
        in_shape, out_strides, in_strides, output_size, ndim, out_c, in_c);
  } else if (tag == kTagI32) {
    UnaryEWKernel<int, kTagI32, Op><<<kClusters, kCores, s>>>(
        static_cast<int*>(out), static_cast<const int*>(in), out_shape,
        in_shape, out_strides, in_strides, output_size, ndim, out_c, in_c);
  } else if (tag == kTagI64) {
    UnaryEWKernel<long long, kTagI64, Op><<<kClusters, kCores, s>>>(
        static_cast<long long*>(out), static_cast<const long long*>(in),
        out_shape, in_shape, out_strides, in_strides, output_size, ndim, out_c,
        in_c);
  } else {
    // Unreachable: wrappers gate dtypes/paths before launching.
    return;
  }
}

template <template <typename> class Op>
void LaunchBinaryTag(int tag, void* out, const void* a, const void* b,
                     const unsigned long long* out_shape,
                     const unsigned long long* a_shape,
                     const unsigned long long* b_shape,
                     const long long* out_strides, const long long* a_strides,
                     const long long* b_strides, unsigned long long output_size,
                     unsigned long long ndim, bool out_c, bool a_c, bool b_c,
                     double alpha, void* stream) {
  auto* s = static_cast<XPUStream>(stream);
  // Contiguous fast path (decode hot shapes); strided/broadcast fall through
  // to the generic metadata-driven kernel below.
  if (out_c && a_c && b_c && output_size % 4 == 0) {
    const unsigned long long words = output_size / 4;
    if (tag == kTagBF16) {
      BinaryContigPackedKernel<kTagBF16, Op><<<kClusters, kCores, s>>>(
          reinterpret_cast<unsigned long long*>(out),
          reinterpret_cast<const unsigned long long*>(a),
          reinterpret_cast<const unsigned long long*>(b), words,
          static_cast<float>(alpha));
      return;
    }
    if (tag == kTagF16) {
      BinaryContigPackedKernel<kTagF16, Op><<<kClusters, kCores, s>>>(
          reinterpret_cast<unsigned long long*>(out),
          reinterpret_cast<const unsigned long long*>(a),
          reinterpret_cast<const unsigned long long*>(b), words,
          static_cast<float>(alpha));
      return;
    }
    if (tag == kTagF32) {
      BinaryContigPackedKernelF32<Op><<<kClusters, kCores, s>>>(
          static_cast<float*>(out), static_cast<const float*>(a),
          static_cast<const float*>(b), output_size, static_cast<float>(alpha));
      return;
    }
  }
  if (tag == kTagF32) {
    BinaryEWKernel<float, kTagF32, Op><<<kClusters, kCores, s>>>(
        static_cast<float*>(out), static_cast<const float*>(a),
        static_cast<const float*>(b), out_shape, a_shape, b_shape, out_strides,
        a_strides, b_strides, output_size, ndim, out_c, a_c, b_c,
        static_cast<float>(alpha));
  } else if (tag == kTagF16) {
    BinaryEWKernel<unsigned short, kTagF16, Op><<<kClusters, kCores, s>>>(
        reinterpret_cast<unsigned short*>(out),
        reinterpret_cast<const unsigned short*>(a),
        reinterpret_cast<const unsigned short*>(b), out_shape, a_shape, b_shape,
        out_strides, a_strides, b_strides, output_size, ndim, out_c, a_c, b_c,
        static_cast<float>(alpha));
  } else if (tag == kTagBF16) {
    BinaryEWKernel<unsigned short, kTagBF16, Op><<<kClusters, kCores, s>>>(
        reinterpret_cast<unsigned short*>(out),
        reinterpret_cast<const unsigned short*>(a),
        reinterpret_cast<const unsigned short*>(b), out_shape, a_shape, b_shape,
        out_strides, a_strides, b_strides, output_size, ndim, out_c, a_c, b_c,
        static_cast<float>(alpha));
  } else if (tag == kTagI16) {
    BinaryEWKernel<short, kTagI16, Op><<<kClusters, kCores, s>>>(
        static_cast<short*>(out), static_cast<const short*>(a),
        static_cast<const short*>(b), out_shape, a_shape, b_shape, out_strides,
        a_strides, b_strides, output_size, ndim, out_c, a_c, b_c,
        static_cast<float>(alpha));
  } else if (tag == kTagI32) {
    BinaryEWKernel<int, kTagI32, Op><<<kClusters, kCores, s>>>(
        static_cast<int*>(out), static_cast<const int*>(a),
        static_cast<const int*>(b), out_shape, a_shape, b_shape, out_strides,
        a_strides, b_strides, output_size, ndim, out_c, a_c, b_c,
        static_cast<int>(alpha));
  } else if (tag == kTagI64) {
    BinaryEWKernel<long long, kTagI64, Op><<<kClusters, kCores, s>>>(
        static_cast<long long*>(out), static_cast<const long long*>(a),
        static_cast<const long long*>(b), out_shape, a_shape, b_shape,
        out_strides, a_strides, b_strides, output_size, ndim, out_c, a_c, b_c,
        static_cast<long long>(alpha));
  } else {
    // Unreachable: wrappers gate dtypes/paths before launching.
    return;
  }
}

}  // namespace

// Batch component of the flat offset; 0 when the tensor is rank 3.
__device__ __forceinline__ unsigned long long batched_input_offset_(
    unsigned long long b, bool batched, long long stride_batch) {
  return batched ? b * (unsigned long long)stride_batch : 0ULL;
}

namespace kunlun_launch {}  // namespace kunlun_launch

}  // namespace infini::ops

#endif
