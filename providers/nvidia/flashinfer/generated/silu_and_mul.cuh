#pragma once
#include <algorithm>
#include <cutlass/epilogue/thread/activation.h>

namespace infini::ops::fi {
__device__ __forceinline__ float silu(const float &x) {
  return cutlass::epilogue::thread::SiLu<float>{}(x);
}

struct SiluAndMul {
  using Op = contracts::SiluAndMul;
  static constexpr bool pure = true;
  static DataType dtype(const Op::Args &a) { return a.input.dtype(); }

  static Support accepts(const Op::Args &a, const Op::Attrs &) {
#ifndef INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH
    const auto width = a.out.size(-1);
    const unsigned lanes = dtype(a) == DataType::kFloat32 ? 4 : 8;
    if (width >= lanes && width % lanes)
      return Support::No("FlashInfer packed gate row is not vector aligned");
#endif
    return Support::Yes();
  }

#ifdef INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH
  // The vector-only API does not process a remainder. Both packed halves
  // and every row must start at an address aligned for the chosen vector.
  template <class T, unsigned lanes>
  static void launch_aligned(cudaStream_t stream, const Op::Args &a, unsigned d) {
    if constexpr (lanes > 1) {
      if (d % lanes)
        return launch_aligned<T, lanes / 2>(stream, a, d);
    }
    const unsigned threads = std::min(256u, d / lanes);
    flashinfer::activation::act_and_mul_kernel<T, silu, lanes>
        <<<static_cast<unsigned>(a.out.numel() / d), threads, 0, stream>>>(
            ptr<T>(a.out), ptr<T>(a.input), static_cast<int>(d));
  }
#endif

  template <class T>
  static void launch(cudaStream_t stream, const Op::Args &a, const Op::Attrs &) {
    const unsigned d = a.out.size(-1);
    constexpr unsigned lanes = 16 / sizeof(T);
#ifdef INFINIOPS_FI_EXPLICIT_VECTOR_WIDTH
    launch_aligned<T, lanes>(stream, a, d);
#else
    // Avoid overlapping the vector loop and the kernel's scalar remainder.
    // A sub-vector row uses the scalar remainder alone.
    const unsigned vectors = d / lanes;
    unsigned threads = vectors ? std::min(256u, vectors) : d;
    if (vectors > threads)
      while (vectors % threads) --threads;
    flashinfer::activation::act_and_mul_kernel<T, silu>
        <<<static_cast<unsigned>(a.out.numel() / d), threads, 0, stream>>>(
            ptr<T>(a.out), ptr<T>(a.input), static_cast<int>(d));
#endif
    check(cudaGetLastError());
  }
};
} // namespace infini::ops::fi
