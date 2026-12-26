#pragma once

#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"
#include <infini/ops/source_provider.h>
#include <climits>
#include <cmath>

namespace infini::ops::metax::masked {
using Bits = unsigned short;
constexpr unsigned threads = 128;

__device__ __forceinline__ float widen(Bits x) {
  return __uint_as_float(unsigned(x) << 16);
}

__device__ __forceinline__ Bits narrow(float x) {
  const unsigned u = __float_as_uint(x);
  const unsigned rounded = u + 0x7fffu + ((u >> 16) & 1u);
  return (u & 0x7fffffffu) > 0x7f800000u ? Bits(0x7fc0u) : Bits(rounded >> 16);
}

template<bool Max>
__device__ __forceinline__ float merge(float x, float y) {
  if constexpr (Max) return fmaxf(x, y);
  return x + y;
}

// Keep the fused ATen implementation's 128 strided chains and 64..1
// reduction order. Both waves finish the same tree after one barrier.
// Max and sum have distinct scratch so a fast wave cannot clobber max.
template<bool Max>
__device__ __forceinline__ float reduce(float x) {
  __shared__ float partial[threads];
  const unsigned lane = threadIdx.x % 64;
  partial[threadIdx.x] = x;
  __syncthreads();
  x = merge<Max>(partial[lane], partial[lane + 64]);
#pragma unroll
  for (int i = 32; i; i >>= 1)
    x = merge<Max>(x, __shfl_xor_sync(~0ULL, x, i, 64));
  return __shfl_sync(~0ULL, x, 0, 64);
}

inline dim3 grid(unsigned rows) {
  const unsigned y = (rows + 65534) / 65535;
  return dim3((rows + y - 1) / y, y);
}

// Specialize the number of complete stripes, never the sequence length.
// Only the final stripe needs lane predicates.
template<class Launch>
void dispatch(unsigned width, Launch launch) {
  switch ((width - 1) / threads) {
  case 0: return launch(std::integral_constant<unsigned, 1>{});
  case 1: return launch(std::integral_constant<unsigned, 2>{});
  case 2: return launch(std::integral_constant<unsigned, 3>{});
  case 3: return launch(std::integral_constant<unsigned, 4>{});
  case 4: return launch(std::integral_constant<unsigned, 5>{});
  case 5: return launch(std::integral_constant<unsigned, 6>{});
  case 6: return launch(std::integral_constant<unsigned, 7>{});
  default: return launch(std::integral_constant<unsigned, 8>{});
  }
}

inline void check_launch() {
  const auto status = mcPeekAtLastError();
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

template<class Op> struct Ordered : sdk::Implementation<Op> {
  const ContextIdentity owner = current_context();

  Support binding_support(const Context &) const override {
    if (!owner.context || !(current_context() == owner))
      return Support::No("masked softmax requires its preparing MACA context");
    return Support::Yes();
  }

  static Support dense(const Context &ctx, const typename Op::Args &a) {
    bool valid = owns_stream(ctx) && current_context().context &&
                 a.p32.size(3) <= 1024 && a.p32.numel() <= INT_MAX;
    Op::visit_tensors(a, [&](const char *, const Tensor &t, std::string_view) {
      valid = valid && t.device() == ctx.device && t.IsContiguous();
    });
    return valid ? Support::Yes()
                 : Support::No("MACA masked softmax needs dense tensors, K <= 1024, "
                               "32-bit indexing and an explicit stream");
  }
};
} // namespace infini::ops::metax::masked
