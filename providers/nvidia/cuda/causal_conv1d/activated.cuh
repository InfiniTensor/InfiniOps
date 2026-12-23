// InfiniOps 664ad7a9 (MIT). Round to storage precision before SiLU.
#pragma once
#include "../../../common/cuda_style/causal_conv1d/activated.cuh"
#include "submission.h"
namespace infini::ops::nvidia_causal_conv {
struct Activation {
  static __device__ float Silu(float x) {
    return __fmul_rn(x, __frcp_rn(__fadd_rn(1.0f, __expf(-x))));
  }
};
template <class T>
void submit_activated(const Views &views, std::size_t requests, bool silu, cudaStream_t stream) {
  if (!requests || !views[0]->size(2)) return;
  const auto p = make_layout(views);
  auto pointer = [&](size_t i) { return views[i] ? const_cast<void *>(views[i]->data()) : nullptr; };
  constexpr unsigned threads = 128;
  const auto avg = views[4] ? p.tokens / requests : p.tokens;
  const dim3 grid(static_cast<unsigned>(requests),
                  static_cast<unsigned>((p.channels + threads - 1) / threads),
                  static_cast<unsigned>(std::min<size_t>(128, 1 + avg / 8)));
  activated_causal_detail::kernel<T, Activation><<<grid, threads, 0, stream>>>(
      static_cast<const T*>(pointer(0)), static_cast<const T*>(pointer(1)),
      static_cast<T*>(pointer(2)), static_cast<const T*>(pointer(3)),
      pointer(4), pointer(5), pointer(6), static_cast<T*>(pointer(7)),
      static_cast<T*>(pointer(8)), p, silu);
}
} // namespace infini::ops::nvidia_causal_conv
