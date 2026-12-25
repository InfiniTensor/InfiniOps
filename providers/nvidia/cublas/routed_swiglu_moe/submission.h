#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

namespace infini::ops {
class NvidiaGemmHandle;

namespace nvidia_routed_swiglu_moe {
struct Geometry {
  DataType dtype;
  std::size_t ntokens, hidden_size, topk, intermediate_size, num_experts;
};

struct Bindings {
  void *output;
  const void *hidden, *ids, *weights;
  const std::vector<Tensor> &gate, &up, &down;
};

inline Geometry describe(const Tensor &hidden, const Tensor &ids,
                         std::size_t intermediate, std::size_t experts) {
  return {hidden.dtype(), hidden.size(0), hidden.size(1), ids.size(1), intermediate, experts};
}

inline bool supports_layout(const Tensor &hidden, const std::vector<Tensor> &gate,
                            const std::vector<Tensor> &up, const std::vector<Tensor> &down,
                            std::size_t intermediate) {
  if (hidden.dtype() != DataType::kBFloat16)
    return true;
  const auto alignment = [](std::size_t width) {
    return width % 8 == 0 ? 16u : (width % 2 == 0 ? 4u : 2u);
  };
  const auto h_alignment = alignment(hidden.size(1));
  const auto m_alignment = alignment(intermediate);
  if (reinterpret_cast<std::uintptr_t>(hidden.data()) % h_alignment)
    return false;
  for (std::size_t i = 0; i < gate.size(); ++i) {
    if (reinterpret_cast<std::uintptr_t>(gate[i].data()) % h_alignment ||
        reinterpret_cast<std::uintptr_t>(up[i].data()) % h_alignment ||
        reinterpret_cast<std::uintptr_t>(down[i].data()) % m_alignment)
      return false;
  }
  return true;
}

INFINIOPS_INTERNAL std::size_t workspace_size(const Geometry &geometry);
INFINIOPS_INTERNAL void submit(cudaStream_t stream, void *workspace, std::size_t available,
                              const Geometry &geometry, const Bindings &bindings,
                              const NvidiaGemmHandle &blas);
} // namespace nvidia_routed_swiglu_moe
} // namespace infini::ops
