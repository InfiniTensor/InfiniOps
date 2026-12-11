#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

namespace infini::ops::nvidia_moe_dense {

struct Geometry {
  std::size_t num_tokens, hidden_size, num_experts, intermediate_size, topk;
  std::size_t max_num_tokens_padded, max_num_blocks, block_size;
  DataType dtype;
};

struct Bindings {
  void *output;
  const void *hidden, *w13, *w2, *weights, *ids, *sorted, *experts, *total, *bias1, *bias2;
};

inline Geometry describe(const Tensor &hidden, const Tensor &w13, const Tensor &w2,
                         const Tensor &ids, const Tensor &sorted, const Tensor &experts,
                         std::size_t block_size) {
  return {hidden.size(0), hidden.size(1), w13.size(0), w2.size(2), ids.size(1),
          sorted.numel(), experts.numel(), block_size, hidden.dtype()};
}

inline bool supports_layout(const Tensor &hidden, const Tensor &w13, const Tensor &w2) {
  return w13.size(0) <= 1024 && hidden.size(1) % 8 == 0 && w2.size(2) % 8 == 0 &&
         reinterpret_cast<std::uintptr_t>(w13.data()) % 16 == 0 &&
         reinterpret_cast<std::uintptr_t>(w2.data()) % 16 == 0 &&
         (hidden.size(0) != 1 || reinterpret_cast<std::uintptr_t>(hidden.data()) % 16 == 0);
}

INFINIOPS_INTERNAL std::size_t workspace_size(const Geometry &geometry);
INFINIOPS_INTERNAL void submit(cudaStream_t stream, void *workspace, std::size_t available,
                              const Geometry &geometry, const Bindings &bindings);
} // namespace infini::ops::nvidia_moe_dense
