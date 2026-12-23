#pragma once

#include <infini/ops/runtime.h>
#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
#include <infini/ops/provider_sdk.h>
#endif
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace infini::ops::nvidia_flashattention {

#ifdef INFINIOPS_NVIDIA_FLASH_TRAINING
void register_varlen_backward(sdk::Registry &registry);
#endif
INFINIOPS_INTERNAL bool supports_device(const Device &device);

class INFINIOPS_INTERNAL VarlenSubmission {
 public:
  static bool supports_layout(const Tensor &q, const Tensor &k, const Tensor &v,
                              const Tensor &cu_q, const Tensor &cu_k,
                              const std::optional<Tensor> &blocks, std::int64_t max_q,
                              std::int64_t max_k, const std::vector<std::int64_t> &window,
                              const Tensor &out);
  void prepare(const Tensor &q, const Tensor &k, const Tensor &v, const Tensor &cu_q,
               const std::optional<Tensor> &blocks, std::int64_t max_q, std::int64_t max_k,
               std::optional<double> scale, bool causal, const std::vector<std::int64_t> &window,
               const Tensor &out);
  std::size_t workspace_size_in_bytes() const;
  bool matches_configuration(std::int64_t max_q, std::int64_t max_k, std::optional<double> scale,
                             bool causal, const std::vector<std::int64_t> &window) const;
  void run(cudaStream_t stream, void *workspace, std::size_t available, const Tensor &q,
           const Tensor &k, const Tensor &v, const Tensor &cu_q, const Tensor &cu_k,
           const std::optional<Tensor> &blocks, const Tensor &out,
           const Tensor *saved_lse = nullptr) const;

 private:
  friend class VarlenBackward;
  struct Impl;
  std::shared_ptr<Impl> impl_;
};

class INFINIOPS_INTERNAL KvSubmission {
 public:
  static bool supports_layout(const Tensor &q, const Tensor &k, const Tensor &v,
                              const std::optional<Tensor> &lengths,
                              const std::optional<Tensor> &blocks, const Tensor &out);
  void prepare(const Tensor &q, const Tensor &cache, const Tensor &value_cache,
               const std::optional<Tensor> &lengths, const std::optional<Tensor> &blocks,
               std::optional<double> scale, bool causal, const std::vector<std::int64_t> &window,
               std::int64_t splits, const Tensor &out, std::int64_t logical_bound);
  std::size_t workspace_size_in_bytes() const;
  bool matches_configuration(bool has_lengths, std::optional<double> scale, bool causal,
                             const std::vector<std::int64_t> &window, std::int64_t splits) const;
  void run(cudaStream_t stream, void *workspace, std::size_t available, const Tensor &q,
           const Tensor &k, const Tensor &v, const std::optional<Tensor> &lengths,
           const std::optional<Tensor> &blocks, const Tensor &out) const;

 private:
  struct Impl;
  std::shared_ptr<Impl> impl_;
};
} // namespace infini::ops::nvidia_flashattention
