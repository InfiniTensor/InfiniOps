#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

namespace infini::ops::nvidia_flashinfer {

// The typed contract passes the entire signed bit pattern through TVM FFI.
// Slot 16 preserves the original unsigned scalar conversion in the old call.
enum class RngEncoding { SignedBits, LegacyUnsigned };

class INFINIOPS_INTERNAL Submission {
public:
  Submission(const Tensor &logits, const Tensor &top_k, const Tensor &top_p,
             const std::optional<Tensor> &indices, const std::string &filter_apply_order,
             bool deterministic, bool check_nan, const Tensor &out);
  ~Submission();
  Submission(const Submission &) = delete;
  Submission &operator=(const Submission &) = delete;

  std::size_t workspace_size_in_bytes() const { return workspace_size_; }

  void run(cudaStream_t stream, void *external_workspace, std::size_t available,
           const Tensor &logits, const Tensor &top_k, const Tensor &top_p,
           const std::optional<Tensor> &indices, const std::string &filter_apply_order,
           bool deterministic, bool check_nan, const std::optional<std::int64_t> &seed,
           const std::optional<std::int64_t> &offset, const Tensor &out,
           RngEncoding encoding) const;

private:
  struct StagingSlot {
    float *top_p = nullptr;
    std::int64_t *top_k = nullptr;
    void *indices = nullptr;
    void *event = nullptr;
    bool event_recorded = false;
  };

  void ReleaseStagingSlots() noexcept;

  Tensor::Size batch_size_, vocab_size_;
  DataType dtype_;
  std::size_t workspace_size_;
  Tensor::Size logits_batch_size_;
  int device_index_;
  DataType top_k_dtype_, top_p_dtype_, out_dtype_;
  std::optional<DataType> indices_dtype_;
  std::optional<Device> indices_device_;
  std::string filter_apply_order_;
  bool deterministic_;
  mutable std::array<StagingSlot, 2> staging_slots_;
  mutable std::size_t next_staging_slot_ = 0;
  mutable std::mutex mutex_;
};

} // namespace infini::ops::nvidia_flashinfer
