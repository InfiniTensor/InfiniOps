#pragma once

#include <infini/ops/runtime.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::nvidia_marlin {

struct ParametersAttrs {
  std::int64_t scheme, k, n, group_size;
};

struct RepackAttrs {
  std::int64_t scheme, k, n;
};

struct GemmAttrs {
  std::int64_t scheme, group_size;
  bool full;
  float alpha;
};

struct GemmBindings {
  const Tensor &a, &weight, &scales, &out;
  const Tensor *zeros, *g_idx, *perm, *bias;
};

class INFINIOPS_INTERNAL Parameters {
 public:
  Parameters(const Tensor &scales, ParametersAttrs attrs);
  void run(cudaStream_t stream, const Tensor &scales, const Tensor *zeros,
           const Tensor &scales_out, const Tensor *zeros_out) const;

 private:
  const ParametersAttrs attrs_;
  const int device_;
};

class INFINIOPS_INTERNAL Repack {
 public:
  Repack(const Tensor &weight, const Tensor *permutation, RepackAttrs attrs);
  void run(cudaStream_t stream, const Tensor &weight, const Tensor *permutation,
           const Tensor &out) const;

 private:
  const RepackAttrs attrs_;
  const int device_;
  int sms_ = 0, shared_ = 0;
};

class INFINIOPS_INTERNAL Gemm {
 public:
  Gemm(const GemmBindings &bindings, GemmAttrs attrs);
  std::size_t workspace_size_in_bytes() const { return bytes_; }
  void run(cudaStream_t stream, void *workspace, std::size_t available,
           const GemmBindings &bindings) const;

 private:
  const GemmAttrs attrs_;
  const std::size_t m_, k_, n_;
  const int device_;
  int sms_ = 0;
  std::size_t ctmp_ = 0, atmp_ = 0, locks_ = 0, bytes_ = 0;
};
} // namespace infini::ops::nvidia_marlin
