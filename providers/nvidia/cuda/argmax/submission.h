#pragma once

#include <infini/ops/runtime.h>

#include <cstdint>
#include <optional>

namespace infini::ops::nvidia {

class INFINIOPS_INTERNAL ArgmaxSubmission {
public:
  static bool supports(const Tensor &input, std::optional<std::int64_t> dim,
                       bool keepdim, const Tensor &out);

  ArgmaxSubmission(const Tensor &input, std::optional<std::int64_t> dim,
                   bool keepdim, const Tensor &out);
  std::size_t workspace_size_in_bytes() const { return workspace_bytes_; }
  void validate_storage(const Tensor &input, const Tensor &out) const;
  void run(void *stream, void *workspace, std::size_t workspace_size,
           const Tensor &input, const Tensor &out) const;

private:
  unsigned rows_;
  int width_;
  int chunks_;
  std::size_t workspace_bytes_;
};

} // namespace infini::ops::nvidia
