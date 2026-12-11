#pragma once

#include "cub_submission.h"

#include <cassert>

namespace infini::ops::hygon {

// The frozen CUB variant has its own numeric and workspace policy. It is not
// the modern NaN-first reduction. Keep its resources in the platform package.
template <class Backend> class CubArgmaxExecution {
public:
  template <class Validate>
  CubArgmaxExecution(DataType dtype, std::size_t elements, Validate validate)
      : elements_(elements),
        workspace_bytes_(cub_argmax_workspace_bytes(dtype, elements)) {
    validate();
    [[maybe_unused]] const auto error =
        Backend::Malloc(&default_workspace_, workspace_bytes_);
    assert(error == Backend::kSuccess && "`CudaArgmax` failed to allocate workspace");
  }

  ~CubArgmaxExecution() {
    if (default_workspace_ != nullptr) {
      [[maybe_unused]] const auto error = Backend::Free(default_workspace_);
      assert(error == Backend::kSuccess && "`CudaArgmax` failed to free workspace");
    }
  }

  CubArgmaxExecution(const CubArgmaxExecution &) = delete;
  CubArgmaxExecution &operator=(const CubArgmaxExecution &) = delete;
  CubArgmaxExecution(CubArgmaxExecution &&) = delete;
  CubArgmaxExecution &operator=(CubArgmaxExecution &&) = delete;

  std::size_t workspace_size_in_bytes() const { return workspace_bytes_; }

  void run(void *stream, DataType dtype, const void *input, std::int64_t *out,
           void *external_workspace, std::size_t external_bytes) const {
    auto *workspace = external_workspace ? external_workspace : default_workspace_;
    const auto bytes = external_workspace ? external_bytes : workspace_bytes_;
    assert(workspace != nullptr && bytes >= workspace_bytes_ &&
           "`CudaArgmax` received insufficient workspace");
    submit_cub_argmax(stream, dtype, input, elements_, out, workspace, bytes);
  }

private:
  const std::size_t elements_, workspace_bytes_;
  void *default_workspace_ = nullptr;
};

} // namespace infini::ops::hygon
