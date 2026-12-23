#pragma once
#include <mcblas/mcblas.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <infini/ops/runtime.h>

#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>

namespace infini::ops::maca {
struct ContextIdentity {
  mcCtx_t context{};
  unsigned long long id{};

  bool operator==(const ContextIdentity &other) const {
    return context == other.context && id == other.id;
  }
};

inline ContextIdentity current_context() {
  ContextIdentity active;
  if (mcCtxGetCurrent(&active.context) != mcSuccess || !active.context ||
      mcCtxGetId(active.context, &active.id) != mcSuccess)
    return {};
  return active;
}

inline Support check_stream(const Context &context, ContextIdentity active) {
  int ordinal = -1;
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal != context.device.index() || !active.context)
    return Support::No("MACA operation requires its active device context");
  if (context.stream) {
    mcCtx_t stream_owner{};
    if (mcStreamGetCtx(static_cast<mcStream_t>(context.stream), &stream_owner) != mcSuccess ||
        stream_owner != active.context)
      return Support::No("MACA operation requires a stream in its active context");
  }
  return Support::Yes();
}

inline void check(mcblasStatus_t status, const char *operation) {
  if (status != MCBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(operation) + " failed with mcBLAS status " +
                             std::to_string(static_cast<int>(status)));
}

class PrimaryBlasHandle {
public:
  PrimaryBlasHandle(int ordinal, ContextIdentity owner) : ordinal_(ordinal), owner_(owner) {
    mcCtx_t primary{};
    if (mcDevicePrimaryCtxRetain(&primary, ordinal_) != mcSuccess)
      throw std::runtime_error("retaining MACA primary context failed");
    if (primary != owner_.context || !(current_context() == owner_)) {
      cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release unused context");
      throw std::invalid_argument("mcBLAS requires an active primary context");
    }
    const auto status = mcblasCreate(&handle_);
    if (status != MCBLAS_STATUS_SUCCESS || !handle_) {
      if (handle_)
        cleanup(mcblasDestroy(handle_), "destroy failed handle");
      cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release failed context");
      throw std::runtime_error("creating MACA BLAS handle failed");
    }
  }

  PrimaryBlasHandle(const PrimaryBlasHandle &) = delete;
  PrimaryBlasHandle &operator=(const PrimaryBlasHandle &) = delete;
  ~PrimaryBlasHandle() noexcept {
    unsigned long long id = 0;
    if (mcCtxGetId(owner_.context, &id) == mcSuccess && id == owner_.id)
      destroy_in_owner();
    cleanup(mcDevicePrimaryCtxRelease(ordinal_), "release context");
  }

  ContextIdentity owner() const { return owner_; }
  mcblasHandle_t get() const { return handle_; }

private:
  void destroy_in_owner() noexcept {
    const bool switch_context = !(current_context() == owner_);
    if (switch_context && !cleanup(mcCtxPushCurrent(owner_.context), "enter owning context"))
      return;
    cleanup(mcblasDestroy(handle_), "destroy handle");
    if (switch_context) {
      mcCtx_t removed{};
      cleanup(mcCtxPopCurrent(&removed), "restore caller context");
    }
  }

  template <class Status>
  static bool cleanup(Status status, const char *operation) noexcept {
    if (status == 0)
      return true;
    std::fprintf(stderr, "InfiniOps MACA BLAS: %s failed (%d)\n", operation, static_cast<int>(status));
    return false;
  }

  int ordinal_;
  ContextIdentity owner_;
  mcblasHandle_t handle_{};
};

template <class Tag>
mcblasHandle_t worker_handle(int ordinal, ContextIdentity owner) {
  // The vendor's destructor waits for queued work. Keep one handle per
  // provider/thread/device and retire it under its original context.
  static thread_local std::map<int, PrimaryBlasHandle> handles;
  if (!(current_context() == owner))
    throw std::invalid_argument("mcBLAS Plan requires its preparing native context");
  if (const auto found = handles.find(ordinal); found != handles.end() && !(found->second.owner() == owner))
    handles.erase(found);
  return handles.try_emplace(ordinal, ordinal, owner).first->second.get();
}
} // namespace infini::ops::maca
