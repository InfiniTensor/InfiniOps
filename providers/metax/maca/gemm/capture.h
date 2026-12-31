#pragma once
#include <infini/ops/detail/device_properties.h>
#include "../common/context_guard.h"
#include "submission.h"
#include INFINIOPS_METAX_GEMM_PROFILE

#include <cstring>
#include <memory>

namespace infini::ops::metax::gemm_graph {
using Gemm = contracts::Gemm;

inline bool projection(const Gemm::Args &args, const Gemm::Attrs &attrs) {
  const auto &a = args.a, &b = args.b, &y = args.y;
#ifndef INFINIOPS_METAX_GEMM_BATCHED_DECODE
  constexpr std::size_t max_decode_rows = 1;
#endif
  if (attrs.allow_reduced_precision_reduction || !attrs.allow_split_k)
    return false;
  if (attrs.full_fp32 || attrs.alpha.value_or(1.f) != 1.f ||
      attrs.trans_a.value_or(0) || attrs.trans_b.value_or(0) ||
      a.dtype() != DataType::kBFloat16 || b.dtype() != a.dtype() || y.dtype() != a.dtype() ||
      a.ndim() != 2 || b.ndim() != 2 || y.ndim() != 2 ||
      !a.size(0) || a.size(0) > max_decode_rows ||
      !a.IsContiguous() || !y.IsContiguous() || b.stride(0) != 1 ||
      b.stride(1) != static_cast<std::ptrdiff_t>(b.size(0))) return false;
  for (const auto &dims : projections)
    if (a.size(1) == dims[0] && y.size(1) == dims[1]) return true;
  return false;
}

// Distinct thread lifetimes must never match even when a thread ID is recycled.
inline const std::shared_ptr<int> &thread_key() {
  static thread_local const auto key = std::make_shared<int>(0);
  return key;
}

// A Plan holds its own reference until the stream and any graph executions
// have drained. Only plans with the same thread, stream and native context
// may share a handle. No SetStream, creation or rebinding during capture.
class Lane final {
public:
  explicit Lane(const Context &ctx)
      : context_(ctx), stream_(ctx.stream), owner_(current_context()), thread_(thread_key()) {}
  bool initialize() {
    mcblasHandle_t raw{};
    check_gemm_status(mcblasCreate(&raw), "creating graph handle");
    if (!raw) throw std::runtime_error("MetaX GEMM returned a null handle");
    handle_ = raw;
    int version = 0;
    check_gemm_status(mcblasGetVersion(handle_, &version), "querying graph library");
    if (version != blas_version) return false;
    GemmSubmission::bind_stream(handle_, static_cast<mcStream_t>(stream_));
    return true;
  }
  ~Lane() noexcept {
    if (!handle_) return;
    auto guard = context_.enter();
    if (guard && mcblasDestroy(handle_) != MCBLAS_STATUS_SUCCESS)
      std::fputs("MetaX GEMM graph handle destroy failed\n", stderr);
  }
  bool owns_thread() const { return thread_ == thread_key(); }
  bool matches(const Context &ctx) const {
    return ctx.stream == stream_ && owns_thread() && current_context() == owner_;
  }
  mcblasHandle_t handle(const Context &ctx) const {
    context_.validate(ctx);
    return handle_;
  }
private:
  PrimaryStreamLease context_;
  void *stream_;
  ContextIdentity owner_;
  std::shared_ptr<int> thread_;
  mcblasHandle_t handle_{};
};

inline std::shared_ptr<Lane> prepare(const Context &ctx, const Gemm::Args &args,
                                     const Gemm::Attrs &attrs) {
  if (!ctx.stream || !projection(args, attrs)) return {};
  static thread_local std::weak_ptr<Lane> last;
  if (auto lane = last.lock(); lane && lane->matches(ctx)) return lane;
  device_properties::DeviceName<mcDeviceProp_t> prop{};
  int version = 0;
  if (mcRuntimeGetVersion(&version) != mcSuccess ||
      !device_properties::read(prop, static_cast<int>(ctx.device.index()), mcGetDeviceProperties, mcSuccess))
    throw std::runtime_error("MetaX GEMM graph capability query failed");
  if (version != runtime_version || std::strcmp(prop.name, device_name)) return {};
  auto lane = std::make_shared<Lane>(ctx);
  if (!lane->initialize()) return {};
  last = lane;
  return lane;
}
} // namespace infini::ops::metax::gemm_graph
