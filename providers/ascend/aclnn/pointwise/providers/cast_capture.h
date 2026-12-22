#pragma once

#include "../execution.h"
#include "../../common/first_query_guard.h"
#include "../../../common/stream_binding.h"

#include <memory>
#include <cstdio>

namespace infini::ops::ascend::aclnn {

// A recording owns its Plan, descriptors and exact Tensor bindings. The
// checked one-shot query is repeated in capture to avoid the eager pool.
class CastCapture {
  inline static FirstQueryGuard guard_;
  using Args = contracts::Cast::Args;
  using Binding = cann91::Binding;

  static const std::shared_ptr<int> &thread_key() {
    static thread_local const auto key = std::make_shared<int>(0);
    return key;
  }

  Binding owner_;
  std::shared_ptr<int> thread_ = thread_key();
  std::unique_ptr<CastSubmission> captured_;
  bool warmed_ = false;

 public:
  explicit CastCapture(Binding owner) : owner_(owner) {}

  ~CastCapture() noexcept {
    if (!captured_) return;
    // The graph owner drains work before retiring the Plan. Never destroy
    // the captured descriptors under a different or unavailable context.
    aclrtContext caller{};
    if (aclrtGetCurrentContext(&caller) != ACL_SUCCESS || !caller ||
        (caller != owner_.owner && aclrtSetCurrentContext(owner_.owner) != ACL_SUCCESS)) {
      captured_->release_descriptors();
      std::fputs("Ascend Cast owner unavailable, detached captured descriptors\n", stderr);
      return;
    }
    captured_.reset();
    if (caller != owner_.owner && aclrtSetCurrentContext(caller) != ACL_SUCCESS)
      std::terminate();
  }

  static std::unique_ptr<CastCapture> prepare(const Context &ctx, const Args &args) {
    const auto width = args.input.size(1);
    // CANN 9.1 zero-workspace Cast shapes tested in both directions.
    bool supported = width == 128 || width == 1024 || width == 5120 ||
                     width == 7168 || width == 17408 || width == 34816;
#ifdef INFINIOPS_ASCEND_DYNAMIC_DECODE
    supported |= width == 151936 && args.input.size(0) <= 4 &&
                 args.input.dtype() == DataType::kBFloat16;
#endif
    if (!supported) return {};
    const auto owner = Binding::current(ctx);
    if (!owner.owner) return {};
    return std::make_unique<CastCapture>(owner);
  }

  bool ready() const {
    aclrtContext current{};
    guard_.check();
    return warmed_ && !captured_ && thread_ == thread_key() &&
           aclrtGetCurrentContext(&current) == ACL_SUCCESS && current == owner_.owner;
  }

  void warm(const Context &ctx) {
    const auto live = Binding::current(ctx);
    warmed_ = live.owner == owner_.owner && live.stream == owner_.stream &&
              live.stream_id == owner_.stream_id && thread_ == thread_key();
  }

  static bool active(const Context &ctx) {
    guard_.check();
    if (!ctx.stream) return false;
    aclmdlRICaptureStatus status{};
    aclmdlRI graph{};
    check(aclmdlRICaptureGetInfo(static_cast<aclrtStream>(ctx.stream), &status, &graph),
          "query Cast capture state");
    if (status == ACL_MODEL_RI_CAPTURE_STATUS_NONE) return false;
    if (status != ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE)
      throw std::invalid_argument("Ascend Cast capture state is invalid");
    return true;
  }

  bool record(const Context &ctx, const Args &args) {
    const bool armed = ready();
    warmed_ = false;
    if (!active(ctx)) return false;
    if (!armed) throw std::invalid_argument("Ascend Cast capture requires its warmed owner");
    owner_.validate(ctx);
    captured_ = std::make_unique<CastSubmission>(args.input, args.out);
    const auto descriptors = captured_->bind_views<true>(args.input, args.out);
    std::uint64_t bytes = 0;
    aclOpExecutor *exec = nullptr;
    {
      auto lock = guard_.enter();
      const auto result = captured_->query(descriptors, &bytes, &exec);
      if (result != ACL_SUCCESS && exec)
        guard_.retire(CastSubmission::query_name, result, captured_);
      check(result, CastSubmission::query_name);
      if (!exec) throw std::runtime_error(CastSubmission::missing_executor);
      // No manual destruction of a one-shot executor. A different scratch
      // requirement contradicts this zero-workspace qualification. Retain
      // the descriptors and disable Cast until this worker is replaced.
      if (bytes) guard_.retire("unexpected Cast graph workspace", bytes, captured_);
    }
    // The one-shot executor is submitted exactly once. Keep its descriptors
    // with this Plan until all replays complete and the graph is released.
    check(CastSubmission::execute(nullptr, 0, exec, owner_.stream), CastSubmission::execute_name);
    return true;
  }
};
} // namespace infini::ops::ascend::aclnn
