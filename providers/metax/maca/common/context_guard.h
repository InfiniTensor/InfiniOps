#pragma once

#include <infini/ops/runtime.h>
#include "primary_handle.h"

#include <cstdio>
#include <stdexcept>

namespace infini::ops::metax {

inline bool primary_stream(const Context &ctx) {
  if (ctx.device.type() != Device::Type::kMetax || !ctx.stream) return false;
  int ordinal = -1;
  const auto active = current_context();
  mcCtx_t owner{}, primary{};
  if (mcGetDevice(&ordinal) != mcSuccess || ordinal < 0 ||
      ordinal != ctx.device.index() || !active.context ||
      mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess ||
      owner != active.context) return false;
  unsigned int flags = 0;
  int enabled = 0;
  if (mcDevicePrimaryCtxGetState(ordinal, &flags, &enabled) != mcSuccess || !enabled ||
      mcDevicePrimaryCtxRetain(&primary, ordinal) != mcSuccess) return false;
  const bool valid = primary == active.context && current_context() == active;
  if (mcDevicePrimaryCtxRelease(ordinal) != mcSuccess) return false;
  return valid;
}

class PrimaryStreamLease {
 public:
  explicit PrimaryStreamLease(const Context &ctx)
      : ordinal_(ctx.device.index()), stream_(ctx.stream) {
    if (!primary_stream(ctx))
      throw std::invalid_argument("MetaX requires active primary context and matching stream");
    owner_ = current_context();
    if (!owner_.context)
      throw std::invalid_argument("MetaX owner context unavailable during prepare");
    mcCtx_t retained{};
    if (mcDevicePrimaryCtxRetain(&retained, ordinal_) != mcSuccess)
      throw std::runtime_error("cannot retain primary context");
    if (retained != owner_.context || !matches(ctx)) {
      if (owner_alive() && mcDevicePrimaryCtxRelease(ordinal_) != mcSuccess)
        std::fputs("MetaX primary context release failed during prepare\n", stderr);
      throw std::invalid_argument("MetaX primary context changed during prepare");
    }
  }

  ~PrimaryStreamLease() noexcept {
    if (!release_allowed_ || !owner_alive()) {
      std::fputs("MetaX context unavailable; retaining uncertain resources\n", stderr);
      return;
    }
    if (mcDevicePrimaryCtxRelease(ordinal_) != mcSuccess)
      std::fputs("MetaX primary context release failed\n", stderr);
  }
  PrimaryStreamLease(const PrimaryStreamLease &) = delete;

  void validate(const Context &ctx) const {
    if (!matches(ctx))
      throw std::invalid_argument("MetaX plan requires its preparing context and stream");
  }

  class Scope {
   public:
    explicit Scope(PrimaryStreamLease &lease) : lease_(lease) {
      if (!lease_.owner_alive()) {
        lease_.release_allowed_ = false;
        std::fputs("MetaX owner context unavailable; skipping resource destruction\n", stderr);
        return;
      }
      pushed_ = !(current_context() == lease_.owner_);
      if (pushed_ && mcCtxPushCurrent(lease_.owner_.context) != mcSuccess) {
        lease_.release_allowed_ = false;
        std::fputs("MetaX context push failed; skipping resource destruction\n", stderr);
        return;
      }
      ready_ = true;
    }
    ~Scope() noexcept {
      if (ready_ && pushed_) {
        mcCtx_t removed{};
        if (mcCtxPopCurrent(&removed) != mcSuccess || removed != lease_.owner_.context) {
          lease_.release_allowed_ = false;
          std::fputs("MetaX context restore failed; retaining context\n", stderr);
        }
      }
    }
    explicit operator bool() const { return ready_; }
    Scope(const Scope &) = delete;
   private:
    PrimaryStreamLease &lease_;
    bool pushed_ = false;
    bool ready_ = false;
  };
  Scope enter() { return Scope(*this); }

 private:
  bool owner_alive() const {
    unsigned long long id = 0;
    return owner_.context && mcCtxGetId(owner_.context, &id) == mcSuccess && id == owner_.id;
  }
  bool matches(const Context &ctx) const {
    if (ctx.device.type() != Device::Type::kMetax || ctx.device.index() != ordinal_ ||
        ctx.stream != stream_ || !ctx.stream || !(current_context() == owner_)) return false;
    int ordinal = -1;
    mcCtx_t stream_owner{};
    return mcGetDevice(&ordinal) == mcSuccess && ordinal == ordinal_ &&
           mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &stream_owner) == mcSuccess &&
           stream_owner == owner_.context;
  }
  int ordinal_;
  void *stream_;
  ContextIdentity owner_{};
  bool release_allowed_ = true;
};
} // namespace infini::ops::metax
