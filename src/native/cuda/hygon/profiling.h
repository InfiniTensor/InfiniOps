#ifndef INFINI_OPS_HYGON_PROFILING_H_
#define INFINI_OPS_HYGON_PROFILING_H_

#if defined(INFINI_OPS_ENABLE_HYGON_PROFILING)
#include <infini/rt/profiling.h>
#include <exception>

namespace infini::ops::hygon_profiling {

using Operation = ::infini::rt::profiling::Operation;

class OperatorScope {
 public:
  OperatorScope(Operation operation, const void* object, const void* stream,
                std::uint64_t count) noexcept
      : span_(operation, object, stream, count),
        exception_count_(span_.active() ? std::uncaught_exceptions() : 0) {}

  ~OperatorScope() {
    if (span_.active()) {
      span_.SetStatus(std::uncaught_exceptions() == exception_count_ ? 0 : -1);
    }
  }

  void SetVariant(std::uint32_t variant) noexcept { span_.SetVariant(variant); }

 private:
  ::infini::rt::profiling::Span span_;
  int exception_count_;
};

}  // namespace infini::ops::hygon_profiling
#endif

#endif
