#pragma once
#include <cnrt.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#ifdef INFINIOPS_BANG_DEVICE
#include <bang.h>
// Registration is emitted by the host compiler only.
#define INFINIOPS_IMPLEMENTATION(role, impl)

namespace {
__mlu_func__ float unpack_bf16(unsigned short x) {
  union { unsigned u; float f; } bits;
  bits.u = unsigned(x) << 16;
  return bits.f;
}
__mlu_func__ unsigned short pack_bf16(float x) {
  union { unsigned u; float f; } bits;
  bits.f = x;
  if ((bits.u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
  return static_cast<unsigned short>((bits.u + 0x7fffU + ((bits.u >> 16) & 1U)) >> 16);
}
inline void check_bang_launch() {
  if (cnrtGetLastError() != cnrtSuccess) throw std::runtime_error("BANG kernel submission failed");
}
} // namespace
#else
#include <infini/ops/source_provider.h>
namespace {
using namespace infini::ops;
inline bool active_queue(const Context &ctx) {
  int active = -1;
  return ctx.stream && cnrtGetDevice(&active) == cnrtSuccess && active == int(ctx.device.index());
}
inline void *output_of(const Tensor &t) { return const_cast<void *>(t.data()); }
} // namespace
#endif
