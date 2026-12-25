#pragma once
#include "../routed_kernel.h"

namespace {
// Resolve all dynamic slot IDs and packed boundaries on the execution stream.
// Invalid requests leave both destinations, including pooled history, intact.
struct StatePool {
  IndexView cu, initial, final;
  Floating state, destination;
  Size requests, length;

  __device__ bool resolve(Size r, Size &src, Size &dst, Size &begin, Size &end) const {
    src = initial.ptr ? Size(initial.read(r)) : r;
    dst = final.ptr ? Size(final.read(r)) : r;
    if (src >= state.sizes[0] || dst >= destination.sizes[0]) return false;
    if (cu.ptr) {
      begin = Size(cu.read(r));
      end = Size(cu.read(r + 1));
      return begin <= end && end <= length;
    }
    begin = r * length;
    end = begin + length;
    return true;
  }
};

inline StatePool pool(const Tensor &data, const Tensor &state, const std::optional<Tensor> &dest,
                      IndexView cu, IndexView initial, IndexView final) {
  return {cu, initial, final, Floating(state), Floating(dest ? *dest : state),
          cu.count ? cu.count - 1 : data.size(0), data.size(1)};
}
} // namespace
