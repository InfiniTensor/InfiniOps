#pragma once

namespace infini::ops::metax::masked {
// The shuffle tree exchanges lanes 0..63. A failed query must reject
// even if the runtime wrote a plausible value before reporting failure.
template<class ReadWarpSize>
constexpr bool verified_wave64(ReadWarpSize read) {
  int width = 0;
  return read(&width) && width == 64;
}
} // namespace infini::ops::metax::masked
