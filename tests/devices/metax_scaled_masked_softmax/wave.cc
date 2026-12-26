// Host-only admission checks. No MACA device or runtime is needed.
#include "../../../providers/metax/maca/ops/attention/scaled_masked_softmax/wave.h"

namespace {
using infini::ops::metax::masked::verified_wave64;

constexpr bool accepts(int size, bool success) {
  return verified_wave64([=](int *width) {
    *width = size;
    return success;
  });
}

static_assert(accepts(64, true));
static_assert(!accepts(32, true));
static_assert(!accepts(128, true));
static_assert(!accepts(64, false));
static_assert(!verified_wave64([](int *) { return true; }));
} // namespace
