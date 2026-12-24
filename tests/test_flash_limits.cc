#include "nvidia/flashattention/attention/flash_limits.h"

#include <stdexcept>

using namespace infini::ops::nvidia_flashattention;

static_assert(rounded_length(1) == 128 && rounded_length(128) == 128 && rounded_length(129) == 256);
static_assert(rounded_length(kMaxLength) == kMaxLength);
static_assert(supported_kv_bound(0, 512, false));
static_assert(supported_kv_bound(512, 512, false));
static_assert(!supported_kv_bound(511, 512, false));
static_assert(supported_kv_bound(511, 512, true));
static_assert(!supported_kv_bound(513, 512, true));
static_assert(!supported_kv_bound(-1, 512, true));
static_assert(supported_kv_bound(kMaxLength, kMaxLength, true));
static_assert(!supported_kv_bound(kMaxLength + 1, kMaxLength + 1, true));

int main() {
  if (!supported_kv_options({-1, -1}, 0, 0) || !supported_kv_options({0, 0}, 0, 128) ||
      !supported_window({kMaxLength, 0}) || supported_window({kMaxLength + 1, 0}) ||
      supported_window({}) || supported_window({1}) || supported_window({1, 0, 0}) ||
      supported_window({-1, 0}) || supported_window({0, -1}) || supported_window({1, 1}) ||
      supported_kv_options({-1, -1}, 1, 0) || supported_kv_options({-1, -1}, 0, 129) ||
      supported_kv_options({-1, -1}, 0, -1))
    throw std::runtime_error("FlashAttention launch limits changed");
}
