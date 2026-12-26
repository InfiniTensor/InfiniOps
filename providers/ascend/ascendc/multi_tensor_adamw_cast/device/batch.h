#pragma once
#include <stdint.h>

// Passed by value. Launches never retain the host list or its addresses.
constexpr uint32_t kAdamTile = 2560;
struct AdamBatch {
  uint64_t grad[32], master[32], m[32], v[32];
  uint64_t step[32], param[32];
  uint32_t length[32], count, advance_only, one_block_per_shard;
  uint64_t exact_beta1, exact_beta2, negative_lr;
  float beta1, beta2, alpha, gamma, eps, decay;
  // The vendor host-stub generator copies struct declarations verbatim.
  float rates[64], scales[64];
};
