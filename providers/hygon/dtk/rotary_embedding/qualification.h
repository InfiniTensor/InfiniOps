#pragma once

#include <infini/ops/contracts/rotary_embedding.h>

#include "../../../common/cuda_style/rotary_embedding/domain.h"

namespace infini::ops::hygon {
inline Support qualify_rotary_embedding(const contracts::RotaryEmbedding::Args &args) {
  if (args.key && !args.positions.numel())
    return Support::No("Hygon RoPE with a key requires nonempty positions");
  return cuda_style::packed_rotary_domain(args.positions, args.query, args.key,
                                         args.cos_sin_cache);
}
} // namespace infini::ops::hygon
