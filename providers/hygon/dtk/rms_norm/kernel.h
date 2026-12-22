#pragma once

#include <infini/ops/contracts/rms_norm.h>

#include <cstddef>
#include <cstdint>

namespace infini::ops::hygon {
// Private descriptor for the fixed native object's already-normalized layout.
// It owns values only and has no dependency on legacy classes or device APIs.
struct RmsNormNativeLayout {
  std::size_t heads, width;
  std::uint32_t rows;
  std::int64_t in_batch, in_head, out_batch, out_head;
};

INFINIOPS_INTERNAL std::unique_ptr<sdk::Kernel<contracts::RmsNorm>>
prepare_rms_norm(const contracts::RmsNorm::Args &args);
INFINIOPS_INTERNAL void submit_rms_norm(const RmsNormNativeLayout &layout, const Context &context,
                                       const contracts::RmsNorm::Args &args,
                                       const contracts::RmsNorm::Attrs &attrs);
} // namespace infini::ops::hygon
