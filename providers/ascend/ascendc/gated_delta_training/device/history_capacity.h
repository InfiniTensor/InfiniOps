#pragma once

namespace infini_gdr {
// Ascend910B2C has 192 KiB UB. Reserve 64 KiB for the Delta work buffers;
// the remainder stores the per-core history and replay states.
constexpr int kValueTile = 8;
constexpr int kUnifiedBufferBytes = 192 * 1024;
constexpr int kDeltaWorkingReserveBytes = 64 * 1024;
constexpr int kLocalHistoryElements =
    (kUnifiedBufferBytes - kDeltaWorkingReserveBytes) / sizeof(float);
}
