#pragma once

namespace infini::ops::qsa {

// Packed Qwen4 indexer and attention tensor layouts.
inline constexpr int kGroup = 4;
inline constexpr int kBudget = 2048;
inline constexpr int kGroups = kBudget / kGroup;
inline constexpr int kLogicalWidth = kBudget + kGroup - 1;
inline constexpr int kCountSlot = kGroups;
inline constexpr int kTailSlot = kCountSlot + 1;
inline constexpr int kPackedWidth = kTailSlot + 1;
inline constexpr int kIndexHeads = 4;
inline constexpr int kIndexDim = 128;
inline constexpr int kKeyOffset = kIndexHeads * kIndexDim;
inline constexpr int kProjection = kKeyOffset + kIndexDim;
// Three int32 M-RoPE coordinates occupy six BF16 elements, padded to 16 bytes.
inline constexpr int kCacheStride = kIndexDim + 8;
inline constexpr int kHeadDim = 256;
// The final two floats hold the running maximum and softmax denominator.
inline constexpr int kPartialWidth = kHeadDim + 2;

}  // namespace infini::ops::qsa
