#pragma once
#include <any>
#include <cstddef>

namespace infini::ops::moore_capture {
// Internal graph lowering only. Each value is the original view tuple passed
// to Make(). Returning false leaves all three ordinary calls intact.
constexpr std::size_t kScratch = 16 * 8192 * 2;
bool TryLower(const std::any&, const std::any&, const std::any&, void*, void*);
// The graph owns a private kScratch-byte buffer, reused on its ordered stream.
bool TryLowerGate(const std::any&, const std::any&, void*, void*);
}  // namespace infini::ops::moore_capture
