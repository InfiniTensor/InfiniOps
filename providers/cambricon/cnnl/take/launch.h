#pragma once
#include <cnrt.h>
#include <cstdint>

inline constexpr int cambricon_take_validation_tasks = 64;
cnrtRet_t cambricon_normalize_take_indices(const std::int64_t *indices,
                                          std::int64_t *normalized,
                                          std::int32_t *flags, int count,
                                          std::int64_t limit, cnrtQueue_t queue);
