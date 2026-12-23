#pragma once
#include <cnrt.h>
namespace infini::ops::cambricon {
// Single-block on-chip stable merge for short routing vectors.
inline constexpr int max_sort_entries = 4096;
void stable_sort(const void *src, void *values, void *indices, int n, bool descending, cnrtQueue_t queue);
}
