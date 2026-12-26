#pragma once
#include <cstdint>

namespace infini::ops::aten_ops::dtk {
// Contiguous, 16-byte aligned BF16 rows of width 4096. Table, if present,
// has already been cleared and requires at most 512 input rows.
void replace_backward(const int64_t *ids, const int *pos, int images, const void *dy,
                      void *table, void *updates, int rows, int64_t padding, float scale);
void scatter_groups(const int64_t *keys, const int64_t *group, const void *rounded,
                    void *table, int rows);
} // namespace infini::ops::aten_ops::dtk
