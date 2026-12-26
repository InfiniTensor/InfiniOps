#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void pack_embedding_indices(cnrtQueue_t stream, const void *indices, int count,
                            int rows, bool wide, void *packed, void *status);

#ifdef INFINIOPS_CAMBRICON_COMPACT_EMBEDDING
inline constexpr int embedding_width = 4096;
inline constexpr int embedding_wide_width = 5120;
inline constexpr int embedding_max_tokens = 1024;
void compact_embedding_indices(cnrtQueue_t stream, const void *indices, void *compact, int count);
void scatter_embedding_rows(cnrtQueue_t stream, const void *indices, const void *compact,
                            const void *gradient, void *output, int count, int padding, int width);
#endif
}
