#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void pack_embedding_indices(cnrtQueue_t stream, const void *indices, int count,
                            int rows, bool wide, void *packed, void *status);
}
