#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void prepare_decode_pages(cnrtQueue_t, const int *lengths, const int *pages,
                          int *safe_lengths, int *safe_pages, int batch, int columns);
void clear_empty_decode(cnrtQueue_t, const int *lengths, void *out, int batch, int heads);
} // namespace infini::ops::cambricon
