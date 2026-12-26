#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void prepare_packed_lse(cnrtQueue_t stream, const void *lse, void *scratch, int tokens);
void finish_packed_lse(cnrtQueue_t stream, const void *q, const void *k, void *lse, int tokens);
}
