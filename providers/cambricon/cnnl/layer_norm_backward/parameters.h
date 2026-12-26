#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon {
void layer_norm_input_gradient(cnrtQueue_t queue, const void *input, const void *grad,
                               const void *mean, const void *rstd, const void *weight, void *dx);
void layer_norm_parameters(cnrtQueue_t queue, const void *input, const void *grad,
                           const void *mean, const void *rstd, void *dw, void *db,
                           void *workspace, int width);
} // namespace infini::ops::cambricon
