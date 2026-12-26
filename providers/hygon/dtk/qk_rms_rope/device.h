#pragma once
#include "../../../common/aten/operators/gpu/norms.h"

namespace infini::ops::hygon_qkr {
using aten_ops::gpu::RmsRows;
bool supported_device(int index);
void launch(RmsRows q, RmsRows k, float *partial, void *stream);
} // namespace infini::ops::hygon_qkr
