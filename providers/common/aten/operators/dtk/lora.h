#pragma once

namespace infini::ops::aten_ops::dtk {
// Add the rank-8 BF16 projection to the rounded base, or return false
// for layouts and devices that require the standard device GEMM path.
bool add_rank8(const void *z, const void *b, void *base, int rows, int width, float scale);
} // namespace infini::ops::aten_ops::dtk
