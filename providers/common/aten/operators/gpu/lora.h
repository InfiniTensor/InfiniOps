#pragma once

namespace infini::ops::aten_ops::gpu {
// Add a rank-eight update to a rounded base GEMM, preserving the BF16
// product and scale rounding boundaries. Reverse uses A in [8,F] layout.
void add_adapter(const void *left, const void *right, void *base, int rows,
                 int width, float scale, bool reverse);
// MACA and DTK. Both arrays are 16-byte aligned, count is a positive multiple of 8.
void add_scaled_adapter(const void *delta, void *base, int count, float scale);
void adapter_parameters(const void *x, const void *dz, const void *du, const void *z,
                        void *da, void *db, int rows, int features, int hidden);
} // namespace infini::ops::aten_ops::gpu
