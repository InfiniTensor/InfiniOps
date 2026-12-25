#pragma once
namespace infini::ops::aten_ops::gpu {
void masked(const void *input, const void *mask, void *prob, void *p32, int rows, int length,
            float scale, bool backward);
void normalize(float *scores, float *lse, const int *image, int rows, int length,
               int left, int right, float scale, bool backward);
void softmax_grad(float *dp, const float *p, int rows, int length, float scale);
} // namespace infini::ops::aten_ops::gpu
