#pragma once
namespace infini::ops::hygon {
void submit_tile128(int device, void *stream, const void *a, const void *b, void *y,
                    int h, int m, int k, int n, int b_row, int b_batch);
}
