#pragma once

namespace infini::ops::hygon_moe {
__attribute__((visibility("hidden"))) bool RoutedGemmReady(int tile);
void RoutedGemm(const void* x, const void* w, void* out, const int* routes,
                const int* experts, const int* count, int pairs, int ne,
                int divisor, int n, int k, int tile, int blocks, void* stream);
}  // namespace infini::ops::hygon_moe
