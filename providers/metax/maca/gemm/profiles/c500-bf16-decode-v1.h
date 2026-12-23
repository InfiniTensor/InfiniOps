#pragma once
#include <cstddef>

// Pinned MACA 3.5.3 / C500. Each pair is a verified single-row BF16
// projection [1,K] x [K,N] with column-major weights and FP32 accumulation.
namespace infini::ops::metax::gemm_graph {
inline constexpr char device_name[] = "MetaX C500";
inline constexpr int runtime_version = 3050, blas_version = 10;
inline constexpr std::size_t projections[][2] = {
    {5120, 7168}, {5120, 5120}, {5120, 34816}, {17408, 5120}, {5120, 151936}};
}
