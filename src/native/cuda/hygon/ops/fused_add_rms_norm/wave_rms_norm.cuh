#ifndef INFINI_OPS_HYGON_WAVE_RMS_NORM_CUH_
#define INFINI_OPS_HYGON_WAVE_RMS_NORM_CUH_

namespace infini::ops {

constexpr unsigned int kHygonRmsThreads = 256;

template <typename T>
__global__ void HygonWaveFusedAddRmsNorm(T *input, int64_t input_stride,
                                         T *residual, int64_t residual_stride,
                                         const T *weight, size_t dim, float epsilon) {
    using Convert = Caster<Device::Type::kHygon>;
    constexpr int kWave = 64;
    constexpr auto kMask = 0xffffffffffffffffull;
    constexpr int kWaves = kHygonRmsThreads / kWave;
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    input += blockIdx.x * input_stride;
    residual += blockIdx.x * residual_stride;
    float sum = 0.0f;
    for (size_t i = threadIdx.x; i < dim; i += kHygonRmsThreads) {
        // The legacy operator normalizes the rounded residual.
        const T value = Convert::template Cast<T>(
            Convert::template Cast<float>(input[i]) + Convert::template Cast<float>(residual[i]));
        residual[i] = value;
        const float x = Convert::template Cast<float>(value);
        sum += x * x;
    }
    for (int offset = kWave / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(kMask, sum, offset, kWave);
    }
    __shared__ float wave_sums[kWaves];
    __shared__ float scale;
    if (lane == 0) wave_sums[wave] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (int i = 0; i < kWaves; ++i) total += wave_sums[i];
        scale = rsqrtf(total / static_cast<float>(dim) + epsilon);
    }
    __syncthreads();
    for (size_t i = threadIdx.x; i < dim; i += kHygonRmsThreads) {
        float x = Convert::template Cast<float>(residual[i]) * scale;
        if (weight) x *= Convert::template Cast<float>(weight[i]);
        input[i] = Convert::template Cast<T>(x);
    }
}


template <typename T>
struct alignas(16) RmsPack {
    T values[8];
};

template <typename T, bool Weighted, int kWidth>
__global__ __launch_bounds__(kHygonRmsThreads) void HygonPackedRms(
    T *__restrict__ input, T *__restrict__ residual, const T *__restrict__ weight, float epsilon) {
    using Convert = Caster<Device::Type::kHygon>;
    static_assert(kWidth == 4096 || kWidth == 8192);
    constexpr int kWave = 64;
    constexpr auto kMask = 0xffffffffffffffffull;
    constexpr int kPack = 8;
    constexpr int kPacks = kWidth / kHygonRmsThreads / kPack;
    constexpr int kWaves = kHygonRmsThreads / kWave;
    static_assert(sizeof(RmsPack<T>) == 16);
    const int lane = threadIdx.x % kWave;
    const int wave = threadIdx.x / kWave;
    const auto row = static_cast<size_t>(blockIdx.x) * kWidth;
    const int col = threadIdx.x * kPack;

    // Keep the rounded residual in registers across the reduction. Each
    // thread moves aligned 16-byte packs and keeps neighboring lanes coalesced.
    RmsPack<T> cache[kPacks];
    if constexpr (Weighted) {
#pragma unroll
        for (int pack=0; pack<kPacks; ++pack) {
            const int j = col + pack * kHygonRmsThreads * kPack;
            __builtin_memcpy(&cache[pack], __builtin_assume_aligned(weight+j,16), sizeof(cache[pack]));
        }
    }
    float values[kPacks][kPack];
    float sum = 0.0f;
#pragma unroll
    for (int pack = 0; pack < kPacks; ++pack) {
        const size_t offset = row + col + pack * kHygonRmsThreads * kPack;
        RmsPack<T> x;
        RmsPack<T> r;
        __builtin_memcpy(&x, __builtin_assume_aligned(input + offset, 16), sizeof(x));
        __builtin_memcpy(&r, __builtin_assume_aligned(residual + offset, 16), sizeof(r));
#pragma unroll
        for (int i = 0; i < kPack; ++i) {
            r.values[i] = Convert::template Cast<T>(Convert::template Cast<float>(x.values[i])
                                                 + Convert::template Cast<float>(r.values[i]));
            const float value = Convert::template Cast<float>(r.values[i]);
            values[pack][i] = value;
            sum += value * value;
        }
        __builtin_memcpy(__builtin_assume_aligned(residual + offset, 16), &r, sizeof(r));
    }

    for (int delta = kWave / 2; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(kMask, sum, delta, kWave);
    }
    __shared__ float wave_sums[kWaves];
    if (lane == 0) wave_sums[wave] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i=0; i<kWaves; ++i) total += wave_sums[i];
    const float scale = rsqrtf(total / kWidth + epsilon);
#pragma unroll
    for (int pack = 0; pack < kPacks; ++pack) {
        const int element = col + pack * kHygonRmsThreads * kPack;
        const RmsPack<T>& weights = cache[pack];
        RmsPack<T> result;
#pragma unroll
        for (int i = 0; i < kPack; ++i) {
            float normalized = values[pack][i] * scale;
            if constexpr (Weighted) normalized *= Convert::template Cast<float>(weights.values[i]);
            result.values[i] = Convert::template Cast<T>(normalized);
        }
        __builtin_memcpy(__builtin_assume_aligned(input + row + element, 16), &result, sizeof(result));
    }
}

}  // namespace infini::ops

#endif
