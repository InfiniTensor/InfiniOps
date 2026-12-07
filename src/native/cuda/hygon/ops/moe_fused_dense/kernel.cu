#include <cuda.h>
#include "native/cuda/hygon/ops/moe_fused_dense/kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include <cuda_runtime.h>
#include <stdexcept>
#include <type_traits>

namespace infini::ops {
namespace {

using Convert = Caster<Device::Type::kHygon>;
constexpr int kWaveSize = 64;
constexpr int kWaves = 4;
constexpr int kThreads = kWaves * kWaveSize;

constexpr size_t align16(size_t bytes) {
    return (bytes + 15) & ~size_t{15};
}

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__global__ void map_pairs(const int *sorted, const int *experts, const int *total,
                          int capacity, int num_pairs, int num_experts, int block_size,
                          int *local_experts) {
    const int pos = blockIdx.x * blockDim.x + threadIdx.x;
    if (pos >= capacity || pos >= *total) return;
    const int pair = sorted[pos];
    if (pair < 0 || pair >= num_pairs) return;
    const int expert = experts[pos / block_size];
    if (expert >= 0 && expert < num_experts) local_experts[pair] = expert;
}

__device__ float reduce_wave(float value) {
    for (int offset = kWaveSize / 2; offset > 0; offset /= 2) {
        value += __shfl_down_sync(0xffffffffffffffffull, value, offset, kWaveSize);
    }
    return value;
}

template <class T>
__global__ void gate_up(const T *__restrict__ hidden, const T *__restrict__ w13,
                        const int *__restrict__ local_experts, int width, int mid,
                        int topk, T *__restrict__ activation) {
    const int pair = blockIdx.y;
    const int lane = threadIdx.x % kWaveSize;
    const int channel = blockIdx.x * kWaves + threadIdx.x / kWaveSize;
    if (channel >= mid) return;
    const int expert = local_experts[pair];
    if (expert < 0) {
        if (lane == 0) activation[pair * mid + channel] = Convert::template Cast<T>(0.f);
        return;
    }
    const T *x = hidden + (pair / topk) * width;
    const T *g = w13 + (static_cast<size_t>(expert) * 2 * mid + channel) * width;
    const T *u = g + static_cast<size_t>(mid) * width;
    float gsum = 0.f, usum = 0.f;
    for (int col = lane; col < width; col += kWaveSize) {
        const float value = Convert::template Cast<float>(x[col]);
        gsum = fmaf(value, Convert::template Cast<float>(g[col]), gsum);
        usum = fmaf(value, Convert::template Cast<float>(u[col]), usum);
    }
    gsum = reduce_wave(gsum);
    usum = reduce_wave(usum);
    if (lane == 0) {
        const float gate = Convert::template Cast<float>(Convert::template Cast<T>(gsum));
        const float up = Convert::template Cast<float>(Convert::template Cast<T>(usum));
        activation[pair * mid + channel] = Convert::template Cast<T>(gate / (1.f + expf(-gate)) * up);
    }
}

template <class T>
__global__ void down_project(const T *__restrict__ activation, const T *__restrict__ w2,
                             const int *__restrict__ local_experts, const float *__restrict__ route,
                             int width, int mid, T *__restrict__ partial) {
    const int pair = blockIdx.y;
    const int lane = threadIdx.x % kWaveSize;
    const int channel = blockIdx.x * kWaves + threadIdx.x / kWaveSize;
    if (channel >= width) return;
    const int expert = local_experts[pair];
    if (expert < 0) {
        if (lane == 0) partial[pair * width + channel] = Convert::template Cast<T>(0.f);
        return;
    }
    const auto *weights = w2 + (static_cast<size_t>(expert) * width + channel) * mid;
    const auto *input = activation + pair * mid;
    float sum = 0.f;
    for (int col = lane; col < mid; col += kWaveSize) {
        sum = fmaf(Convert::template Cast<float>(input[col]),
                   Convert::template Cast<float>(weights[col]), sum);
    }
    sum = reduce_wave(sum);
    if (lane == 0) partial[pair * width + channel] = Convert::template Cast<T>(sum * route[pair]);
}


template <class T>
__global__ void down_project_narrow(const T *__restrict__ activation, const T *__restrict__ w2,
                                    const int *__restrict__ local_experts,
                                    const float *__restrict__ route, int width, int mid,
                                    T *__restrict__ partial) {
    constexpr int kLanes = 16;
    constexpr int kOutputs = kThreads / kLanes;
    constexpr auto kMask = 0xffffffffffffffffull;
    const int pair = blockIdx.y;
    const int channel = blockIdx.x * kOutputs + threadIdx.x / kLanes;
    const int lane = threadIdx.x % kLanes;
    const int expert = local_experts[pair];
    if (expert < 0) {
        if (lane == 0) partial[static_cast<size_t>(pair) * width + channel] = Convert::template Cast<T>(0.f);
        return;
    }
    const T *weight = w2 + (static_cast<size_t>(expert) * width + channel) * mid;
    const T *input = activation + static_cast<size_t>(pair) * mid;
    float sum = 0.f;
#pragma unroll 2
    for (int i = lane; i < mid; i += kLanes) {
        sum = fmaf(Convert::template Cast<float>(input[i]),
                   Convert::template Cast<float>(weight[i]), sum);
    }
    for (int offset = kLanes / 2; offset > 0; offset /= 2) {
        sum += __shfl_down_sync(kMask, sum, offset, kLanes);
    }
    if (lane == 0) partial[static_cast<size_t>(pair) * width + channel] = Convert::template Cast<T>(sum * route[pair]);
}

template <class T>
__global__ void combine_pairs(const T *__restrict__ partial, int topk, int width,
                              T *__restrict__ output) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= width) return;
    float sum = 0.f;
    for (int rank = 0; rank < topk; ++rank) {
        sum += Convert::template Cast<float>(partial[(row * topk + rank) * width + col]);
    }
    output[row * width + col] = Convert::template Cast<T>(sum);
}

// A tile of adjacent alignment entries shares one expert. Four independent
// token accumulators reuse each weight across the active entries in that tile.
constexpr int kPrefillRows = 4;

struct ExpertTile {
    int expert = -1;
    int pairs[kPrefillRows];
};

__device__ ExpertTile load_expert_tile(const int *sorted, const int *experts, const int *total,
                                       int capacity, int num_pairs, int block_size) {
    const int start = blockIdx.y * kPrefillRows;
    const int end = min(capacity, *total);
    ExpertTile tile{};
    if (start < end) tile.expert = experts[start / block_size];
    #pragma unroll
    for (int row = 0; row < kPrefillRows; ++row) {
        const int pair = start + row < end ? sorted[start + row] : -1;
        tile.pairs[row] = pair >= 0 && pair < num_pairs ? pair : -1;
    }
    return tile;
}

template <class T>
__global__ void grouped_gate_up(const T *__restrict__ hidden, const T *__restrict__ w13,
                               const int *sorted, const int *experts, const int *total,
                               int capacity, int num_pairs, int num_experts, int block_size,
                               int width, int mid, int topk, T *__restrict__ activation) {
    const int lane = threadIdx.x % kWaveSize;
    const int channel = blockIdx.x * kWaves + threadIdx.x / kWaveSize;
    const ExpertTile tile = load_expert_tile(sorted, experts, total, capacity, num_pairs, block_size);
    if (channel >= mid || tile.expert < 0 || tile.expert >= num_experts || tile.pairs[0] < 0) return;
    const T *gate = w13 + (static_cast<size_t>(tile.expert) * 2 * mid + channel) * width;
    const T *up = gate + static_cast<size_t>(mid) * width;

    float gate_sum[kPrefillRows] = {};
    float up_sum[kPrefillRows] = {};
    for (int col = lane; col < width; col += kWaveSize) {
        const float gate_weight = Convert::template Cast<float>(gate[col]);
        const float up_weight = Convert::template Cast<float>(up[col]);
        #pragma unroll
        for (int row = 0; row < kPrefillRows; ++row) {
            const int pair = tile.pairs[row];
            if (pair >= 0) {
                const float value = Convert::template Cast<float>(hidden[(pair / topk) * width + col]);
                gate_sum[row] = fmaf(value, gate_weight, gate_sum[row]);
                up_sum[row] = fmaf(value, up_weight, up_sum[row]);
            }
        }
    }
    #pragma unroll
    for (int row = 0; row < kPrefillRows; ++row) {
        const int pair = tile.pairs[row];
        if (pair >= 0) {
            const float gate_total = reduce_wave(gate_sum[row]);
            const float up_total = reduce_wave(up_sum[row]);
            if (lane == 0) {
                const float g = Convert::template Cast<float>(Convert::template Cast<T>(gate_total));
                const float u = Convert::template Cast<float>(Convert::template Cast<T>(up_total));
                activation[pair * mid + channel] = Convert::template Cast<T>(g / (1.f + expf(-g)) * u);
            }
        }
    }
}

constexpr int kDownChannels = 4;

template <class T>
__global__ void grouped_down_project(const T *__restrict__ activation, const T *__restrict__ w2,
                                     const int *sorted, const int *experts, const int *total,
                                     int capacity, int num_pairs, int num_experts, int block_size,
                                     const float *__restrict__ route, int width, int mid,
                                     T *__restrict__ partial) {
    const int lane = threadIdx.x % kWaveSize;
    const int first_channel = (blockIdx.x * kWaves + threadIdx.x / kWaveSize) * kDownChannels;
    const ExpertTile tile = load_expert_tile(sorted, experts, total, capacity, num_pairs, block_size);
    if (first_channel >= width || tile.expert < 0 || tile.expert >= num_experts || tile.pairs[0] < 0) return;
    const auto *weights = w2 + (static_cast<size_t>(tile.expert) * width + first_channel) * mid;

    float sum[kPrefillRows][kDownChannels] = {};
    for (int col = lane; col < mid; col += kWaveSize) {
        float weight[kDownChannels];
        #pragma unroll
        for (int channel = 0; channel < kDownChannels; ++channel) {
            weight[channel] = first_channel + channel < width
                                  ? Convert::template Cast<float>(weights[channel * mid + col]) : 0.f;
        }
        #pragma unroll
        for (int row = 0; row < kPrefillRows; ++row) {
            const int pair = tile.pairs[row];
            if (pair >= 0) {
                const float value = Convert::template Cast<float>(activation[pair * mid + col]);
                #pragma unroll
                for (int channel = 0; channel < kDownChannels; ++channel) {
                    sum[row][channel] = fmaf(value, weight[channel], sum[row][channel]);
                }
            }
        }
    }
    #pragma unroll
    for (int row = 0; row < kPrefillRows; ++row) {
        const int pair = tile.pairs[row];
        if (pair >= 0) {
            #pragma unroll
            for (int channel = 0; channel < kDownChannels; ++channel) {
                const float value = reduce_wave(sum[row][channel]);
                if (lane == 0 && first_channel + channel < width) {
                    partial[pair * width + first_channel + channel] = Convert::template Cast<T>(value * route[pair]);
                }
            }
        }
    }
}

using MmacInput = short __attribute__((ext_vector_type(4)));
using MmacHalf = _Float16 __attribute__((ext_vector_type(4)));
using MmacAccumulator = float __attribute__((ext_vector_type(4)));

constexpr int kMatrixTile = 16;

template <class T>
__device__ MmacInput load_matrix_fragment(const T *input, int offset) {
    MmacInput value;
    __builtin_memcpy(&value, __builtin_assume_aligned(input + offset, 8), sizeof(value));
    return value;
}

template <class T>
__device__ MmacAccumulator accumulate_matrix(MmacInput a, MmacInput b, MmacAccumulator sum) {
#if defined(__CUDA_ARCH__) && defined(__gfx936__)
    if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        return __builtin_hcu_mmac_f32_16x16x16_bf16(a, b, sum);
    } else {
        return __builtin_hcu_mmac_f32_16x16x16_f16(
            __builtin_bit_cast(MmacHalf, a), __builtin_bit_cast(MmacHalf, b), sum);
    }
#else
    return sum;
#endif
}

// Each wave multiplies 16 routed token rows by 16 weight rows. Both
// operands use the same contiguous four-element K fragments in each lane.
template <class T, bool GateAndUp>
__global__ void expert_matrix_product(const T *__restrict__ input, const T *__restrict__ matrix,
                                      const int *sorted, const int *experts, const int *total,
                                      int capacity, int num_pairs, int num_experts, int block_size,
                                      int width, int mid, int topk, const float *route,
                                      T *__restrict__ output) {
    const int first = blockIdx.y * kMatrixTile;
    const int end = min(capacity, *total);
    if (first >= end) return;
    const int expert = experts[first / block_size];
    if (expert < 0 || expert >= num_experts) return;

    const int lane = threadIdx.x % kWaveSize;
    const int token_lane = lane % kMatrixTile;
    const int channel_group = lane / kMatrixTile;
    const int pair_idx = first + token_lane;
    const int pair = pair_idx < end ? sorted[pair_idx] : -1;
    const bool valid = pair >= 0 && pair < num_pairs;

    constexpr int kChannelTiles = GateAndUp ? 1 : 2;
    const int first_channel = (blockIdx.x * kWaves + threadIdx.x / kWaveSize)
                              * kChannelTiles * kMatrixTile;
    const int channels = GateAndUp ? mid : width;
    if (first_channel >= channels) return;
    const int k = GateAndUp ? width : mid;
    const T *weight = matrix + (static_cast<size_t>(expert) * channels * (GateAndUp ? 2 : 1)
                                + first_channel + token_lane) * k;
    const T *token = valid ? input + (GateAndUp ? pair / topk : pair) * k : nullptr;
    MmacAccumulator a{}, b{};
    for (int offset = channel_group * 4; offset < k; offset += kMatrixTile) {
        const auto x = valid ? load_matrix_fragment(token, offset) : MmacInput{};
        a = accumulate_matrix<T>(x, load_matrix_fragment(weight, offset), a);
        const int next = GateAndUp ? channels : kMatrixTile;
        b = accumulate_matrix<T>(x, load_matrix_fragment(weight + next * k, offset), b);
    }
    if (!valid) return;
    for (int i = 0; i < 4; ++i) {
        const int channel = first_channel + channel_group + 4 * i;
        if constexpr (GateAndUp) {
            const float g = Convert::template Cast<float>(Convert::template Cast<T>(static_cast<float>(a[i])));
            const float u = Convert::template Cast<float>(Convert::template Cast<T>(static_cast<float>(b[i])));
            output[pair * mid + channel] = Convert::template Cast<T>(g / (1.f + expf(-g)) * u);
        } else {
            output[pair * width + channel] = Convert::template Cast<T>(a[i] * route[pair]);
            output[pair * width + channel + kMatrixTile] = Convert::template Cast<T>(b[i] * route[pair]);
        }
    }
}

#include "vector09.cuh"
#if __has_include("split09_images.h") && __has_include("experts09_images.h")
#define INFINIOPS_Q9_MOE_AOT
#include "experts09.cuh"
#endif
template <class T>
void launch(Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
            const Tensor weights, const Tensor ids, const Tensor sorted,
            const Tensor experts, const Tensor total, size_t block_size,
            void *workspace, cudaStream_t stream) {
    const int tokens = hidden.size(0), width = hidden.size(1), mid = w2.size(2);
    const int topk = ids.size(1), num_pairs = tokens * topk, capacity = sorted.numel();
    auto *memory = static_cast<char *>(workspace);
    auto *local_experts = reinterpret_cast<int *>(memory);
    auto *activation = reinterpret_cast<T *>(memory + align16(num_pairs * sizeof(int)));
    auto *partial = activation + num_pairs * mid;
#ifdef INFINIOPS_Q9_MOE_AOT
    if (tokens<=4096 && block_size==16 && topk==8 && width==4096 && mid==192 && w13.size(0)==128 &&
        hidden.IsContiguous() && sorted.IsContiguous() && experts.IsContiguous() && weights.IsContiguous() &&
        capacity%16==0 && ((reinterpret_cast<uintptr_t>(hidden.data())|reinterpret_cast<uintptr_t>(w13.data())|
        reinterpret_cast<uintptr_t>(w2.data())|reinterpret_cast<uintptr_t>(sorted.data())|
        reinterpret_cast<uintptr_t>(experts.data())|reinterpret_cast<uintptr_t>(total.data())|
        reinterpret_cast<uintptr_t>(weights.data())|reinterpret_cast<uintptr_t>(output.data())|reinterpret_cast<uintptr_t>(activation))&15u)==0) {
        project9<T>(hidden,w13,w2,weights,sorted,experts,total,num_pairs,
                    std::min(num_pairs,capacity/16),activation,partial,stream);
        sum_top8_q9<T><<<dim3(16,tokens),128,0,stream>>>(
            partial, static_cast<T*>(output.data()));
        check(cudaGetLastError());
        return;
    }
#endif
    if (tokens<=16 && ids.IsContiguous() && hidden.IsContiguous() && width==4096 && mid==192 && topk==8 && w13.size(0)==128 &&
        ((reinterpret_cast<uintptr_t>(hidden.data())|reinterpret_cast<uintptr_t>(w13.data())|reinterpret_cast<uintptr_t>(w2.data()))&15u)==0) {
        q9_gate_up<T><<<dim3(48,num_pairs),256,0,stream>>>(
            static_cast<const T*>(hidden.data()),static_cast<const T*>(w13.data()),
            static_cast<const int*>(ids.data()),activation);
        q9_down<T><<<dim3(128,num_pairs),256,0,stream>>>(
            activation,static_cast<const T*>(w2.data()),static_cast<const int*>(ids.data()),
            static_cast<const float*>(weights.data()),partial);
        combine_pairs<T><<<dim3((width+255)/256,tokens),256,0,stream>>>(
            partial, topk, width, static_cast<T*>(output.data()));
        check(cudaGetLastError());
        return;
    }
    const auto groups = (capacity + kPrefillRows - 1) / kPrefillRows;
#if defined(INFINIOPS_HYGON_MMAC)
    const int64_t matrix_groups = (static_cast<int64_t>(capacity) + kMatrixTile - 1) / kMatrixTile;
    if (block_size % kMatrixTile == 0 && matrix_groups <= 65535
        && width % (kMatrixTile * kWaves * 2) == 0 && mid % (kMatrixTile * kWaves) == 0
        && num_pairs >= 4 * w13.size(0)) {
        check(cudaMemsetAsync(partial, 0, num_pairs * width * sizeof(T), stream));
        expert_matrix_product<T, true><<<dim3(mid / (kMatrixTile * kWaves), matrix_groups), kThreads, 0, stream>>>(
            static_cast<const T *>(hidden.data()), static_cast<const T *>(w13.data()),
            static_cast<const int *>(sorted.data()), static_cast<const int *>(experts.data()),
            static_cast<const int *>(total.data()), capacity, num_pairs, w13.size(0), block_size,
            width, mid, topk, nullptr, activation);
        expert_matrix_product<T, false><<<dim3(width / (kMatrixTile * kWaves * 2), matrix_groups), kThreads, 0, stream>>>(
            activation, static_cast<const T *>(w2.data()),
            static_cast<const int *>(sorted.data()), static_cast<const int *>(experts.data()),
            static_cast<const int *>(total.data()), capacity, num_pairs, w13.size(0), block_size,
            width, mid, topk, static_cast<const float *>(weights.data()), partial);
    } else
#endif
    if (groups <= 65535 && block_size % kPrefillRows == 0 && num_pairs >= 4 * w13.size(0)) {
        // Alignment can omit nonlocal experts. Sum missing pairs as zero.
        check(cudaMemsetAsync(partial, 0, num_pairs * width * sizeof(T), stream));
        grouped_gate_up<T><<<dim3((mid + kWaves - 1) / kWaves, groups), kThreads, 0, stream>>>(
            static_cast<const T *>(hidden.data()), static_cast<const T *>(w13.data()),
            static_cast<const int *>(sorted.data()), static_cast<const int *>(experts.data()),
            static_cast<const int *>(total.data()), capacity, num_pairs, w13.size(0), block_size,
            width, mid, topk, activation);
        grouped_down_project<T><<<dim3((width + kWaves * kDownChannels - 1) / (kWaves * kDownChannels), groups), kThreads, 0, stream>>>(
            activation, static_cast<const T *>(w2.data()), static_cast<const int *>(sorted.data()),
            static_cast<const int *>(experts.data()), static_cast<const int *>(total.data()),
            capacity, num_pairs, w13.size(0), block_size, static_cast<const float *>(weights.data()),
            width, mid, partial);
    } else {
        check(cudaMemsetAsync(local_experts, 0xff, num_pairs * sizeof(int), stream));
        map_pairs<<<(capacity + 255) / 256, 256, 0, stream>>>(
            static_cast<const int *>(sorted.data()), static_cast<const int *>(experts.data()),
            static_cast<const int *>(total.data()), capacity, num_pairs, w13.size(0),
            block_size, local_experts);
        gate_up<T><<<dim3((mid + kWaves - 1) / kWaves, num_pairs), kThreads, 0, stream>>>(
            static_cast<const T *>(hidden.data()), static_cast<const T *>(w13.data()),
            local_experts, width, mid, topk, activation);
        constexpr int kNarrowOutputs = kThreads / 16;
        if (width % kNarrowOutputs == 0 && mid % 16 == 0 && mid <= 256) {
            down_project_narrow<T><<<dim3(width / kNarrowOutputs, num_pairs), kThreads, 0, stream>>>(
                activation, static_cast<const T *>(w2.data()), local_experts,
                static_cast<const float *>(weights.data()), width, mid, partial);
        } else {
            down_project<T><<<dim3((width + kWaves - 1) / kWaves, num_pairs), kThreads, 0, stream>>>(
                activation, static_cast<const T *>(w2.data()), local_experts,
                static_cast<const float *>(weights.data()), width, mid, partial);
        }
    }
    combine_pairs<T><<<dim3((width + 255) / 256, tokens), 256, 0, stream>>>(
        partial, topk, width, static_cast<T *>(output.data()));
    check(cudaGetLastError());
}

} // namespace

size_t Operator<MoeFusedDense, Device::Type::kHygon, 0>::workspace_size_in_bytes() const {
    const size_t pairs = metadata_[1].size(0) * metadata_[5].size(1);
    return align16(pairs * sizeof(int)) + 2 * pairs * (metadata_[1].size(1) + metadata_[3].size(2));
}

void Operator<MoeFusedDense, Device::Type::kHygon, 0>::operator()(
    Tensor output, const Tensor hidden, const Tensor w13, const Tensor w2,
    const Tensor weights, const Tensor ids, const Tensor sorted,
    const Tensor experts, const Tensor total, size_t block_size,
    const std::optional<Tensor> bias1, const std::optional<Tensor> bias2) const {
    Invocation(output, hidden, w13, w2, weights, ids, sorted, experts, total, block_size, bias1, bias2);
    if (!workspace_ || workspace_size_in_bytes_ < workspace_size_in_bytes()) {
        throw std::invalid_argument("Hygon MoE requires a preallocated workspace");
    }
    auto stream = static_cast<cudaStream_t>(stream_);
    if (hidden.dtype() == DataType::kBFloat16) {
        launch<__nv_bfloat16>(output, hidden, w13, w2, weights, ids, sorted, experts, total,
                              block_size, workspace_, stream);
    } else {
        launch<__half>(output, hidden, w13, w2, weights, ids, sorted, experts, total,
                       block_size, workspace_, stream);
    }
}

} // namespace infini::ops
