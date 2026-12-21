#pragma once
#include <cfloat>

#include "native/cuda/mars/caster.cuh"
namespace infini::ops {
namespace {
// Each lane owns four experts. Preserve the reduction order of the generic
// block kernel and select on the actual probabilities, including tie breaks.
__global__ void Router128(const __hpcc_bfloat16* x, float* w, int* ids,
                          int* scratch, int n, bool normalize) {
  const int row = blockIdx.x, lane = threadIdx.x;
  float prob[4];
  float largest = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    prob[i] = __bfloat162float(x[row * 128 + lane + i * 32]);
    largest = fmaxf(largest, prob[i]);
  }
#pragma unroll
  for (int d = 16; d; d >>= 1)
    largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, d, 32));
#pragma unroll
  for (int i = 0; i < 4; i++) prob[i] = expf(prob[i] - largest);
  float sum = (prob[0] + prob[2]) + (prob[1] + prob[3]);
#pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d, 32);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    prob[i] /= sum;
    if (!isfinite(prob[i])) prob[i] = 0;
  }
  float denom = 0, out = 0;
  int index = 0;
#pragma unroll
  for (int k = 0; k < 8; k++) {
    float best = prob[0];
    int id = lane;
#pragma unroll
    for (int j = 1; j < 4; j++) {
      if (prob[j] > best) {
        best = prob[j];
        id = lane + j * 32;
      }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) {
      float other = __shfl_xor_sync(0xffffffffu, best, d, 32);
      int next = __shfl_xor_sync(0xffffffffu, id, d, 32);
      if (other > best || (other == best && next < id)) {
        best = other;
        id = next;
      }
    }
    if (lane == k) {
      out = best;
      index = id;
    }
    denom += best;
#pragma unroll
    for (int j = 0; j < 4; j++)
      if (lane + j * 32 == id) prob[j] = -1;
  }
  if (lane < 8) {
    w[row * 8 + lane] = out * (normalize && denom > 0 ? 1.f / denom : 1.f);
    ids[row * 8 + lane] = index;
    scratch[row * 8 + lane] = lane * n + row;
  }
}
// Short batches benefit from computing all ranks in parallel. Four groups
// compare each candidate to 32 experts each, using the same probability
// reduction and ascending index tie break as Router128.
__global__ void Rank128(const __hpcc_bfloat16* x, float* w, int* ids,
                        int* scratch, int n, bool normalize) {
  const int row = blockIdx.x, t = threadIdx.x, lane = t & 127, part = t / 128;
  __shared__ float all[128], chosen[8];
  __shared__ int index[8];
  if (t < 32) {
    float p[4], largest = -FLT_MAX;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      p[j] = __bfloat162float(x[row * 128 + t + 32 * j]);
      largest = fmaxf(largest, p[j]);
    }
#pragma unroll
    for (int j = 16; j; j >>= 1)
      largest = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, j, 32));
#pragma unroll
    for (int j = 0; j < 4; j++) p[j] = expf(p[j] - largest);
    float sum = (p[0] + p[2]) + (p[1] + p[3]);
#pragma unroll
    for (int j = 16; j; j >>= 1)
      sum += __shfl_xor_sync(0xffffffffu, sum, j, 32);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      p[j] /= sum;
      all[t + 32 * j] = isfinite(p[j]) ? p[j] : 0;
    }
  }
  __syncthreads();
  __shared__ int ranks[4][128];
  float mine = all[lane];
  int rank = 0;
#pragma unroll
  for (int j = 0; j < 32; j++) {
    int i = part * 32 + j;
    rank += (all[i] > mine || (i < lane && all[i] == mine));
  }
  ranks[part][lane] = rank;
  __syncthreads();
  if (t < 128) rank = ranks[0][t] + ranks[1][t] + ranks[2][t] + ranks[3][t];
  if (t < 128 && rank < 8) {
    chosen[rank] = mine;
    index[rank] = t;
  }
  __syncthreads();
  if (t < 8) {
    float denom = 0;
#pragma unroll
    for (int j = 0; j < 8; j++) denom += chosen[j];
    w[row * 8 + t] = chosen[t] * (normalize && denom > 0 ? 1.f / denom : 1.f);
    ids[row * 8 + t] = index[t];
    scratch[row * 8 + t] = t * n + row;
  }
}
}  // namespace
}  // namespace infini::ops
