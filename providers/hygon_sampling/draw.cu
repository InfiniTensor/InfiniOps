#include <hip/hip_runtime.h>

#include <stdexcept>

#include "draw.h"

namespace {
constexpr int kThreads = 256;
constexpr int kItems = kDrawTile / kThreads;

// Keep the reduction tree for inverse-CDF descent. Use the same grouping for
// both passes so a draw near 1 never selects padding or an empty tile.
template <class T>
__device__ T reduce(T* tree, T mass) {
  int t = threadIdx.x;
  tree[kThreads + t] = mass;
  for (int n = kThreads / 2; n; n >>= 1) {
    __syncthreads();
    if (t < n) {
      int i = n + t;
      tree[i] = tree[2 * i] + tree[2 * i + 1];
    }
  }
  __syncthreads();
  return tree[1];
}

template <class T>
__device__ int descend(const T* tree, T& u) {
  int i = 1;
  while (i < kThreads) {
    i *= 2;
    if (u >= tree[i] && tree[i + 1] > 0) {
      u -= tree[i];
      ++i;
    }
  }
  return i - kThreads;
}

__device__ float token_mass(const float* x, int n, float* weights) {
  const int start = threadIdx.x * kItems;
  float sum = 0;
#pragma unroll
  for (int i = 0; i < kItems; ++i) {
    weights[i] = start + i < n ? expf(x[start + i]) : 0;
    sum += weights[i];
  }
  return sum;
}

__global__ void tile_sums(const float* x, int vocab, int tiles, float* sums) {
  __shared__ float tree[kThreads * 2];
  int start = (blockIdx.x % tiles) * kDrawTile;
  float weights[kItems];
  float mass = token_mass(x + size_t(blockIdx.x / tiles) * vocab + start,
                          vocab - start, weights);
  float sum = reduce(tree, mass);
  if (!threadIdx.x) sums[blockIdx.x] = sum;
  return;
}

__global__ void select_token(const float* x, int vocab, int tiles,
                             const float* params, const float* sums,
                             int64_t* ids, float* report) {
  __shared__ float tree[kThreads * 2];
  // One tile spans only a tiny fraction of the total. FP32 rounding of
  // the global CDF can otherwise move a near-boundary draw by a token.
  __shared__ double groups[kThreads * 2];
  __shared__ int tile, lane;
  __shared__ float target;
  int row = blockIdx.x;
  sums += size_t(row) * tiles;
  x += size_t(row) * vocab;
  int group = (tiles + kThreads - 1) / kThreads;
  int begin = threadIdx.x * group;
  double mass = 0;
  for (int i = begin; i < min(begin + group, tiles); ++i) mass += sums[i];
  double total = reduce(groups, mass);
  if (!threadIdx.x) {
    double u = params[4 * row + 3] * total;
    int first = descend(groups, u) * group;
    tile = first;
    target = u;
    for (int i = first; i < min(first + group, tiles); ++i) {
      if (sums[i] > 0) {
        tile = i;
        target = u;
        if (u < sums[i]) break;
        u -= sums[i];
      }
    }
  }
  __syncthreads();
  int base = tile * kDrawTile;
  float weights[kItems];
  reduce(tree, token_mass(x + base, vocab - base, weights));
  if (!threadIdx.x) {
    float u = target;
    lane = descend(tree, u);
    target = u;
  }
  __syncthreads();
  if (threadIdx.x == lane) {
    float u = target;
    int id = base + lane * kItems;
    for (int j = 0; j < kItems; ++j) {
      if (weights[j] > 0) {
        id = base + lane * kItems + j;
        if (u < weights[j]) break;
        u -= weights[j];
      }
    }
    ids[row] = id;
    if (report) {
      float lp = x[id] - logf(total);
      report[3 * row] = lp;
      report[3 * row + 1] = lp;
      report[3 * row + 2] = float(vocab);
    }
  }
  return;
}
__global__ void pack_scores(const float* x, const float* sorted,
                            const int64_t* order, const int64_t* ids,
                            const float* total, const int64_t* count, int vocab,
                            int tiles, int candidates, const float* sums,
                            float* report, int32_t* top) {
  __shared__ float tree[2 * kThreads];
  int row = blockIdx.x;
  size_t base = size_t(row) * vocab;
  float mass = 0;
  for (int i = threadIdx.x; i < tiles; i += kThreads)
    mass += sums[size_t(row) * tiles + i];
  float log_z = logf(reduce(tree, mass));
  report += size_t(row) * (3 + candidates);
  if (!threadIdx.x) {
    float selected = x[base + ids[row]];
    report[0] = selected - log_z;
    report[1] = count[row] == vocab ? report[0] : selected - logf(total[row]);
    report[2] = float(count[row]);
  }
  for (int i = threadIdx.x; i < candidates; i += kThreads) {
    top[size_t(row) * candidates + i] = int32_t(order[base + i]);
    report[3 + i] = sorted[base + i] - log_z;
  }
  return;
}
}  // namespace

void draw_unfiltered(void* stream, const float* logits, const float* params,
                     int batch, int vocab, float* sums, int64_t* ids,
                     float* report) {
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  int tiles = 1 + (vocab - 1) / kDrawTile;
  tile_sums<<<tiles * batch, kThreads, 0, s>>>(logits, vocab, tiles, sums);
  select_token<<<batch, kThreads, 0, s>>>(logits, vocab, tiles, params, sums,
                                          ids, report);
  auto error = hipGetLastError();
  if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}

void score_filtered(void* stream, const float* logits, const float* sorted,
                    const int64_t* order, const int64_t* ids,
                    const float* total, const int64_t* count, int batch,
                    int vocab, int candidates, float* sums, float* report,
                    int32_t* top) {
  hipStream_t s = reinterpret_cast<hipStream_t>(stream);
  int tiles = 1 + (vocab - 1) / kDrawTile;
  tile_sums<<<tiles * batch, kThreads, 0, s>>>(logits, vocab, tiles, sums);
  pack_scores<<<batch, kThreads, 0, s>>>(logits, sorted, order, ids, total,
                                         count, vocab, tiles, candidates, sums,
                                         report, top);
  auto error = hipGetLastError();
  if (error != hipSuccess) throw std::runtime_error(hipGetErrorString(error));
}
