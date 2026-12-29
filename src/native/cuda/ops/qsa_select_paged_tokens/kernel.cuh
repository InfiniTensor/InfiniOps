#pragma once

#include "base/qsa_common.h"

namespace infini::ops::qsa_index {

using namespace qsa;

// An unfinished group uses its first three physical KV slots for raw K.
// The final slot holds the pooled key. The first slot also records M-RoPE
// coordinates so a group can straddle a prefill/decode or chunk boundary.
struct Pages {
  const int* lengths;

  const int* offsets;

  const int* table;

  int stride, page, batch, tokens;

  __device__ int request(int t) const {
    if (batch == tokens) return t;
    int l = 0, r = batch;
    while (l + 1 < r) {
      int m = (l + r) / 2;
      if (offsets[m] <= t)
        l = m;
      else
        r = m;
    }
    return l;
  }

  __device__ int slot(int b, int p) const {
    return table[b * stride + p / page] * page + p % page;
  }
};

template <typename B>
__device__ inline void norm(float& x, float& y, float& z, float& w,
                            const B* scale, float eps) {
  int i = threadIdx.x % 32;
  float sum = x * x + y * y + z * z + w * w;
  for (int d = 16; d; d >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, d);
  float r = rsqrtf(sum / kIndexDim + eps);
  x = float(B(x * r * (1.f + float(scale[i]))));
  y = float(B(y * r * (1.f + float(scale[i + 32]))));
  z = float(B(z * r * (1.f + float(scale[i + 64]))));
  w = float(B(w * r * (1.f + float(scale[i + 96]))));
}

template <typename B>
__device__ inline void rotate(float& x, float& y, int p, float theta) {
  float s, c;
  sincosf(float(p) / powf(theta, (threadIdx.x % 32) / 32.f), &s, &c);
  float a = x;
  x = float(B(B(a * float(B(c))) - B(y * float(B(s)))));
  y = float(B(B(y * float(B(c))) + B(a * float(B(s)))));
}

template <typename B>
__device__ inline void prepare_impl(const B* proj, const B* weight,
                                    const int64_t* pos, int pitch,
                                    const int64_t* slots, B* cache, int n,
                                    float eps, float theta) {
  int t = blockIdx.x * 4 + threadIdx.x / 32, i = threadIdx.x % 32;
  if (t >= n || slots[t] < 0) return;
  int64_t slot = slots[t];
  B* out = cache + kCacheStride * slot;
  const B* k = proj + t * kProjection + kKeyOffset;
  if (slot % kGroup != kGroup - 1) {
    for (int d = i; d < kIndexDim; d += 32) out[d] = k[d];
    if (slot % kGroup == 0 && i < 3)
      reinterpret_cast<int*>(out + kIndexDim)[i] = pos[i * pitch + t];
    return;
  }
  // Never consume a value another CTA is currently producing.
  float a[4] = {};
#pragma unroll
  for (int j = 0; j < kGroup; ++j) {
    const B* src = t >= j && slots[t - j] == slot - j ? k - j * kProjection
                                                      : out - j * kCacheStride;
    for (int d = 0; d < 4; ++d) a[d] += float(src[i + 32 * d]);
  }
  for (float& x : a) x = float(B(x / kGroup));
  norm(a[0], a[1], a[2], a[3], weight, eps);
  // Interleave temporal, height and width frequencies (11, 11, 10).
  int axis = i % 3;
  constexpr int back = kGroup - 1;
  int p =
      t >= back && slots[t - back] == slot - back
          ? pos[axis * pitch + t - back]
          : reinterpret_cast<int*>(out - back * kCacheStride + kIndexDim)[axis];
  rotate<B>(a[0], a[1], p, theta);
  for (int d = 0; d < 4; ++d) out[i + 32 * d] = B(a[d]);
}

template <typename B>
__device__ inline void score_keys_impl(const B* proj, const B* weight,
                                       const int64_t* pos, int pitch,
                                       Pages pages, const B* cache,
                                       float* scores, int width, float eps,
                                       float theta) {
  int t = blockIdx.x, b = pages.request(t), tid = threadIdx.x, i = tid % 32;
  int n = pages.lengths[b] -
          (pages.tokens == pages.batch ? 0 : pages.offsets[b + 1] - t - 1);
  int count = n / kGroup;
  if (count > width) return;
  if (count <= kGroups || blockIdx.y * 16 >= count) return;
  __shared__ float q[kIndexHeads][kIndexDim];

  if (tid < kIndexDim) {
    int h = tid / 32;
    const B* src = proj + t * kProjection + h * kIndexDim + i;
    float x = src[0], y = src[32], z = src[64], w = src[96];
    norm(x, y, z, w, weight, eps);
    rotate<B>(x, y, pos[(i % 3) * pitch + t], theta);
    q[h][i] = x;
    q[h][i + 32] = y;
    q[h][i + 64] = z;
    q[h][i + 96] = w;
  }

  __syncthreads();
  float* s = scores + size_t(t) * width;
  for (int g = blockIdx.y * 16 + tid / 16; g < count; g += gridDim.y * 16) {
    const B* k =
        cache + size_t(pages.slot(b, kGroup * g + kGroup - 1)) * kCacheStride;
    uint4 vec = reinterpret_cast<const uint4*>(k)[tid % 16];
    float score = 0;
#pragma unroll
    for (int h = 0; h < kIndexHeads; ++h) {
      float dot = 0;
      for (int d = 0; d < 8; ++d)
        dot += float(reinterpret_cast<B*>(&vec)[d]) * q[h][(tid % 16) * 8 + d];
      for (int d = 8; d; d >>= 1)
        dot += __shfl_xor_sync(__activemask(), dot, d, 16);
      score += fmaxf(0.f, dot);
    }
    if (tid % 16 == 0) s[g] = score;
  }
}

// Use the same threshold and chronological tie rule for both output layouts.
template <bool physical, typename Scan>
__device__ void select_groups(Pages pages, int b, int count, const float* s,
                              int* row) {
  int tid = threadIdx.x;
  if (count <= kGroups) {
    for (int g = tid; g < count; g += 256)
      row[g] = physical ? pages.slot(b, kGroup * g) : g;
    return;
  }

  __shared__ typename Scan::TempStorage temp;
  __shared__ int bins[256], prefix, need;
  if (!tid) {
    prefix = 0;
    need = kGroups;
  }
  unsigned mask = 0;
  for (int shift = 24; shift >= 0; shift -= 8) {
    bins[tid] = 0;
    __syncthreads();
    for (int g = tid; g < count; g += 256) {
      unsigned v = __float_as_uint(s[g]);
      if ((v & mask) == prefix) atomicAdd(bins + 255 - ((v >> shift) & 255), 1);
    }
    __syncthreads();
    int before, hist = bins[tid], rank = need;
    Scan(temp).ExclusiveSum(hist, before);
    __syncthreads();
    if (before < rank && before + hist >= rank) {
      prefix |= (255 - tid) << shift;
      need = rank - before;
    }
    mask |= 255u << shift;
    __syncthreads();
  }
  // Keep ties in chronological order. Scan both ranks in one collective.
  int offset = 0, left = need;
  for (int start = 0; start < count; start += 256) {
    int g = start + tid;
    unsigned v = g < count ? __float_as_uint(s[g]) : 0;
    int flag = (g < count && v > prefix) * 65536 + (g < count && v == prefix);
    int before, total;
    Scan(temp).ExclusiveSum(flag, before, total);
    int dst = offset + (before >> 16) + min(left, before & 65535);
    if (flag == 65536 || (flag == 1 && (before & 65535) < left))
      row[dst] = physical ? pages.slot(b, kGroup * g) : g;
    offset += (total >> 16) + min(left, total & 65535);
    left = max(0, left - (total & 65535));
    __syncthreads();
    if (offset == kGroups) break;
  }
}

template <typename Scan>
__device__ inline void choose_impl(Pages pages, const float* scores, int width,
                                   int* ids) {
  int t = blockIdx.x, b = pages.request(t), tid = threadIdx.x;
  int n = pages.lengths[b] -
          (pages.tokens == pages.batch ? 0 : pages.offsets[b + 1] - t - 1);
  int count = n / kGroup;
  int* row = ids + t * kPackedWidth;
  if (tid == 0) {
    row[kCountSlot] = min(kGroups, count) * kGroup + n % kGroup;
    row[kTailSlot] = n % kGroup ? pages.slot(b, n / kGroup * kGroup) : 0;
  }
  if (count > width) {
    if (!tid) row[kCountSlot] = 0;
    return;
  }
  select_groups<true, Scan>(pages, b, count, scores + size_t(t) * width, row);
}

// The public contract starts with normalized queries and compressed keys.
// One block owns a row. Scores never escape this invocation.
template <typename B, typename Scan>
__device__ inline void select_logical_impl(const B* q, const B* cache,
                                           const int* table, const int* req,
                                           const int* positions,
                                           const int* lengths, int batch,
                                           int stride, int pages, int page,
                                           int width, int warps, int* out) {
  extern __shared__ float scores[];
  __shared__ int groups[kGroups];
  int t = blockIdx.x, tid = threadIdx.x, b = req[t], lane = tid % 32;
  int length = b >= 0 && b < batch ? max(0, lengths[b]) : 0;
  int pos = positions[t];
  int complete = pos < 0 ? 0 : pos / kGroup + (pos % kGroup == kGroup - 1);
  int count = min(width, min(complete, length / kGroup));
  if (count > kGroups && tid / 32 < warps) {
    for (int g = tid / 32; g < count; g += warps) {
      int block = table[b * stride + g / page];
      float sum = 0;
      if (block >= 0 && block < pages) {
        const B* key = cache + (size_t(block) * page + g % page) * kIndexDim;
        for (int h = 0; h < kIndexHeads; ++h) {
          float dot = 0;
          for (int i = lane; i < kIndexDim; i += 32)
            dot = fmaf(float(q[(t * kIndexHeads + h) * kIndexDim + i]),
                       float(key[i]), dot);
          for (int d = 16; d; d >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, d);
          sum += fmaxf(0.f, dot);
        }
      }
      if (!lane) scores[g] = sum;
    }
  }
  __syncthreads();
  select_groups<false, Scan>({}, b, count, scores, groups);
  __syncthreads();
  int expanded = min(kGroups, count) * kGroup;
  for (int i = tid; i < kLogicalWidth; i += 256) {
    int64_t token = i < expanded ? groups[i / kGroup] * kGroup + i % kGroup
                                 : int64_t(complete) * kGroup + i - expanded;
    out[size_t(t) * kLogicalWidth + i] =
        token < length && token <= pos &&
                (i < expanded || i - expanded < (pos % kGroup + 1) % kGroup)
            ? int(token)
            : -1;
  }
}

}  // namespace infini::ops::qsa_index
