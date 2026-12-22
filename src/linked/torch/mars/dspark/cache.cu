#include <hcr/hc_runtime.h>

#include <cmath>
#include <cstdint>
namespace {
using B = unsigned short;
using I = int64_t;
__device__ inline float f(B x) { return __uint_as_float(unsigned(x) << 16); }
__device__ inline B bf(float x) {
  unsigned v = __float_as_uint(x);
  return (v + 0x7fff + ((v >> 16) & 1)) >> 16;
}
template <bool maxop = false>
__device__ float reduce(float a) {
  __shared__ float tmp[256];
  int t = threadIdx.x;
  tmp[t] = a;
  __syncthreads();
  for (int s = blockDim.x / 2; s >= 32; s >>= 1) {
    if (t < s) tmp[t] = maxop ? fmaxf(tmp[t], tmp[t + s]) : tmp[t] + tmp[t + s];
    __syncthreads();
  }
  // Same reduction tree for the last 32 lanes, without five block barriers.
  if (t < 32) {
    float partial = tmp[t];
#pragma unroll
    for (int step = 16; step; step >>= 1) {
      float other = __shfl_down(partial, step, 32);
      partial = maxop ? fmaxf(partial, other) : partial + other;
    }
    if (!t) tmp[0] = partial;
  }
  __syncthreads();
  a = tmp[0];
  __syncthreads();
  return a;
}
__global__ void post(const B* x, const float* a, const float* c, const B* y,
                     B* z) {
  int j = blockIdx.x * 256 + threadIdx.x, i = blockIdx.y;
  x += i * 16384 + j;
  z += i * 16384 + j;
  c += i * 16;
  float v = f(y[i * 4096 + j]), u0 = f(x[0]), u1 = f(x[4096]), u2 = f(x[8192]),
        u3 = f(x[12288]);
  for (int h = 0; h < 4; h++)
    z[h * 4096] = bf((u0 * c[h] + u1 * c[h + 4]) +
                     (u2 * c[h + 8] + u3 * c[h + 12]) + a[i * 4 + h] * v);
}
__global__ void rope(B* x, const float* cs, int d, int heads, int sign) {
  int i = blockIdx.x, j = threadIdx.x;
  x += (i + 1) * d - 64;
  cs += i / heads * 64;
  float a = f(x[2 * j]), b = f(x[2 * j + 1]), c = cs[2 * j],
        s = cs[2 * j + 1] * sign;
  x[2 * j] = bf(a * c - b * s);
  x[2 * j + 1] = bf(a * s + b * c);
}
// Consume the strided low-rank query directly, before dynamic INT8
// quantization. The final 512 elements are reserved for the key.
__global__ void norm_query(const B* qkv, const B* scale, B* out) {
  int row = blockIdx.x, t = threadIdx.x;
  float v[4], sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[i] = f(qkv[row * 1536 + t + i * 256]);
    sum += v[i] * v[i];
  }
  float inv = rsqrtf(reduce(sum) / 1024.f + 1e-6f);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int col = t + i * 256;
    out[row * 1024 + col] = bf(v[i] * inv * f(scale[col]));
  }
}

// Normalize and rotate the eight local query heads and the shared key.
// Retain the BF16 boundary between normalization and rotation.
__global__ void norm_rope_store(B* q, const B* qkv, const B* gamma,
                                const float* cs, const I* pos, B* kv,
                                int stride, int win, int s) {
  int i = blockIdx.y, h = blockIdx.x, j = 2 * threadIdx.x;
  bool key = h == 8;
  int query = (i * 8 + h) * 512 + j;
  const B* input = key ? qkv + i * 1536 + 1024 + j : q + query;
  B* output =
      key ? kv + (i / s) * stride + (pos[i] % win) * 512 + j : q + query;
  float a = f(input[0]), b = f(input[1]);
  float inv = rsqrtf(reduce(a * a + b * b) / 512.f + 1e-6f);
  float u = f(bf(a * inv * (key ? f(gamma[j]) : 1.f)));
  float v = f(bf(b * inv * (key ? f(gamma[j + 1]) : 1.f)));
  if (j >= 448) {
    cs += i * 64 + j - 448;
    output[0] = bf(u * cs[0] - v * cs[1]);
    output[1] = bf(u * cs[1] + v * cs[0]);
  } else {
    output[0] = bf(u);
    output[1] = bf(v);
  }
}

__global__ void save(const B* x, const I* pos, const I* count, B* kv,
                     int stride, int win, int s) {
  int i = blockIdx.x, b = i / s, p = pos[i];
  if (count && i % s >= count[b]) return;
  for (int j = threadIdx.x; j < 512; j += 256)
    kv[b * stride + (p % win) * 512 + j] = x[i * 512 + j];
}
__global__ void state(const B* x, const I* pos, float* raw, int span, int w,
                      int s) {
  int i = blockIdx.x;
  for (int j = threadIdx.x; j < w; j += 256)
    raw[((i / s) * span + pos[i] % span) * w + j] = f(x[i * w + j]);
}
__global__ void pool(const float* raw, const float* ape, const I* pos, B* out,
                     int d, int r, int span, int s) {
  int i = blockIdx.x, p = pos[i], j = blockIdx.y * 64 + threadIdx.x;
  if ((p + 1) % r) return;
  int n = r == 4 ? 8 : r, w = r == 4 ? 2 * d : d;
  float hi = -INFINITY, sum = 0, y = 0;
  for (int k = 0; k < n; k++) {
    int t = p + 1 - n + k;
    if (t < 0) continue;
    int ch = j + k / r * d, offset = (i / s * span + t % span) * 2 * w + ch;
    float v = raw[offset], g = raw[offset + w] + ape[k % r * w + ch],
          m = fmaxf(g, hi);
    float a = expf(hi - m), b = expf(g - m);
    sum = sum * a + b;
    y = y * a + b * v;
    hi = m;
  }
  out[i * d + j] = bf(y / sum);
}
__device__ inline void store_pair(B first, B second, const B* g,
                                  const float* table, B* kv, int d, int r,
                                  int p, int j) {
  float a = f(first), b = f(second),
        inv = rsqrtf(reduce(a * a + b * b) / d + 1e-6f);
  a = f(bf(a * inv * f(g[j])));
  b = f(bf(b * inv * f(g[j + 1])));
  table += (p + 1 - r) * 64 + j % 64;
  float c = j < d - 64 ? 1 : table[0], u = j < d - 64 ? 0 : table[1];
  kv[j] = bf(a * c - b * u);
  kv[j + 1] = bf(a * u + b * c);
}

// For verification, source the overlap from committed history and the
// current projection. The ring has room for both, so writes to newer
// slots cannot race reads of the preceding seven tokens.
template <int D>
__global__ void verify_c4(const B* x, float* raw, const float* ape, const B* g,
                          const float* table, const I* pos, B* kv, int stride,
                          int span, int s) {
  constexpr int width = 4 * D;
  int i = blockIdx.x, b = i / s, p = pos[i], start = p - i % s;
  int lane = threadIdx.x;
  raw += b * span * width;
  for (int j = lane; j < width; j += D / 2)
    raw[(p % span) * width + j] = f(x[i * width + j]);
  if ((p + 1) % 4) return;

  B pair[2];
#pragma unroll
  for (int a = 0; a < 2; ++a) {
    float hi = -INFINITY, sum = 0, value = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      int t = p - 7 + k;
      if (t < 0) continue;
      int ch = 2 * lane + a + (k / 4) * D;
      float v, gate;
      if (t >= start) {
        int offset = (i + k - 7) * width + ch;
        v = f(x[offset]);
        gate = f(x[offset + 2 * D]);
      } else {
        int offset = (t % span) * width + ch;
        v = raw[offset];
        gate = raw[offset + 2 * D];
      }
      gate += ape[(k % 4) * 2 * D + ch];
      float m = fmaxf(gate, hi);
      float prev = expf(hi - m), curr = expf(gate - m);
      sum = sum * prev + curr;
      value = value * prev + curr * v;
      hi = m;
    }
    pair[a] = bf(value / sum);
  }
  store_pair(pair[0], pair[1], g, table, kv + b * stride + p / 4 * D, D, 4,
             p, lane * 2);
}

__global__ void compact(const B* x, const B* g, const float* table,
                        const I* pos, B* kv, int stride, int d, int r, int s) {
  int i = blockIdx.x, p = pos[i], j = 2 * threadIdx.x;
  if ((p + 1) % r) return;
  x += i * d;
  kv += (i / s) * stride + p / r * d;
  store_pair(x[j], x[j + 1], g, table, kv, d, r, p, j);
}

// Each group of 128 consecutive queries shares its sliding-window keys
// and compressed bank. The selection remains per query and per head.
__global__ void prefill_mask(const B* score, const float* sink, const I* ids,
                             B* prob, int length, int keys, int width,
                             int selected) {
  int row = blockIdx.x, token = row / 8, thread = threadIdx.x;
  int tile = (token % length) / 128;
  int batch = token / length;
  for (int col = thread; col < width; col += 256) prob[row * width + col] = 0;
  float values[3], hi = sink[row % 8];
  int columns[3];
  for (int j = 0; j < 3; j++) {
    int slot = thread + 256 * j;
    int id = slot < selected ? int(ids[token * selected + slot]) : -1;
    int src = id - batch * keys;
    int col = src < length ? src - tile * 128 + 128 : src - length + 256;
    bool valid = id >= 0 && src >= 0 && src < keys && col >= 0 && col < width;
    columns[j] = valid ? col : -1;
    values[j] =
        valid ? f(score[row * width + col]) * 0.04419417382415922f : -INFINITY;
    hi = fmaxf(hi, values[j]);
  }
  hi = reduce<true>(hi);
  float sum = 0;
  for (int j = 0; j < 3; j++) sum += (values[j] = expf(values[j] - hi));
  sum = reduce(sum) + expf(sink[row % 8] - hi);
  for (int j = 0; j < 3; j++)
    if (columns[j] >= 0) prob[row * width + columns[j]] = bf(values[j] / sum);
}
// Input is [batch, rows, heads, keys]. Preserve BF16 products and
// accumulate the 64 weighted heads as an FP32 reduction.
__global__ void aggregate(const B* scores, const B* weights, const I* pos,
                          float* out, int* lens, int start, int rows,
                          int length, int keys, bool prefill) {
  int row = blockIdx.y, j = blockIdx.x * 128 + threadIdx.x;
  int token = start + row % rows;
  if (!j) lens[row] = min(keys, int((pos[prefill ? token : row] + 1) / 4));
  if (j >= keys) return;
  weights += ((row / rows) * length + token) * 64;
  scores += row * 64 * keys + j;
  float total[8] = {};
#pragma unroll
  for (int h = 0; h < 64; h++) {
    float a = fmaxf(0.f, f(scores[h * keys]));
    total[h % 8] += f(bf(a * f(weights[h])));
  }
#pragma unroll
  for (int d = 4; d; d /= 2)
    for (int h = 0; h < d; h++) total[h] += total[h + d];
  out[row * keys + j] = total[0];
}
// Single-query decode needs only the selected compressed keys. Keep
// window columns in physical order, then gather in top-k order. Positions
// below the selection threshold still use the normal causal mask.
__global__ void gather_bank(const uint4* src, const int* picks, const I* pos,
                            uint4* dst, int stride, int win) {
  int col = blockIdx.x, b = blockIdx.y;
  int index = col;
  if (col >= win && pos[b] >= 2047)
    index = win + picks[b * 512 + col - win];
  int output = (b * (win + 512) + col) * 64 + threadIdx.x;
  dst[output] = src[b * stride + index * 64 + threadIdx.x];
}
__global__ void mask(const B* score, const float* sink, const I* pos,
                     const int* picks, B* out, int n, int s, int win, int r) {
  int i = blockIdx.x, t = threadIdx.x, p = pos[i / 8], start = p - i / 8 % s;
  for (int col = t; col < n; col += 256) out[i * n + col] = 0;
  float z[3], hi = sink[i % 8];
  int index[3];
  for (int k = 0; k < 3; k++) {
    int j = t + k * 256, a = j;
    if (j >= win && j < win + 512 && picks && p >= 2047)
      a = win + picks[i / 8 * 512 + j - win];
    bool valid = j < win && (p + win - j) % win < 128 && j <= p;
    if (r < 0)
      valid = j >= win || ((start + win - 1 - j) % win < 128 && j < start);
    else if (r > 0 && j >= win && j < win + 512)
      valid = a >= win && a < win + (p + 1) / r;
    index[k] = (valid && a >= 0 && a < n) ? a : -1;
    z[k] =
        index[k] < 0 ? -INFINITY : f(score[i * n + a]) * 0.04419417382415922f;
    hi = fmaxf(hi, z[k]);
  }
  hi = reduce<true>(hi);
  float sum = 0;
  for (int k = 0; k < 3; k++) sum += (z[k] = expf(z[k] - hi));
  sum = reduce(sum) + expf(sink[i % 8] - hi);
  for (int k = 0; k < 3; k++)
    if (index[k] >= 0) out[i * n + index[k]] = bf(z[k] / sum);
}
}  // namespace
extern "C" {
void mx_post(const void* x, const void* a, const void* c, const void* y,
             void* z, int n, unsigned long stream) {
  post<<<dim3(16, n), 256, 0, (hcStream_t)stream>>>((B*)x, (float*)a, (float*)c,
                                                    (B*)y, (B*)z);
}
void mx_rope(void* x, const void* cs, int rows, int d, int heads, int sign,
             unsigned long stream) {
  rope<<<rows, 32, 0, (hcStream_t)stream>>>((B*)x, (float*)cs, d, heads, sign);
}
void mx_norm_query(const void* qkv, const void* scale, void* out, int rows,
                   unsigned long stream) {
  norm_query<<<rows, 256, 0, (hcStream_t)stream>>>((B*)qkv, (B*)scale, (B*)out);
}

void mx_norm_rope_store(void* q, const void* qkv, const void* gamma,
                        const void* cs, const void* pos, void* kv, int stride,
                        int win, int s, int rows, unsigned long stream) {
  norm_rope_store<<<dim3(9, rows), 256, 0, (hcStream_t)stream>>>(
      (B*)q, (B*)qkv, (B*)gamma, (float*)cs, (I*)pos, (B*)kv, stride, win, s);
}
void mx_save(const void* x, const void* pos, const void* count, void* kv,
             int stride, int win, int s, int rows, unsigned long stream) {
  save<<<rows, 256, 0, (hcStream_t)stream>>>((B*)x, (I*)pos, (I*)count, (B*)kv,
                                             stride, win, s);
}
void mx_compact(const void* x, void* raw, const void* ape, const void* g,
                const void* table, const void* pos, void* kv, void* tmp,
                int stride, int d, int r, int span, int s, int rows,
                unsigned long stream) {
  if (r == 4 && s > 1 && span >= s + 7 && (d == 512 || d == 128)) {
    if (d == 512)
      verify_c4<512><<<rows, 256, 0, (hcStream_t)stream>>>(
          (B*)x, (float*)raw, (float*)ape, (B*)g, (float*)table, (I*)pos,
          (B*)kv, stride, span, s);
    else
      verify_c4<128><<<rows, 64, 0, (hcStream_t)stream>>>(
          (B*)x, (float*)raw, (float*)ape, (B*)g, (float*)table, (I*)pos,
          (B*)kv, stride, span, s);
    return;
  }
  state<<<rows, 256, 0, (hcStream_t)stream>>>((B*)x, (I*)pos, (float*)raw, span,
                                              (r == 4 ? 4 : 2) * d, s);
  pool<<<dim3(rows, d / 64), 64, 0, (hcStream_t)stream>>>(
      (float*)raw, (float*)ape, (I*)pos, (B*)tmp, d, r, span, s);
  compact<<<rows, d / 2, 0, (hcStream_t)stream>>>(
      (B*)tmp, (B*)g, (float*)table, (I*)pos, (B*)kv, stride, d, r, s);
}
void mx_prefill_mask(const void* score, const void* sink, const void* ids,
                     void* prob, int s, int keys, int width, int selected,
                     int rows, unsigned long stream) {
  prefill_mask<<<rows, 256, 0, (hcStream_t)stream>>>(
      (B*)score, (float*)sink, (I*)ids, (B*)prob, s, keys, width, selected);
}
void mx_aggregate(const void* scores, const void* weights, const void* pos,
                  void* out, void* lens, int start, int rows, int length,
                  int keys, int batch, bool prefill, unsigned long stream) {
  aggregate<<<dim3((keys + 127) / 128, batch * rows), 128, 0,
              (hcStream_t)stream>>>((B*)scores, (B*)weights, (I*)pos,
                                    (float*)out, (int*)lens, start, rows,
                                    length, keys, prefill);
}
void mx_gather_bank(const void* kv, const void* picks, const void* pos,
                    void* dst, int stride, int win, int batch, unsigned long stream) {
  gather_bank<<<dim3(win + 512, batch), 64, 0, (hcStream_t)stream>>>(
      (const uint4*)kv, (const int*)picks, (const I*)pos,
      (uint4*)dst, stride / 8, win);
}
void mx_mask(const void* score, const void* sink, const void* pos,
             const void* picks, void* out, int n, int s, int win, int r,
             int rows, unsigned long stream) {
  mask<<<rows, 256, 0, (hcStream_t)stream>>>(
      (B*)score, (float*)sink, (I*)pos, (int*)picks, (B*)out, n, s, win, r);
}
}
