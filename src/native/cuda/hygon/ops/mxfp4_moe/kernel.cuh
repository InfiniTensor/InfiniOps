#pragma once
#include "native/cuda/hygon/ops/block_fake_quant/kernel.cuh"

namespace infini::ops::mxfp4_moe {
using B = __nv_bfloat16;
using Cast = Caster<Device::Type::kHygon>;
struct Experts {
  const uint8_t *data, *scales;
  const B* shared;
  const int* ids;
  const float* weights;
  int first, count, topk, hidden, intermediate;

  __device__ int routes() const { return topk + (shared != nullptr); }
  __device__ int expert(int64_t t, int r) const {
    if (r == topk) return count;
    const int id = ids[t * topk + r];
    return id < first || id >= first + count ? -1 : id - first;
  }

  // Each subgroup owns one output. Decode only the local routes and
  // multiply in FP32 without materializing expert matrices.
  __device__ float dot(const B* x, int e, int matrix, int row,
                       int width) const {
    int lane = threadIdx.x % 32;
    int64_t base =
        int64_t(matrix) * hidden * intermediate + int64_t(row) * width;
    float acc = 0;
    if (e == count) {
      for (int64_t j = lane; j < width; j += 32)
        acc += Cast::Cast<float>(x[j]) * Cast::Cast<float>(shared[base + j]);
    } else {
      base += int64_t(e) * 3 * hidden * intermediate;
      for (int64_t j = lane; j < width; j += 32) {
        uint8_t code = data[(base + j) / 2];
        float w = fp4_rows::Decode<32>((j & 1) ? code >> 4 : code & 15,
                                       scales[(base + j) / 32]);
        acc += Cast::Cast<float>(x[j]) * w;
      }
    }
    for (int d = 16; d; d /= 2) acc += __shfl_xor(acc, d, 32);
    return Cast::Cast<float>(Cast::Cast<B>(acc));
  }
};

static __global__ void GateUp(Experts a, const B* x, B* mid, int64_t total,
                              float limit) {
  for (int64_t i = int64_t(blockIdx.x) * 8 + threadIdx.x / 32; i < total;
       i += int64_t(gridDim.x) * 8) {
    int64_t route = i / a.intermediate, t = route / a.routes();
    int r = route % a.routes(), e = a.expert(t, r), row = i % a.intermediate;
    float v = 0;
    if (e >= 0) {
      float g = fminf(a.dot(x + t * a.hidden, e, 0, row, a.hidden), limit);
      float u = fminf(
          fmaxf(a.dot(x + t * a.hidden, e, 1, row, a.hidden), -limit), limit);
      float weight = r == a.topk ? 1.f : a.weights[t * a.topk + r];
      v = g / (1.f + expf(-g)) * u * weight;
    }
    if (threadIdx.x % 32 == 0) mid[i] = Cast::Cast<B>(v);
  }
}

static __global__ void Down(Experts a, const B* mid, float* out,
                            int64_t total) {
  for (int64_t i = int64_t(blockIdx.x) * 8 + threadIdx.x / 32; i < total;
       i += int64_t(gridDim.x) * 8) {
    int64_t t = i / a.hidden;
    float sum = 0;
    for (int r = 0; r < a.routes(); r++) {
      int e = a.expert(t, r);
      if (e >= 0)
        sum += a.dot(mid + (t * a.routes() + r) * a.intermediate, e, 2,
                     i % a.hidden, a.intermediate);
    }
    if (threadIdx.x % 32 == 0) out[i] = sum;
  }
}
}  // namespace infini::ops::mxfp4_moe
