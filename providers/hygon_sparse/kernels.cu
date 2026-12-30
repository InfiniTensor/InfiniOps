#include "kernels.cuh"
#include "kernels.h"

void gather_index(hipStream_t stream, int rows, int width, int groups, int cols,
                  int size, int pool, const uint8_t* keys, const int* pages,
                  const int* requests, const int* lengths, int* starts,
                  int* ends, int* maxima, void* data, int* scales) {
  bounds<<<(rows + 255) / 256, 256, 0, stream>>>(rows, width, groups, requests,
                                                 lengths, starts, ends, maxima);
  gather<<<dim3((width + 15) / 16, groups), 256, 0, stream>>>(
      width, cols, size, pool, reinterpret_cast<const uint32_t*>(keys), pages,
      maxima, static_cast<uint32_t*>(data), scales);
}
void mask_holes(hipStream_t stream, int rows, int width, int cols, int size,
                int pool, const int* pages, const int* requests,
                const int* ends, const int* starts, float* scores) {
  mask<<<dim3((width + 255) / 256, rows), 256, 0, stream>>>(
      width, cols, size, pool, pages, requests, ends, starts, scores);
}
void compact_scores(hipStream_t stream, int rows, int width, int cols, int size,
                    int pool, const int* pages, const int* requests,
                    const int* ends, const int* starts, const int* ids,
                    int blocks, int block_size, const float* scores,
                    int64_t stride, float* out) {
  compact<<<dim3((blocks * block_size + 255) / 256, rows), 256, 0, stream>>>(
      width, cols, size, pool, pages, requests, ends, starts, ids, blocks,
      block_size, scores, stride, out);
}

void gather_unique(hipStream_t stream, int rows, int count, int local, int k,
                   int pool, const int* ids, const uint8_t* packed, int* owners,
                   int* joint, void* bank) {
  int n = rows * k;
  remap<<<(n + 255) / 256, 256, 0, stream>>>(n, count, local, k, pool, ids,
                                             owners, joint);
  unpack<<<(n + 3) / 4, 256, 0, stream>>>(
      n, pool, ids, owners, packed,
      static_cast<hip_bfloat16*>(bank) + int64_t(local) * 512);
}
