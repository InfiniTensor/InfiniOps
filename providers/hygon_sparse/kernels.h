#pragma once
#include <hip/hip_runtime.h>

void gather_index(hipStream_t stream, int rows, int width, int groups, int cols,
                  int size, int pool, const uint8_t* keys, const int* pages,
                  const int* requests, const int* lengths, int* starts,
                  int* ends, int* maxima, void* data, int* scales);
void mask_holes(hipStream_t stream, int rows, int width, int cols, int size,
                int pool, const int* pages, const int* requests,
                const int* ends, const int* starts, float* scores);
void gather_unique(hipStream_t stream, int rows, int count, int local, int k,
                   int pool, const int* ids, const uint8_t* packed, int* owners,
                   int* joint, void* bank);
