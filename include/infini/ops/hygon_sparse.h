#pragma once
#include <cstdint>

// Optional HCU provider for eager calls on an externally owned HIP stream.
// All buffers are contiguous and on device. Errors live until the next call
// on this thread. FP4 index rows: 64 E2M1 bytes followed by 4 UE8M0 scales.
extern "C" const char* infiniops_hcu_index_logits(
    int device, void* stream, int rows, int heads, int width, int groups,
    int cols, int page_size, int pool, const void* q, const void* weights,
    const uint8_t* keys, const int* pages, const int* requests,
    const int* lengths, float* logits);

// Optional extension: ascending candidate block IDs [rows, blocks], -1 for
// padding. Return [rows, blocks * block_size] in publisher order. width is
// the aligned live key span, not the output stride.
#define INFINIOPS_HCU_CANDIDATE_LOGITS 1
extern "C" const char* infiniops_hcu_candidate_logits(
    int device, void* stream, int rows, int heads, int width, int groups,
    int cols, int page_size, int pool, const void* q, const void* weights,
    const uint8_t* keys, const int* pages, const int* requests,
    const int* lengths, const int* ids, int blocks, int block_size,
    float* logits);

// q/out BF16 [rows, heads, 512], bank BF16 [local + rows*k, 1, 512].
// The last k columns of joint are rebound to unique gathered KV rows.
// Set k=0 for local-only attention. No tensor ownership is transferred.
extern "C" const char* infiniops_hcu_sparse_prefill(
    int device, void* stream, int rows, int heads, int count, int local, int k,
    int pool, const void* q, void* bank, int* joint, const int* physical,
    const uint8_t* packed, const float* sink, void* out);
