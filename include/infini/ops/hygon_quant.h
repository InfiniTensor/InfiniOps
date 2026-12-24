#pragma once

// Optional HCU provider. Device pointers, contiguous row-major. The caller owns
// all weight storage. Return null on success or a thread-local error message on
// failure.
extern "C" {
const char* infiniops_hcu_w8a8(int device, void* stream, int m, int k, int n,
                               const void* x, const void* w, const void* scale,
                               void* y);

// x BF16[M,H], ids I32[M,K] global distinct top-K, prob F32[M,K].
// HIPC w13/w2 I8[E,N/32,D*16] with F32[E,N,1] channel scales.
// Optional shared I8[3,I*H] gate/up/down with concatenated F32 scales.
// Writes this shard's weighted sum to y F32[M,H] without a collective.
const char* infiniops_hcu_w4a8_moe(int device, void* stream, int m, int h,
                                   int i, int k, int e, int first, int expected,
                                   float limit, const void* x, const void* ids,
                                   const void* prob, const void* w13,
                                   const void* s13, const void* w2,
                                   const void* s2, const void* shared,
                                   const void* shared_scales, void* y);
}
