#pragma once

#include <cstdint>

enum class HcuLogitsType { F32, F16, BF16 };

struct HcuSampleRow {
  int64_t index;
  float temperature;
  float top_p;
  int top_k;
  float uniform;
};

// logits: contiguous device [positions, vocab]. rows: host [batch].
// Writes device I64[batch] ids on stream. Optional host scores:
// [batch, 3 + candidates] = selected logprob before truncation, selected
// logprob after truncation, support size, then sorted pre-truncation logprobs.
// candidate_ids: host I32[batch, candidates]. No score copy if scores is null.
extern "C" const char* infiniops_hcu_sample_v1(
    int device, void* stream, HcuLogitsType dtype, const void* logits,
    int64_t positions, int vocab, int batch, const HcuSampleRow* rows,
    int64_t* ids, int candidates, float* scores, int32_t* candidate_ids);

// Same layout. Score destinations must be pinned and remain live until stream
// completion. The caller must wait before reading them.
extern "C" const char* infiniops_hcu_sample_async_v1(
    int device, void* stream, HcuLogitsType dtype, const void* logits,
    int64_t positions, int vocab, int batch, const HcuSampleRow* rows,
    int64_t* ids, int candidates, float* scores, int32_t* candidate_ids);
