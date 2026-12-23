#include "kernel_operator.h"

extern "C" __global__ __aicore__ void speculative_greedy_sample(
    GM_ADDR tokens, GM_ADDR valid_counts, GM_ADDR draft, GM_ADDR target,
    GM_ADDR bonus, int64_t requests, int64_t draft_stride,
    int64_t target_stride, int64_t bonus_stride) {
  AscendC::GlobalTensor<int64_t> output, proposal, verified, extra;

  AscendC::GlobalTensor<int32_t> counts;

  output.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tokens));

  counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(valid_counts));

  proposal.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(draft));

  verified.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(target));

  extra.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(bonus));

  // One core owns the full output so adjacent scalar stores never share cache
  // lines across cores. Speculative batches are small.
  for (int64_t i = 0; i < requests; ++i) {
    const int64_t proposed = proposal.GetValue(i * draft_stride);
    const int64_t token = verified.GetValue(i * target_stride);
    const bool accepted = proposed >= 0 && proposed == token;
    output.SetValue(i * 2, token);
    output.SetValue(i * 2 + 1,
                    accepted ? extra.GetValue(i * bonus_stride) : -1);
    counts.SetValue(i, accepted ? 2 : 1);
  }
}

extern "C" __global__ __aicore__ void speculative_prepare_inputs(
    GM_ADDR indices, GM_ADDR rejected, GM_ADDR cumulative_drafts,
    GM_ADDR valid_counts, GM_ADDR query_offsets, int64_t requests) {
  AscendC::GlobalTensor<int32_t> selected, rejected_counts, drafts, counts,
      offsets;

  selected.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(indices));

  rejected_counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(rejected));

  drafts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(cumulative_drafts));

  counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(valid_counts));

  offsets.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(query_offsets));

  int32_t previous = 0;

  for (int64_t i = 0; i < requests; ++i) {
    const int32_t cumulative = drafts.GetValue(i);
    const int32_t count = cumulative - previous;
    const int32_t rejected_count =
        count > 0 ? count + 1 - counts.GetValue(i) : 0;
    rejected_counts.SetValue(i, rejected_count);
    selected.SetValue(i, offsets.GetValue(i + 1) - 1 - rejected_count);
    previous = cumulative;
  }
}

extern "C" __global__ __aicore__ void speculative_mask_rejected_slots(
    GM_ADDR output, GM_ADDR slots, GM_ADDR accepted_counts, int64_t requests) {
  AscendC::GlobalTensor<int64_t> masked, original;

  AscendC::GlobalTensor<int32_t> counts;

  masked.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(output));

  original.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(slots));

  counts.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(accepted_counts));

  for (int64_t row = 0; row < requests; ++row) {
    const int64_t offset = row * 2;
    masked.SetValue(offset, original.GetValue(offset));
    masked.SetValue(offset + 1, counts.GetValue(row) == 2
                                    ? original.GetValue(offset + 1)
                                    : -1);
  }
}
