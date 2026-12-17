// State updates reuse KvCompressInfinilm, adapted from InfiniCore
// f16d6bb0fcc244cc4b393004551c318f62331d79. MIT: LICENSES/InfiniCore-MIT.txt.
#include "kernel.cuh"

namespace infini::ops::moore_kv_compress_commit_infinilm_detail {

__global__ void Commit(Batch batch) {
  const auto state = batch.states[blockIdx.y];
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const auto rows = state.ratio * (state.ratio == 4 ? 2 : 1);
  if (i >= rows * state.width) return;
  const auto row = i / state.width, d = i % state.width;
  const auto slot = row % state.ratio;
  int64_t prefix = *state.accepted;
  auto saved_row = row;
  if (state.ratio == 4 && row < 4) {
    const auto boundary = (state.start + prefix) / 4 * 4;
    if (boundary > state.start) {
      prefix = boundary - state.start;
      saved_row += 4;
    } else {
      prefix = 0;
    }
  }
  // Each state element needs only its final writer in the accepted prefix.
  int64_t last = -1;
  if (prefix) {
    const auto last_slot = (state.start + prefix - 1) % state.ratio;
    last = prefix - 1 -
           static_cast<int64_t>((last_slot + state.ratio - slot) % state.ratio);
  }
  if (last >= 0) {
    state.kv_state[i] = state.kv[last * state.kv_stride + d];
    state.score_state[i] = state.scores[last * state.score_stride + d] +
                           state.ape[slot * state.width + d];
  } else {
    state.kv_state[i] =
        state.start ? state.saved_kv[saved_row * state.width + d] : 0;
    state.score_state[i] = state.start
                               ? state.saved_scores[saved_row * state.width + d]
                               : -INFINITY;
  }
}

}  // namespace infini::ops::moore_kv_compress_commit_infinilm_detail
