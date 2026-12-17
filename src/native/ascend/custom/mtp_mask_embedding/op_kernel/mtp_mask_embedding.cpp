#include "kernel_operator.h"

namespace {

template <typename Position>
__aicore__ inline void mask_embedding(GM_ADDR embeddings, GM_ADDR positions,
                                      int64_t tokens, int64_t width) {
  AscendC::GlobalTensor<uint16_t> embedding;

  AscendC::GlobalTensor<Position> position;

  embedding.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(embeddings));

  position.SetGlobalBuffer(reinterpret_cast<__gm__ Position*>(positions));

  const int64_t blocks = AscendC::GetBlockNum();

  for (int64_t token = AscendC::GetBlockIdx(); token < tokens;
       token += blocks) {
    if (position.GetValue(token) != 0) {
      continue;
    }
    const int64_t first = token * width;
    for (int64_t column = 0; column < width; ++column) {
      embedding.SetValue(first + column, 0);
    }
  }
}

}  // namespace

extern "C" __global__ __aicore__ void mtp_mask_embedding_i32(GM_ADDR embeddings,
                                                             GM_ADDR positions,
                                                             int64_t tokens,
                                                             int64_t width) {
  mask_embedding<int32_t>(embeddings, positions, tokens, width);
}

extern "C" __global__ __aicore__ void mtp_mask_embedding_i64(GM_ADDR embeddings,
                                                             GM_ADDR positions,
                                                             int64_t tokens,
                                                             int64_t width) {
  mask_embedding<int64_t>(embeddings, positions, tokens, width);
}
