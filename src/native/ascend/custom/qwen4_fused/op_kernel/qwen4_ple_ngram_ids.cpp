#include "kernel_operator.h"

namespace {

__aicore__ inline int64_t ReadIdxGm(GM_ADDR addr, int64_t index, int64_t is_i32) {
  if (is_i32 != 0) {
    return static_cast<int64_t>(((__gm__ const int32_t*)addr)[index]);
  }
  return ((__gm__ const int64_t*)addr)[index];
}

}  // namespace

class KernelQwen4PleNgramIds {
 public:
  __aicore__ inline KernelQwen4PleNgramIds() {}

  __aicore__ inline void Init(GM_ADDR ids, GM_ADDR history, GM_ADDR state_indices,
                              GM_ADDR multipliers, GM_ADDR vocab_sizes,
                              GM_ADDR vocab_offsets, GM_ADDR out,
                              int64_t tokens, int64_t pool, int64_t sequence,
                              int64_t eos_token_id, int64_t ngram_size,
                              int64_t heads_per_ngram, int64_t ids_is_i32,
                              int64_t hist_is_i32, int64_t slot_is_i32,
                              int64_t meta_is_i32) {
    ids_ = ids;
    history_ = history;
    state_indices_ = state_indices;
    multipliers_ = multipliers;
    vocab_sizes_ = vocab_sizes;
    vocab_offsets_ = vocab_offsets;

    tokens_ = tokens;
    pool_ = pool;
    sequence_ = sequence;
    eos_token_id_ = eos_token_id;
    ngram_size_ = ngram_size;
    heads_per_ngram_ = heads_per_ngram;
    width_ = ngram_size - 1;
    ngram_heads_ = width_ * heads_per_ngram;

    ids_is_i32_ = ids_is_i32;
    hist_is_i32_ = hist_is_i32;
    slot_is_i32_ = slot_is_i32;
    meta_is_i32_ = meta_is_i32;

    out_gm_.SetGlobalBuffer((__gm__ int64_t*)out, tokens * ngram_heads_);
    pipe_.InitBuffer(out_buf_, 512);
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    int64_t mult_local[8];
    int64_t vsz_local[64];
    int64_t voff_local[64];
    for (int64_t i = 0; i < ngram_size_ && i < 8; ++i) {
      mult_local[i] = ReadIdxGm(multipliers_, i, meta_is_i32_);
    }
    for (int64_t i = 0; i < ngram_heads_ && i < 64; ++i) {
      vsz_local[i] = ReadIdxGm(vocab_sizes_, i, meta_is_i32_);
      voff_local[i] = ReadIdxGm(vocab_offsets_, i, meta_is_i32_);
    }

    AscendC::LocalTensor<int64_t> out_local = out_buf_.Get<int64_t>();
    AscendC::DataCopyExtParams copy_params{
        1, static_cast<uint32_t>(ngram_heads_ * sizeof(int64_t)), 0, 0, 0};

    for (int64_t token = block_idx; token < tokens_; token += block_num) {
      const int64_t request = token / sequence_;
      const int64_t column = token - request * sequence_;
      const int64_t slot = ReadIdxGm(state_indices_, request, slot_is_i32_);

      if (slot < 0 || slot >= pool_) {
        for (int64_t idx = 0; idx < ngram_heads_; ++idx) {
          out_local.SetValue(idx, 0);
        }
      } else {
        const int64_t row_base = slot * width_;
        int64_t context[8];
        context[0] = ReadIdxGm(ids_, token, ids_is_i32_);
        for (int64_t shift = 1; shift < ngram_size_; ++shift) {
          if (column >= shift) {
            context[shift] = ReadIdxGm(ids_, token - shift, ids_is_i32_);
          } else {
            context[shift] =
                ReadIdxGm(history_, row_base + width_ - shift + column, hist_is_i32_);
          }
        }
        bool crossed_eos = false;
        for (int64_t shift = 1; shift < ngram_size_; ++shift) {
          if (crossed_eos) context[shift] = eos_token_id_;
          crossed_eos = crossed_eos || (context[shift] == eos_token_id_);
        }
        for (int64_t ngram = 2; ngram <= ngram_size_; ++ngram) {
          uint64_t mixed = static_cast<uint64_t>(context[0]) *
                           static_cast<uint64_t>(mult_local[0]);
          for (int64_t index = 1; index < ngram; ++index) {
            mixed ^= static_cast<uint64_t>(context[index]) *
                     static_cast<uint64_t>(mult_local[index]);
          }
          const int64_t base = (ngram - 2) * heads_per_ngram_;
          for (int64_t head = 0; head < heads_per_ngram_; ++head) {
            const int64_t idx = base + head;
            int64_t rem = static_cast<int64_t>(mixed) % vsz_local[idx];
            if (rem < 0) rem += vsz_local[idx];
            out_local.SetValue(idx, rem + voff_local[idx]);
          }
        }
      }

      AscendC::PipeBarrier<PIPE_ALL>();
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 200
      for (int64_t idx = 0; idx < ngram_heads_; ++idx) {
        out_gm_.SetValue(token * ngram_heads_ + idx, out_local.GetValue(idx));
      }
#else
      AscendC::DataCopyPad(out_gm_[token * ngram_heads_], out_local, copy_params);
      AscendC::PipeBarrier<PIPE_ALL>();
#endif
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> out_buf_;
  AscendC::GlobalTensor<int64_t> out_gm_;

  GM_ADDR ids_{nullptr};
  GM_ADDR history_{nullptr};
  GM_ADDR state_indices_{nullptr};
  GM_ADDR multipliers_{nullptr};
  GM_ADDR vocab_sizes_{nullptr};
  GM_ADDR vocab_offsets_{nullptr};

  int64_t tokens_{0};
  int64_t pool_{0};
  int64_t sequence_{0};
  int64_t eos_token_id_{0};
  int64_t ngram_size_{0};
  int64_t heads_per_ngram_{0};
  int64_t width_{0};
  int64_t ngram_heads_{0};
  int64_t ids_is_i32_{0};
  int64_t hist_is_i32_{0};
  int64_t slot_is_i32_{0};
  int64_t meta_is_i32_{0};
};

extern "C" __global__ __aicore__ void qwen4_ple_ngram_ids(
    GM_ADDR ids, GM_ADDR history, GM_ADDR state_indices, GM_ADDR multipliers,
    GM_ADDR vocab_sizes, GM_ADDR vocab_offsets, GM_ADDR out, int64_t tokens,
    int64_t pool, int64_t sequence, int64_t eos_token_id, int64_t ngram_size,
    int64_t heads_per_ngram, int64_t ids_is_i32, int64_t hist_is_i32,
    int64_t slot_is_i32, int64_t meta_is_i32) {
  KernelQwen4PleNgramIds op;
  op.Init(ids, history, state_indices, multipliers, vocab_sizes, vocab_offsets,
          out, tokens, pool, sequence, eos_token_id, ngram_size,
          heads_per_ngram, ids_is_i32, hist_is_i32, slot_is_i32, meta_is_i32);
  op.Process();
}
