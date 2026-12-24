#include "kernel_operator.h"

namespace {

__aicore__ inline int64_t ReadIdxGm(GM_ADDR addr, int64_t index, int64_t is_i32) {
  if (is_i32 != 0) {
    return static_cast<int64_t>(((__gm__ int32_t*)(__gm__ void*)addr)[index]);
  }
  return ((__gm__ int64_t*)(__gm__ void*)addr)[index];
}

__aicore__ inline float Bf16BitsToFloat(uint16_t bits) {
  union {
    uint32_t u;
    float f;
  } conv;
  conv.u = static_cast<uint32_t>(bits) << 16;
  return conv.f;
}

__aicore__ inline uint16_t FloatToBf16BitsRne(float val) {
  union {
    float f;
    uint32_t u;
  } conv;
  conv.f = val;
  // IEEE-754 round-to-nearest-even ( propagate NaN ).
  if ((conv.u & 0x7fffffffU) > 0x7f800000U) {
    return static_cast<uint16_t>((conv.u >> 16) | 0x0040U);
  }
  uint32_t lsb = (conv.u >> 16) & 1U;
  conv.u += 0x7fffU + lsb;
  return static_cast<uint16_t>(conv.u >> 16);
}

__aicore__ inline float FastInvSqrtF32(float x) {
  union {
    float f;
    uint32_t u;
  } conv;
  conv.f = x;
  conv.u = 0x5f3759dfU - (conv.u >> 1);
  float y = conv.f;
  const float half_x = 0.5f * x;
  y = y * (1.5f - half_x * y * y);
  y = y * (1.5f - half_x * y * y);
  y = y * (1.5f - half_x * y * y);
  return y;
}

}  // namespace

// ============================================================================
// 1. Fused Hyper-Connection Combine + Grouped RMSNorm (BF16)
//    Supports:
//      - HcCombineWeightedRmsNorm (has_combine=1, has_norm=1)
//      - GroupedRmsNorm           (has_combine=0, has_norm=1)
//      - HcCombineWeighted        (has_combine=1, has_norm=0)
// ============================================================================
class KernelQwen4HcCombineRmsNormBf16 {
 public:
  __aicore__ inline KernelQwen4HcCombineRmsNormBf16() {}

  __aicore__ inline void Init(GM_ADDR hyper_input, GM_ADDR block_output,
                              GM_ADDR injection_weight, GM_ADDR weight,
                              GM_ADDR combined, GM_ADDR normed, int64_t rows,
                              int64_t hidden_size, int64_t hc_count, float eps,
                              int64_t has_combine, int64_t has_norm,
                              int64_t weight_is_f32, int64_t weight_per_group) {
    rows_ = rows;
    hidden_size_ = hidden_size;
    hc_count_ = hc_count;
    total_groups_ = rows * hc_count;
    eps_ = eps;
    has_combine_ = has_combine;
    has_norm_ = has_norm;
    weight_is_f32_ = weight_is_f32;
    weight_per_group_ = weight_per_group;
    inj_addr_ = injection_weight;

    const int64_t total_elems = total_groups_ * hidden_size;
    hyp_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)hyper_input,
                            total_elems);
    if (has_combine_ != 0) {
      blk_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)block_output,
                              rows * hidden_size);
      comb_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)combined,
                               total_elems);
    }
    if (has_norm_ != 0) {
      norm_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)normed,
                               total_elems);
      const int64_t w_elems =
          (weight_per_group_ != 0) ? hidden_size : (hc_count * hidden_size);
      if (weight_is_f32_ != 0) {
        w_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)weight, w_elems);
      } else {
        w_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)weight,
                                   w_elems);
      }
    }

    const int32_t h32 = static_cast<int32_t>(hidden_size);
    if (rows_ >= 48 && hc_count_ == 4 && hidden_size_ == 2048 &&
        has_combine_ && has_norm_ && !weight_per_group_) {
      pipe_.InitBuffer(in_queue_, 2, 4096 * sizeof(uint16_t));
      pipe_.InitBuffer(out_queue_, 2, 4096 * sizeof(uint16_t));
    }
    pipe_.InitBuffer(bf16_a_buf_, h32 * 2);
    pipe_.InitBuffer(bf16_b_buf_, h32 * 2);
    pipe_.InitBuffer(f32_a_buf_, h32 * 4);
    pipe_.InitBuffer(f32_b_buf_, h32 * 4);
    if (has_norm_ != 0) {
      pipe_.InitBuffer(w_f32_buf_, h32 * 4);
      constexpr int32_t ELEMS_PER_REPEAT = 64;
      constexpr int32_t ELEMS_PER_BLOCK = 8;
      int32_t first_rep = (h32 + ELEMS_PER_REPEAT - 1) / ELEMS_PER_REPEAT;
      int32_t r_tmp =
          ((first_rep + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK) * ELEMS_PER_BLOCK;
      pipe_.InitBuffer(reduce_tmp_buf_, r_tmp * 4);
      pipe_.InitBuffer(sum_buf_, 32);

      if (weight_per_group_ != 0) {
        LoadWeightGroup(0);
      }
    }
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();
    const int32_t h32 = static_cast<int32_t>(hidden_size_);
    const float inv_h = 1.0f / static_cast<float>(hidden_size_);

    AscendC::LocalTensor<uint16_t> u16_a = bf16_a_buf_.Get<uint16_t>();
    AscendC::LocalTensor<uint16_t> u16_b = bf16_b_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> bf16_a = bf16_a_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> bf16_b = bf16_b_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> f32_a = f32_a_buf_.Get<float>();
    AscendC::LocalTensor<float> f32_b = f32_b_buf_.Get<float>();

    AscendC::DataCopyExtParams copy_bf16{
        1, static_cast<uint32_t>(h32 * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    // A multiple of four cores keeps one normalization group per core.
    if (rows_ >= 48 && hc_count_ == 4 && hidden_size_ == 2048 &&
        has_combine_ && has_norm_ && !weight_per_group_ && block_num % 4 == 0) {
      LoadWeightGroup(block_idx % 4);
      auto wt = w_f32_buf_.Get<float>();
      auto tmp = reduce_tmp_buf_.Get<float>();
      auto sum = sum_buf_.Get<float>();
      const int64_t steps = (total_groups_ + block_num - 1 - block_idx) / block_num;
      for (int64_t step = 0; step < steps + 2; ++step) {
        if (step < steps) {
          const int64_t i = block_idx + step * block_num;
          auto in = in_queue_.AllocTensor<uint16_t>();
          AscendC::DataCopy(in, hyp_gm_[i * 2048], 2048);
          AscendC::DataCopy(in[2048], blk_gm_[(i / 4) * 2048], 2048);
          in_queue_.EnQue(in);
        }
        if (step > 0 && step <= steps) {
          const int64_t i = block_idx + (step - 1) * block_num;
          float iw = Bf16BitsToFloat(reinterpret_cast<__gm__ uint16_t*>(inj_addr_)[i]);
          auto in = in_queue_.DeQue<uint16_t>();
          auto bf = in.ReinterpretCast<bfloat16_t>();
          AscendC::Cast(f32_a, bf, AscendC::RoundMode::CAST_NONE, 2048);
          AscendC::Cast(f32_b, bf[2048], AscendC::RoundMode::CAST_NONE, 2048);
          in_queue_.FreeTensor(in);
          auto out = out_queue_.AllocTensor<uint16_t>();
          auto dst = out.ReinterpretCast<bfloat16_t>();
          AscendC::Muls(f32_b, f32_b, iw, 2048);
          AscendC::Add(f32_a, f32_a, f32_b, 2048);
          AscendC::Cast(dst, f32_a, AscendC::RoundMode::CAST_RINT, 2048);
          AscendC::Cast(f32_a, dst, AscendC::RoundMode::CAST_NONE, 2048);
          AscendC::Mul(f32_b, f32_a, f32_a, 2048);
          AscendC::ReduceSum(sum, f32_b, tmp, 2048);
          AscendC::SetFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
          AscendC::WaitFlag<AscendC::HardEvent::V_S>(EVENT_ID0);
          const float scale = FastInvSqrtF32(sum.GetValue(0) * inv_h + eps_);
          AscendC::Muls(f32_b, f32_a, scale, 2048);
          AscendC::Mul(f32_b, f32_b, wt, 2048);
          AscendC::Cast(dst[2048], f32_b, AscendC::RoundMode::CAST_RINT, 2048);
          out_queue_.EnQue(out);
        }
        if (step >= 2) {
          const int64_t off = (block_idx + (step - 2) * block_num) * 2048;
          auto out = out_queue_.DeQue<uint16_t>();
          AscendC::DataCopy(comb_gm_[off], out, 2048);
          AscendC::DataCopy(norm_gm_[off], out[2048], 2048);
          out_queue_.FreeTensor(out);
        }
      }
      return;
    }

    int64_t loaded_w_group = (weight_per_group_ != 0) ? 0 : -1;

    for (int64_t idx = block_idx; idx < total_groups_; idx += block_num) {
      const int64_t r = idx / hc_count_;
      const int64_t g = idx - r * hc_count_;
      const int64_t base = idx * hidden_size_;

      if (has_combine_ != 0) {
        const uint16_t iw_bits =
            ((__gm__ uint16_t*)(__gm__ void*)inj_addr_)[idx];
        const float iw = Bf16BitsToFloat(iw_bits);

        AscendC::DataCopyPad(u16_a, hyp_gm_[base], copy_bf16, pad_u16);
        AscendC::DataCopyPad(u16_b, blk_gm_[r * hidden_size_], copy_bf16,
                             pad_u16);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(f32_a, bf16_a, AscendC::RoundMode::CAST_NONE, h32);
        AscendC::Cast(f32_b, bf16_b, AscendC::RoundMode::CAST_NONE, h32);
        AscendC::Muls(f32_b, f32_b, iw, h32);
        AscendC::Add(f32_a, f32_a, f32_b, h32);
        AscendC::Cast(bf16_a, f32_a, AscendC::RoundMode::CAST_RINT, h32);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyPad(comb_gm_[base], u16_a, copy_bf16);
        if (has_norm_ != 0) {
          AscendC::Cast(f32_a, bf16_a, AscendC::RoundMode::CAST_NONE, h32);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      } else {
        AscendC::DataCopyPad(u16_a, hyp_gm_[base], copy_bf16, pad_u16);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Cast(f32_a, bf16_a, AscendC::RoundMode::CAST_NONE, h32);
      }

      if (has_norm_ != 0) {
        if (weight_per_group_ == 0 && loaded_w_group != g) {
          LoadWeightGroup(g);
          loaded_w_group = g;
        }
        AscendC::LocalTensor<float> w_f32 = w_f32_buf_.Get<float>();
        AscendC::LocalTensor<float> r_tmp = reduce_tmp_buf_.Get<float>();
        AscendC::LocalTensor<float> s_loc = sum_buf_.Get<float>();

        AscendC::Mul(f32_b, f32_a, f32_a, h32);
        AscendC::ReduceSum(s_loc, f32_b, r_tmp, h32);
        AscendC::PipeBarrier<PIPE_ALL>();
        float mean_val = s_loc.GetValue(0) * inv_h + eps_;
        float scale = FastInvSqrtF32(mean_val);

        AscendC::Muls(f32_b, f32_a, scale, h32);
        AscendC::Mul(f32_b, f32_b, w_f32, h32);
        AscendC::Cast(bf16_b, f32_b, AscendC::RoundMode::CAST_RINT, h32);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyPad(norm_gm_[base], u16_b, copy_bf16);
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
  }

 private:
  __aicore__ inline void LoadWeightGroup(int64_t g) {
    const int32_t h32 = static_cast<int32_t>(hidden_size_);
    const int64_t w_off = g * hidden_size_;
    AscendC::LocalTensor<float> w_f32 = w_f32_buf_.Get<float>();
    if (weight_is_f32_ != 0) {
      AscendC::DataCopyExtParams cp{
          1, static_cast<uint32_t>(h32 * 4), 0, 0, 0};
      AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
      AscendC::DataCopyPad(w_f32, w_f32_gm_[w_off], cp, pad);
      AscendC::PipeBarrier<PIPE_ALL>();
    } else {
      AscendC::LocalTensor<uint16_t> u16_b = bf16_b_buf_.Get<uint16_t>();
      AscendC::LocalTensor<bfloat16_t> bf16_b = bf16_b_buf_.Get<bfloat16_t>();
      AscendC::DataCopyExtParams cp{
          1, static_cast<uint32_t>(h32 * 2), 0, 0, 0};
      AscendC::DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
      AscendC::DataCopyPad(u16_b, w_bf16_gm_[w_off], cp, pad);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(w_f32, bf16_b, AscendC::RoundMode::CAST_NONE, h32);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

  AscendC::TQue<AscendC::TPosition::VECIN, 2> in_queue_;
  AscendC::TQue<AscendC::TPosition::VECOUT, 2> out_queue_;
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bf16_a_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bf16_b_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> f32_a_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> f32_b_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> reduce_tmp_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sum_buf_;

  AscendC::GlobalTensor<uint16_t> hyp_gm_;
  AscendC::GlobalTensor<uint16_t> blk_gm_;
  AscendC::GlobalTensor<uint16_t> comb_gm_;
  AscendC::GlobalTensor<uint16_t> norm_gm_;
  AscendC::GlobalTensor<uint16_t> w_bf16_gm_;
  AscendC::GlobalTensor<float> w_f32_gm_;
  GM_ADDR inj_addr_{nullptr};

  int64_t rows_{0};
  int64_t hidden_size_{0};
  int64_t hc_count_{0};
  int64_t total_groups_{0};
  float eps_{1e-6f};
  int64_t has_combine_{0};
  int64_t has_norm_{1};
  int64_t weight_is_f32_{0};
  int64_t weight_per_group_{0};
};

extern "C" __global__ __aicore__ void qwen4_hc_combine_rmsnorm_bf16(
    GM_ADDR hyper_input, GM_ADDR block_output, GM_ADDR injection_weight,
    GM_ADDR weight, GM_ADDR combined, GM_ADDR normed, int64_t rows,
    int64_t hidden_size, int64_t hc_count, float eps, int64_t has_combine,
    int64_t has_norm, int64_t weight_is_f32, int64_t weight_per_group) {
  KernelQwen4HcCombineRmsNormBf16 op;
  op.Init(hyper_input, block_output, injection_weight, weight, combined, normed,
          rows, hidden_size, hc_count, eps, has_combine, has_norm,
          weight_is_f32, weight_per_group);
  op.Process();
}

// ============================================================================
// 2. Fused Hyper-Connection Block Gate (BF16)
// ============================================================================
class KernelQwen4HcBlockGateBf16 {
 public:
  __aicore__ inline KernelQwen4HcBlockGateBf16() {}

  __aicore__ inline void Init(GM_ADDR up, GM_ADDR normed, GM_ADDR inject_logits,
                              GM_ADDR mixed_out, GM_ADDR inject_out,
                              int64_t rows, int64_t hidden_size,
                              int64_t hc_count, int64_t inj_stride) {
    rows_ = rows;
    hidden_size_ = hidden_size;
    hc_count_ = hc_count;
    inj_stride_ = inj_stride;
    inj_logits_addr_ = inject_logits;

    const int64_t total_h = rows * hc_count * hidden_size;
    up_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)up, total_h);
    norm_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)normed, total_h);
    mixed_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)mixed_out,
                              rows * hidden_size);
    const int64_t max_inj_in =
        (rows > 0) ? ((rows - 1) * inj_stride + hc_count) : hc_count;
    inj_in_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)inject_logits,
                               max_inj_in);
    inj_out_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)inject_out,
                                rows * hc_count);

    // Adaptive tile size up to 2048 elements (4KB DMA burst in prefill, 64 in bs=1 decode).
    tile_elems_ =
        (rows >= 48 && hidden_size <= 2048)        ? hidden_size
        : (rows >= 12 && (hidden_size % 512 == 0)) ? 512
        : (rows >= 4 && (hidden_size % 256 == 0))  ? 256
                                                   : 64;
    const int32_t buf_elems =
        static_cast<int32_t>((tile_elems_ > 1024) ? tile_elems_ : 1024);
    if (rows >= 48 && hidden_size == 2048 && hc_count == 4) {
      pipe_.InitBuffer(inputs_, 2, 2 * 8192 * sizeof(uint16_t));
      pipe_.InitBuffer(outputs_, 2, 2048 * sizeof(uint16_t));
    }
    pipe_.InitBuffer(u_bf16_buf_, buf_elems * 2);
    pipe_.InitBuffer(n_bf16_buf_, buf_elems * 2);
    pipe_.InitBuffer(u_f32_buf_, buf_elems * 4);
    pipe_.InitBuffer(n_f32_buf_, buf_elems * 4);
    pipe_.InitBuffer(tmp_f32_buf_, buf_elems * 4);
    pipe_.InitBuffer(acc_f32_buf_, buf_elems * 4);
    pipe_.InitBuffer(ones_f32_buf_, buf_elems * 4);

    AscendC::LocalTensor<float> ones = ones_f32_buf_.Get<float>();
    AscendC::Duplicate(ones, 1.0f, buf_elems);
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    AscendC::LocalTensor<uint16_t> u_u16 = u_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<uint16_t> n_u16 = n_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> u_bf16 = u_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> n_bf16 = n_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> u_f32 = u_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> n_f32 = n_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> acc_f32 = acc_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> ones_f32 = ones_f32_buf_.Get<float>();

    // Part A: mixed_out [rows, hidden_size], adaptive tile_elems_ (>= 128B aligned).
    const int32_t t32 = static_cast<int32_t>(tile_elems_);
    const int64_t tiles_per_row = hidden_size_ / tile_elems_;
    const int64_t total_tiles = rows_ * tiles_per_row;
    const float inv_hc = 1.0f / static_cast<float>(hc_count_);
    AscendC::DataCopyExtParams cp_tile{
        1, static_cast<uint32_t>(tile_elems_ * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    if (rows_ >= 48 && hidden_size_ == 2048 && hc_count_ == 4) {
      // Prefetch both full HC rows while the vector pipe processes the previous one.
      const int64_t steps = (rows_ + block_num - 1 - block_idx) / block_num;
      for (int64_t step = 0; step < steps + 2; ++step) {
        if (step < steps) {
          const int64_t off = (block_idx + step * block_num) * 8192;
          auto in = inputs_.AllocTensor<uint16_t>();
          AscendC::DataCopy(in, up_gm_[off], 8192);
          AscendC::DataCopy(in[8192], norm_gm_[off], 8192);
          inputs_.EnQue(in);
        }
        if (step > 0 && step <= steps) {
          auto in = inputs_.DeQue<uint16_t>();
          auto bf = in.ReinterpretCast<bfloat16_t>();
          AscendC::Duplicate(acc_f32, 0.0f, t32);
          for (int g = 0; g < 4; ++g) {
            AscendC::Cast(u_f32, bf[g * 2048], AscendC::RoundMode::CAST_NONE, t32);
            AscendC::Cast(n_f32, bf[8192 + g * 2048], AscendC::RoundMode::CAST_NONE, t32);

            AscendC::Muls(tmp_f32, u_f32, -1.0f, t32);
            AscendC::Exp(tmp_f32, tmp_f32, t32);
            AscendC::Adds(tmp_f32, tmp_f32, 1.0f, t32);
            AscendC::Div(u_f32, ones_f32, tmp_f32, t32);
            // Match BF16 intermediate rounding of RunSigmoid + RunMul.
            AscendC::Cast(u_bf16, u_f32, AscendC::RoundMode::CAST_RINT, t32);
            AscendC::Cast(u_f32, u_bf16, AscendC::RoundMode::CAST_NONE, t32);

            AscendC::Mul(tmp_f32, u_f32, n_f32, t32);
            AscendC::Cast(u_bf16, tmp_f32, AscendC::RoundMode::CAST_RINT, t32);
            AscendC::Cast(tmp_f32, u_bf16, AscendC::RoundMode::CAST_NONE, t32);

            AscendC::Add(acc_f32, acc_f32, tmp_f32, t32);
          }
          inputs_.FreeTensor(in);
          auto mixed = outputs_.AllocTensor<uint16_t>();
          AscendC::Muls(acc_f32, acc_f32, 0.25f, t32);
          AscendC::Cast(mixed.ReinterpretCast<bfloat16_t>(), acc_f32,
                        AscendC::RoundMode::CAST_RINT, t32);
          outputs_.EnQue(mixed);
        }
        if (step >= 2) {
          auto mixed = outputs_.DeQue<uint16_t>();
          const int64_t off = (block_idx + (step - 2) * block_num) * 2048;
          AscendC::DataCopy(mixed_gm_[off], mixed, 2048);
          outputs_.FreeTensor(mixed);
        }
      }
      AscendC::PipeBarrier<PIPE_ALL>();
    } else {
      for (int64_t tid = block_idx; tid < total_tiles; tid += block_num) {
        const int64_t r = tid / tiles_per_row;
        const int64_t j0 = (tid - r * tiles_per_row) * tile_elems_;

        AscendC::Duplicate(acc_f32, 0.0f, t32);
        for (int64_t g = 0; g < hc_count_; ++g) {
          const int64_t off = (r * hc_count_ + g) * hidden_size_ + j0;
          AscendC::DataCopyPad(u_u16, up_gm_[off], cp_tile, pad_u16);
          AscendC::DataCopyPad(n_u16, norm_gm_[off], cp_tile, pad_u16);
          AscendC::PipeBarrier<PIPE_ALL>();

          AscendC::Cast(u_f32, u_bf16, AscendC::RoundMode::CAST_NONE, t32);
          AscendC::Cast(n_f32, n_bf16, AscendC::RoundMode::CAST_NONE, t32);

          AscendC::Muls(tmp_f32, u_f32, -1.0f, t32);
          AscendC::Exp(tmp_f32, tmp_f32, t32);
          AscendC::Adds(tmp_f32, tmp_f32, 1.0f, t32);
          AscendC::Div(u_f32, ones_f32, tmp_f32, t32);
          // Match BF16 intermediate rounding of RunSigmoid + RunMul.
          AscendC::Cast(u_bf16, u_f32, AscendC::RoundMode::CAST_RINT, t32);
          AscendC::Cast(u_f32, u_bf16, AscendC::RoundMode::CAST_NONE, t32);

          AscendC::Mul(tmp_f32, u_f32, n_f32, t32);
          AscendC::Cast(u_bf16, tmp_f32, AscendC::RoundMode::CAST_RINT, t32);
          AscendC::Cast(tmp_f32, u_bf16, AscendC::RoundMode::CAST_NONE, t32);

          AscendC::Add(acc_f32, acc_f32, tmp_f32, t32);
          AscendC::PipeBarrier<PIPE_ALL>();
        }

        AscendC::Muls(acc_f32, acc_f32, inv_hc, t32);
        AscendC::Cast(u_bf16, acc_f32, AscendC::RoundMode::CAST_RINT, t32);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyPad(mixed_gm_[r * hidden_size_ + j0], u_u16, cp_tile);
        AscendC::PipeBarrier<PIPE_ALL>();
      }

    }

    // Part B: inject_out [rows, hc_count], DMA-pipelined chunks (>= 32B aligned).
    const int64_t chunk_rows = (rows_ >= 64) ? 64 : 16;
    const int64_t num_chunks = (rows_ + chunk_rows - 1) / chunk_rows;
    AscendC::DataCopyExtParams cp_inj_row{
        1, static_cast<uint32_t>(hc_count_ * 2), 0, 0, 0};
    for (int64_t cid = block_idx; cid < num_chunks; cid += block_num) {
      const int64_t r0 = cid * chunk_rows;
      const int64_t rcnt =
          ((rows_ - r0) < chunk_rows) ? (rows_ - r0) : chunk_rows;
      const int64_t ecnt = rcnt * hc_count_;

      if (inj_stride_ == hc_count_) {
        const int32_t vlen = static_cast<int32_t>(((ecnt + 63) / 64) * 64);
        AscendC::Duplicate(u_u16, static_cast<uint16_t>(0), vlen);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp_in{
            1, static_cast<uint32_t>(ecnt * 2), 0, 0, 0};
        AscendC::DataCopyPad(u_u16, inj_in_gm_[r0 * hc_count_], cp_in, pad_u16);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(u_f32, u_bf16, AscendC::RoundMode::CAST_NONE, vlen);
        AscendC::Muls(tmp_f32, u_f32, -1.0f, vlen);
        AscendC::Exp(tmp_f32, tmp_f32, vlen);
        AscendC::Adds(tmp_f32, tmp_f32, 1.0f, vlen);
        AscendC::Div(u_f32, ones_f32, tmp_f32, vlen);
        AscendC::Cast(u_bf16, u_f32, AscendC::RoundMode::CAST_RINT, vlen);
        AscendC::Cast(u_f32, u_bf16, AscendC::RoundMode::CAST_NONE, vlen);
        AscendC::Muls(u_f32, u_f32, 2.0f, vlen);
        AscendC::Cast(u_bf16, u_f32, AscendC::RoundMode::CAST_RINT, vlen);
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyExtParams cp_out{
            1, static_cast<uint32_t>(ecnt * 2), 0, 0, 0};
        AscendC::DataCopyPad(inj_out_gm_[r0 * hc_count_], u_u16, cp_out);
        AscendC::PipeBarrier<PIPE_ALL>();
      } else {
        const int32_t pad_vlen =
            static_cast<int32_t>(((rcnt * 16 + 63) / 64) * 64);
        AscendC::Duplicate(n_u16, static_cast<uint16_t>(0), pad_vlen);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int64_t rr = 0; rr < rcnt; ++rr) {
          AscendC::DataCopyPad(n_u16[rr * 16],
                               inj_in_gm_[(r0 + rr) * inj_stride_], cp_inj_row,
                               pad_u16);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(u_f32, n_bf16, AscendC::RoundMode::CAST_NONE, pad_vlen);
        AscendC::Muls(tmp_f32, u_f32, -1.0f, pad_vlen);
        AscendC::Exp(tmp_f32, tmp_f32, pad_vlen);
        AscendC::Adds(tmp_f32, tmp_f32, 1.0f, pad_vlen);
        AscendC::Div(u_f32, ones_f32, tmp_f32, pad_vlen);
        AscendC::Cast(u_bf16, u_f32, AscendC::RoundMode::CAST_RINT, pad_vlen);
        AscendC::Cast(u_f32, u_bf16, AscendC::RoundMode::CAST_NONE, pad_vlen);
        AscendC::Muls(u_f32, u_f32, 2.0f, pad_vlen);
        AscendC::Cast(u_bf16, u_f32, AscendC::RoundMode::CAST_RINT, pad_vlen);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int64_t rr = 0; rr < rcnt; ++rr) {
          for (int64_t g = 0; g < hc_count_; ++g) {
            n_u16.SetValue(rr * hc_count_ + g, u_u16.GetValue(rr * 16 + g));
          }
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::DataCopyExtParams cp_inj{
            1, static_cast<uint32_t>(ecnt * 2), 0, 0, 0};
        AscendC::DataCopyPad(inj_out_gm_[r0 * hc_count_], n_u16, cp_inj);
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
  }

 private:
  AscendC::TQue<AscendC::TPosition::VECIN, 2> inputs_;
  AscendC::TQue<AscendC::TPosition::VECOUT, 2> outputs_;
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> u_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> n_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> u_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> n_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> acc_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ones_f32_buf_;

  AscendC::GlobalTensor<uint16_t> up_gm_;
  AscendC::GlobalTensor<uint16_t> norm_gm_;
  AscendC::GlobalTensor<uint16_t> mixed_gm_;
  AscendC::GlobalTensor<uint16_t> inj_in_gm_;
  AscendC::GlobalTensor<uint16_t> inj_out_gm_;
  GM_ADDR inj_logits_addr_{nullptr};

  int64_t rows_{0};
  int64_t hidden_size_{0};
  int64_t hc_count_{0};
  int64_t inj_stride_{0};
  int64_t tile_elems_{64};
};

extern "C" __global__ __aicore__ void qwen4_hc_block_gate_bf16(
    GM_ADDR up, GM_ADDR normed, GM_ADDR inject_logits, GM_ADDR mixed_out,
    GM_ADDR inject_out, int64_t rows, int64_t hidden_size, int64_t hc_count,
    int64_t inj_stride) {
  KernelQwen4HcBlockGateBf16 op;
  op.Init(up, normed, inject_logits, mixed_out, inject_out, rows, hidden_size,
          hc_count, inj_stride);
  op.Process();
}

// ============================================================================
// 3. Fused RmsNorm + Strided Gate Activation (Sigmoid / SiLU) + Mul (BF16)
// ============================================================================
class KernelQwen4RmsNormGateMulBf16 {
 public:
  __aicore__ inline KernelQwen4RmsNormGateMulBf16() {}

  __aicore__ inline void Init(GM_ADDR input, GM_ADDR weight, GM_ADDR gate,
                              GM_ADDR out, int64_t rows, int64_t dim,
                              int64_t heads, int64_t gate_group_stride,
                              int64_t gate_head_stride, float eps,
                              int64_t sigmoid_gate, int64_t weight_is_f32) {
    rows_ = rows;
    dim_ = dim;
    heads_ = heads;
    gate_group_stride_ = gate_group_stride;
    gate_head_stride_ = gate_head_stride;
    eps_ = eps;
    sigmoid_gate_ = sigmoid_gate;

    in_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)input, rows * dim);
    out_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)out, rows * dim);
    const int64_t groups = (rows + heads - 1) / heads;
    const int64_t max_gate_span =
        groups * gate_group_stride + heads * gate_head_stride + dim;
    gate_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)gate,
                             max_gate_span);

    const int32_t d32 = static_cast<int32_t>(dim);
    pipe_.InitBuffer(x_bf16_buf_, d32 * 2);
    pipe_.InitBuffer(g_bf16_buf_, d32 * 2);
    pipe_.InitBuffer(x_f32_buf_, d32 * 4);
    pipe_.InitBuffer(g_f32_buf_, d32 * 4);
    pipe_.InitBuffer(tmp_f32_buf_, d32 * 4);
    pipe_.InitBuffer(w_f32_buf_, d32 * 4);
    pipe_.InitBuffer(ones_f32_buf_, d32 * 4);

    constexpr int32_t ELEMS_PER_REPEAT = 64;
    constexpr int32_t ELEMS_PER_BLOCK = 8;
    int32_t first_rep = (d32 + ELEMS_PER_REPEAT - 1) / ELEMS_PER_REPEAT;
    int32_t r_tmp =
        ((first_rep + ELEMS_PER_BLOCK - 1) / ELEMS_PER_BLOCK) * ELEMS_PER_BLOCK;
    pipe_.InitBuffer(reduce_tmp_buf_, r_tmp * 4);
    pipe_.InitBuffer(sum_buf_, 32);

    AscendC::LocalTensor<float> ones = ones_f32_buf_.Get<float>();
    AscendC::Duplicate(ones, 1.0f, d32);

    AscendC::LocalTensor<float> w_f32 = w_f32_buf_.Get<float>();
    if (weight_is_f32 != 0) {
      AscendC::GlobalTensor<float> w_gm;
      w_gm.SetGlobalBuffer((__gm__ float*)(__gm__ void*)weight, dim);
      AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(d32 * 4), 0, 0, 0};
      AscendC::DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
      AscendC::DataCopyPad(w_f32, w_gm, cp, pad);
      AscendC::PipeBarrier<PIPE_ALL>();
    } else {
      AscendC::GlobalTensor<uint16_t> w_gm;
      w_gm.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)weight, dim);
      AscendC::LocalTensor<uint16_t> w_u16 = x_bf16_buf_.Get<uint16_t>();
      AscendC::LocalTensor<bfloat16_t> w_bf16 = x_bf16_buf_.Get<bfloat16_t>();
      AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(d32 * 2), 0, 0, 0};
      AscendC::DataCopyPadExtParams<uint16_t> pad{false, 0, 0, 0};
      AscendC::DataCopyPad(w_u16, w_gm, cp, pad);
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Cast(w_f32, w_bf16, AscendC::RoundMode::CAST_NONE, d32);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();
    const int32_t d32 = static_cast<int32_t>(dim_);
    const float inv_d = 1.0f / static_cast<float>(dim_);

    AscendC::LocalTensor<uint16_t> x_u16 = x_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<uint16_t> g_u16 = g_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> x_bf16 = x_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> g_bf16 = g_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> x_f32 = x_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> g_f32 = g_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> w_f32 = w_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> ones_f32 = ones_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> r_tmp = reduce_tmp_buf_.Get<float>();
    AscendC::LocalTensor<float> s_loc = sum_buf_.Get<float>();

    AscendC::DataCopyExtParams cp{1, static_cast<uint32_t>(d32 * 2), 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    for (int64_t r = block_idx; r < rows_; r += block_num) {
      const int64_t grp = r / heads_;
      const int64_t hd = r - grp * heads_;
      const int64_t g_off = grp * gate_group_stride_ + hd * gate_head_stride_;

      AscendC::DataCopyPad(x_u16, in_gm_[r * dim_], cp, pad_u16);
      AscendC::DataCopyPad(g_u16, gate_gm_[g_off], cp, pad_u16);
      AscendC::PipeBarrier<PIPE_ALL>();

      AscendC::Cast(x_f32, x_bf16, AscendC::RoundMode::CAST_NONE, d32);
      AscendC::Cast(g_f32, g_bf16, AscendC::RoundMode::CAST_NONE, d32);

      // RMSNorm(x) * weight
      AscendC::Mul(tmp_f32, x_f32, x_f32, d32);
      AscendC::ReduceSum(s_loc, tmp_f32, r_tmp, d32);
      AscendC::PipeBarrier<PIPE_ALL>();
      float mean_val = s_loc.GetValue(0) * inv_d + eps_;
      float scale = FastInvSqrtF32(mean_val);

      AscendC::Muls(x_f32, x_f32, scale, d32);
      AscendC::Mul(x_f32, x_f32, w_f32, d32);
      AscendC::Cast(x_bf16, x_f32, AscendC::RoundMode::CAST_RINT, d32);
      AscendC::Cast(x_f32, x_bf16, AscendC::RoundMode::CAST_NONE, d32);

      // Gate activation (sigmoid or silu)
      AscendC::Muls(tmp_f32, g_f32, -1.0f, d32);
      AscendC::Exp(tmp_f32, tmp_f32, d32);
      AscendC::Adds(tmp_f32, tmp_f32, 1.0f, d32);
      if (sigmoid_gate_ != 0) {
        AscendC::Div(g_f32, ones_f32, tmp_f32, d32);
      } else {
        AscendC::Div(g_f32, g_f32, tmp_f32, d32);
      }
      AscendC::Cast(g_bf16, g_f32, AscendC::RoundMode::CAST_RINT, d32);
      AscendC::Cast(g_f32, g_bf16, AscendC::RoundMode::CAST_NONE, d32);

      AscendC::Mul(x_f32, x_f32, g_f32, d32);
      AscendC::Cast(x_bf16, x_f32, AscendC::RoundMode::CAST_RINT, d32);
      AscendC::PipeBarrier<PIPE_ALL>();

      AscendC::DataCopyPad(out_gm_[r * dim_], x_u16, cp);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> x_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> g_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> x_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> g_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ones_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> reduce_tmp_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sum_buf_;

  AscendC::GlobalTensor<uint16_t> in_gm_;
  AscendC::GlobalTensor<uint16_t> gate_gm_;
  AscendC::GlobalTensor<uint16_t> out_gm_;

  int64_t rows_{0};
  int64_t dim_{0};
  int64_t heads_{0};
  int64_t gate_group_stride_{0};
  int64_t gate_head_stride_{0};
  float eps_{1e-6f};
  int64_t sigmoid_gate_{1};
};

extern "C" __global__ __aicore__ void qwen4_rms_norm_gate_mul_bf16(
    GM_ADDR input, GM_ADDR weight, GM_ADDR gate, GM_ADDR out, int64_t rows,
    int64_t dim, int64_t heads, int64_t gate_group_stride,
    int64_t gate_head_stride, float eps, int64_t sigmoid_gate,
    int64_t weight_is_f32) {
  KernelQwen4RmsNormGateMulBf16 op;
  op.Init(input, weight, gate, out, rows, dim, heads, gate_group_stride,
          gate_head_stride, eps, sigmoid_gate, weight_is_f32);
  op.Process();
}

// ============================================================================
// 4. Fused CausalConv1d Decode (tokens == 1, 4-tap + SiLU + state update)
// ============================================================================
class KernelQwen4CausalConv1dDecodeBf16 {
 public:
  __aicore__ inline KernelQwen4CausalConv1dDecodeBf16() {}

  __aicore__ inline void Init(
      GM_ADDR qkv, GM_ADDR weight, GM_ADDR conv_state, GM_ADDR bias,
      GM_ADDR init_idx, GM_ADDR final_idx, GM_ADDR cu_seqlens, GM_ADDR out,
      int64_t B, int64_t tokens, int64_t C, int64_t pool, int64_t qkv_s0,
      int64_t out_s0, int64_t st_s0, int64_t has_bias, int64_t apply_silu,
      int64_t st_is_f32, int64_t w_is_f32, int64_t b_is_f32,
      int64_t has_init_idx, int64_t init_is_i32, int64_t init_stride,
      int64_t has_final_idx, int64_t final_is_i32, int64_t final_stride,
      int64_t has_cu, int64_t cu_is_i32) {
    B_ = B;
    tokens_ = tokens;
    C_ = C;
    pool_ = pool;
    qkv_s0_ = qkv_s0;
    out_s0_ = out_s0;
    st_s0_ = st_s0;
    has_bias_ = has_bias;
    apply_silu_ = apply_silu;
    st_is_f32_ = st_is_f32;
    w_is_f32_ = w_is_f32;
    b_is_f32_ = b_is_f32;
    has_init_idx_ = has_init_idx;
    init_is_i32_ = init_is_i32;
    init_stride_ = init_stride;
    has_final_idx_ = has_final_idx;
    final_is_i32_ = final_is_i32;
    final_stride_ = final_stride;
    has_cu_ = has_cu;
    cu_is_i32_ = cu_is_i32;
    init_idx_addr_ = init_idx;
    final_idx_addr_ = final_idx;
    cu_addr_ = cu_seqlens;

    const int64_t max_tok = (tokens > 0) ? tokens : 1;
    qkv_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)qkv,
                            (max_tok - 1) * qkv_s0 + C);
    out_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)out,
                            (max_tok - 1) * out_s0 + C);
    if (st_is_f32_ != 0) {
      st_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)conv_state,
                                 pool * st_s0);
    } else {
      st_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)conv_state,
                                  pool * st_s0);
    }
    if (w_is_f32_ != 0) {
      w_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)weight, C * 4);
    } else {
      w_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)weight, C * 4);
    }
    if (has_bias_ != 0) {
      if (b_is_f32_ != 0) {
        b_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)bias, C);
      } else {
        b_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)bias, C);
      }
    }

    // Up to 32-token vectorized block per iteration (supports both Decode=1 and Prefill=4096+).
    pipe_.InitBuffer(st_bf16_buf_, 192 * 2);
    pipe_.InitBuffer(st_f32_buf_, 192 * 4);
    pipe_.InitBuffer(qkv_bf16_buf_, 32 * 64 * 2);
    pipe_.InitBuffer(x_pad_f32_buf_, 35 * 64 * 4);
    pipe_.InitBuffer(w_bf16_buf_, 256 * 2);
    pipe_.InitBuffer(w_f32_buf_, 256 * 4);
    pipe_.InitBuffer(w0_2d_buf_, 32 * 64 * 4);
    pipe_.InitBuffer(w1_2d_buf_, 32 * 64 * 4);
    pipe_.InitBuffer(w2_2d_buf_, 32 * 64 * 4);
    pipe_.InitBuffer(w3_2d_buf_, 32 * 64 * 4);
    pipe_.InitBuffer(b_bf16_buf_, 64 * 2);
    pipe_.InitBuffer(b_f32_buf_, 32 * 64 * 4);
    pipe_.InitBuffer(acc_f32_buf_, 32 * 64 * 4);
    pipe_.InitBuffer(tmp_f32_buf_, 32 * 64 * 4);
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();
    const int64_t tiles_per_b = C_ / 64;
    const int64_t total_tiles = B_ * tiles_per_b;

    AscendC::LocalTensor<uint16_t> st_u16 = st_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> st_bf16 = st_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> st_f32 = st_f32_buf_.Get<float>();

    AscendC::LocalTensor<uint16_t> qkv_u16 = qkv_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> qkv_bf16 = qkv_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> x_pad_f32 = x_pad_f32_buf_.Get<float>();

    AscendC::LocalTensor<uint16_t> w_u16 = w_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> w_bf16 = w_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> w_f32 = w_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> w0_2d = w0_2d_buf_.Get<float>();
    AscendC::LocalTensor<float> w1_2d = w1_2d_buf_.Get<float>();
    AscendC::LocalTensor<float> w2_2d = w2_2d_buf_.Get<float>();
    AscendC::LocalTensor<float> w3_2d = w3_2d_buf_.Get<float>();

    AscendC::LocalTensor<uint16_t> b_u16 = b_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> b_bf16 = b_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> b_f32 = b_f32_buf_.Get<float>();

    AscendC::LocalTensor<float> acc_f32 = acc_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();

    AscendC::DataCopyExtParams cp_qkv{1, 64 * 2, 0, 0, 0};
    AscendC::DataCopyExtParams cp_st_bf16{1, 192 * 2, 0, 0, 0};
    AscendC::DataCopyExtParams cp_st_f32{1, 192 * 4, 0, 0, 0};
    AscendC::DataCopyExtParams cp_w_bf16{1, 256 * 2, 0, 0, 0};
    AscendC::DataCopyExtParams cp_w_f32{1, 256 * 4, 0, 0, 0};
    AscendC::DataCopyExtParams cp_b_bf16{1, 64 * 2, 0, 0, 0};
    AscendC::DataCopyExtParams cp_b_f32{1, 64 * 4, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};

    for (int64_t tid = block_idx; tid < total_tiles; tid += block_num) {
      const int64_t b = tid / tiles_per_b;
      const int64_t c0 = (tid - b * tiles_per_b) * 64;

      int64_t tok_beg = (B_ == 1 && tokens_ > 1) ? 0 : b;
      int64_t tok_len = (B_ == 1 && tokens_ > 1) ? tokens_ : 1;
      if (has_cu_ != 0) {
        const int64_t beg = ReadIdxGm(cu_addr_, b, cu_is_i32_);
        const int64_t end = ReadIdxGm(cu_addr_, b + 1, cu_is_i32_);
        if (end <= beg || beg < 0 || end > tokens_) {
          continue;
        }
        tok_beg = beg;
        tok_len = end - beg;
      }

      const int64_t r_slot =
          (has_init_idx_ != 0)
              ? ReadIdxGm(init_idx_addr_, b * init_stride_, init_is_i32_)
              : b;
      const int64_t w_slot =
          (has_final_idx_ != 0)
              ? ReadIdxGm(final_idx_addr_, b * final_stride_, final_is_i32_)
              : r_slot;

      // Load weight [256], optional bias [64], and initial state [192] once.
      if (w_is_f32_ != 0) {
        AscendC::DataCopyPad(w_f32, w_f32_gm_[c0 * 4], cp_w_f32, pad_f32);
      } else {
        AscendC::DataCopyPad(w_u16, w_bf16_gm_[c0 * 4], cp_w_bf16, pad_u16);
      }
      if (has_bias_ != 0) {
        if (b_is_f32_ != 0) {
          AscendC::DataCopyPad(b_f32, b_f32_gm_[c0], cp_b_f32, pad_f32);
        } else {
          AscendC::DataCopyPad(b_u16, b_bf16_gm_[c0], cp_b_bf16, pad_u16);
        }
      }
      const bool valid_r = (r_slot >= 0 && r_slot < pool_);
      if (valid_r) {
        if (st_is_f32_ != 0) {
          AscendC::DataCopyPad(st_f32, st_f32_gm_[r_slot * st_s0_ + c0 * 3],
                               cp_st_f32, pad_f32);
        } else {
          AscendC::DataCopyPad(st_u16, st_bf16_gm_[r_slot * st_s0_ + c0 * 3],
                               cp_st_bf16, pad_u16);
        }
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      if (w_is_f32_ == 0) {
        AscendC::Cast(w_f32, w_bf16, AscendC::RoundMode::CAST_NONE, 256);
      }
      if (has_bias_ != 0 && b_is_f32_ == 0) {
        AscendC::Cast(b_f32, b_bf16, AscendC::RoundMode::CAST_NONE, 64);
      }
      if (valid_r && st_is_f32_ == 0) {
        AscendC::Cast(st_f32, st_bf16, AscendC::RoundMode::CAST_NONE, 192);
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      // Unpack 4 tap weight vectors [64] and 3 initial state prefix rows [3, 64].
      for (int32_t i = 0; i < 64; ++i) {
        w0_2d.SetValue(i, w_f32.GetValue(i * 4 + 0));
        w1_2d.SetValue(i, w_f32.GetValue(i * 4 + 1));
        w2_2d.SetValue(i, w_f32.GetValue(i * 4 + 2));
        w3_2d.SetValue(i, w_f32.GetValue(i * 4 + 3));
      }
      if (valid_r) {
        for (int32_t i = 0; i < 64; ++i) {
          x_pad_f32.SetValue(0 * 64 + i, st_f32.GetValue(i * 3 + 0));
          x_pad_f32.SetValue(1 * 64 + i, st_f32.GetValue(i * 3 + 1));
          x_pad_f32.SetValue(2 * 64 + i, st_f32.GetValue(i * 3 + 2));
        }
      } else {
        AscendC::Duplicate(x_pad_f32, 0.0f, 192);
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      const int32_t max_cnt = static_cast<int32_t>((tok_len < 32) ? tok_len : 32);
      if (max_cnt > 1) {
        for (int32_t r = 1; r < max_cnt; ++r) {
          AscendC::Adds(w0_2d[r * 64], w0_2d, 0.0f, 64);
          AscendC::Adds(w1_2d[r * 64], w1_2d, 0.0f, 64);
          AscendC::Adds(w2_2d[r * 64], w2_2d, 0.0f, 64);
          AscendC::Adds(w3_2d[r * 64], w3_2d, 0.0f, 64);
          if (has_bias_ != 0) {
            AscendC::Adds(b_f32[r * 64], b_f32, 0.0f, 64);
          }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      }

      for (int64_t step = 0; step < tok_len; step += 32) {
        const int32_t cnt =
            static_cast<int32_t>(((tok_len - step) < 32) ? (tok_len - step) : 32);
        const int32_t elems = cnt * 64;

        for (int32_t r = 0; r < cnt; ++r) {
          AscendC::DataCopyPad(qkv_u16[r * 64],
                               qkv_gm_[(tok_beg + step + r) * qkv_s0_ + c0],
                               cp_qkv, pad_u16);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Cast(x_pad_f32[192], qkv_bf16, AscendC::RoundMode::CAST_NONE,
                      elems);
        AscendC::Mul(acc_f32, x_pad_f32[0], w0_2d, elems);
        AscendC::Mul(tmp_f32, x_pad_f32[64], w1_2d, elems);
        AscendC::Add(acc_f32, acc_f32, tmp_f32, elems);
        AscendC::Mul(tmp_f32, x_pad_f32[128], w2_2d, elems);
        AscendC::Add(acc_f32, acc_f32, tmp_f32, elems);
        AscendC::Mul(tmp_f32, x_pad_f32[192], w3_2d, elems);
        AscendC::Add(acc_f32, acc_f32, tmp_f32, elems);
        if (has_bias_ != 0) {
          AscendC::Add(acc_f32, acc_f32, b_f32, elems);
        }
        if (apply_silu_ != 0) {
          AscendC::Muls(tmp_f32, acc_f32, -1.0f, elems);
          AscendC::Exp(tmp_f32, tmp_f32, elems);
          AscendC::Adds(tmp_f32, tmp_f32, 1.0f, elems);
          AscendC::Div(acc_f32, acc_f32, tmp_f32, elems);
        }
        AscendC::Cast(qkv_bf16, acc_f32, AscendC::RoundMode::CAST_RINT, elems);
        // Non-overlapping 3-row state window roll via tmp_f32[0..191].
        AscendC::Adds(tmp_f32, x_pad_f32[elems], 0.0f, 192);
        AscendC::Adds(x_pad_f32, tmp_f32, 0.0f, 192);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t r = 0; r < cnt; ++r) {
          AscendC::DataCopyPad(out_gm_[(tok_beg + step + r) * out_s0_ + c0],
                               qkv_u16[r * 64], cp_qkv);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      }

      if (w_slot >= 0 && w_slot < pool_) {
        for (int32_t i = 0; i < 64; ++i) {
          st_f32.SetValue(i * 3 + 0, x_pad_f32.GetValue(0 * 64 + i));
          st_f32.SetValue(i * 3 + 1, x_pad_f32.GetValue(1 * 64 + i));
          st_f32.SetValue(i * 3 + 2, x_pad_f32.GetValue(2 * 64 + i));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        if (st_is_f32_ != 0) {
          AscendC::DataCopyPad(st_f32_gm_[w_slot * st_s0_ + c0 * 3], st_f32,
                               cp_st_f32);
        } else {
          AscendC::Cast(st_bf16, st_f32, AscendC::RoundMode::CAST_RINT, 192);
          AscendC::PipeBarrier<PIPE_ALL>();
          AscendC::DataCopyPad(st_bf16_gm_[w_slot * st_s0_ + c0 * 3], st_u16,
                               cp_st_bf16);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> st_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> st_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> qkv_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> x_pad_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w0_2d_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w1_2d_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w2_2d_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w3_2d_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> b_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> b_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> acc_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;

  AscendC::GlobalTensor<uint16_t> qkv_gm_;
  AscendC::GlobalTensor<uint16_t> out_gm_;
  AscendC::GlobalTensor<uint16_t> st_bf16_gm_;
  AscendC::GlobalTensor<float> st_f32_gm_;
  AscendC::GlobalTensor<uint16_t> w_bf16_gm_;
  AscendC::GlobalTensor<float> w_f32_gm_;
  AscendC::GlobalTensor<uint16_t> b_bf16_gm_;
  AscendC::GlobalTensor<float> b_f32_gm_;
  GM_ADDR init_idx_addr_{nullptr};
  GM_ADDR final_idx_addr_{nullptr};
  GM_ADDR cu_addr_{nullptr};

  int64_t B_{0};
  int64_t tokens_{0};
  int64_t C_{0};
  int64_t pool_{0};
  int64_t qkv_s0_{0};
  int64_t out_s0_{0};
  int64_t st_s0_{0};
  int64_t has_bias_{0};
  int64_t apply_silu_{0};
  int64_t st_is_f32_{0};
  int64_t w_is_f32_{0};
  int64_t b_is_f32_{0};
  int64_t has_init_idx_{0};
  int64_t init_is_i32_{0};
  int64_t init_stride_{1};
  int64_t has_final_idx_{0};
  int64_t final_is_i32_{0};
  int64_t final_stride_{1};
  int64_t has_cu_{0};
  int64_t cu_is_i32_{1};
};

extern "C" __global__ __aicore__ void qwen4_causal_conv1d_decode_bf16(
    GM_ADDR qkv, GM_ADDR weight, GM_ADDR conv_state, GM_ADDR bias,
    GM_ADDR init_idx, GM_ADDR final_idx, GM_ADDR cu_seqlens, GM_ADDR out,
    int64_t B, int64_t tokens, int64_t C, int64_t pool, int64_t qkv_s0,
    int64_t out_s0, int64_t st_s0, int64_t has_bias, int64_t apply_silu,
    int64_t st_is_f32, int64_t w_is_f32, int64_t b_is_f32, int64_t has_init_idx,
    int64_t init_is_i32, int64_t init_stride, int64_t has_final_idx,
    int64_t final_is_i32, int64_t final_stride, int64_t has_cu,
    int64_t cu_is_i32) {
  KernelQwen4CausalConv1dDecodeBf16 op;
  op.Init(qkv, weight, conv_state, bias, init_idx, final_idx, cu_seqlens, out,
          B, tokens, C, pool, qkv_s0, out_s0, st_s0, has_bias, apply_silu,
          st_is_f32, w_is_f32, b_is_f32, has_init_idx, init_is_i32, init_stride,
          has_final_idx, final_is_i32, final_stride, has_cu, cu_is_i32);
  op.Process();
}

// ============================================================================
// 5. Fused GatedDeltaNet Gating (g = -exp(A_log) * softplus(a + dt_bias),
//                                beta_out = sigmoid(b))
// ============================================================================
class KernelQwen4GdnGating {
 public:
  __aicore__ inline KernelQwen4GdnGating() {}

  __aicore__ inline void Init(GM_ADDR A_log, GM_ADDR a, GM_ADDR b,
                              GM_ADDR dt_bias, GM_ADDR g, GM_ADDR beta_out,
                              int64_t N, int64_t S, int64_t H, float beta_sp,
                              float threshold, int64_t A_is_f32,
                              int64_t dt_is_f32, int64_t ab_is_f32,
                              int64_t g_is_f32, int64_t bo_is_f32,
                              int64_t a_s0, int64_t a_s1, int64_t b_s0,
                              int64_t b_s1) {
    N_ = N;
    S_ = S;
    H_ = H;
    beta_sp_ = beta_sp;
    threshold_ = threshold;
    A_is_f32_ = A_is_f32;
    dt_is_f32_ = dt_is_f32;
    ab_is_f32_ = ab_is_f32;
    g_is_f32_ = g_is_f32;
    bo_is_f32_ = bo_is_f32;
    a_s0_ = a_s0;
    a_s1_ = a_s1;
    b_s0_ = b_s0;
    b_s1_ = b_s1;
    ab_contig_ = (a_s1 == H && a_s0 == S * H && b_s1 == H && b_s0 == S * H) ? 1 : 0;
    A_addr_ = A_log;
    dt_addr_ = dt_bias;
    a_addr_ = a;
    b_addr_ = b;

    if (ab_contig_ != 0) {
      if (ab_is_f32_ != 0) {
        a_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)a, N);
        b_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)b, N);
      } else {
        a_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)a, N);
        b_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)b, N);
      }
    }
    if (g_is_f32_ != 0) {
      g_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)g, N);
    } else {
      g_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)g, N);
    }
    if (bo_is_f32_ != 0) {
      bo_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)beta_out, N);
    } else {
      bo_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)beta_out, N);
    }

    pipe_.InitBuffer(a_bf16_buf_, 64 * 2);
    pipe_.InitBuffer(b_bf16_buf_, 64 * 2);
    pipe_.InitBuffer(a_f32_buf_, 64 * 4);
    pipe_.InitBuffer(b_f32_buf_, 64 * 4);
    pipe_.InitBuffer(tmp_f32_buf_, 64 * 4);
    pipe_.InitBuffer(ones_f32_buf_, 64 * 4);

    AscendC::LocalTensor<float> ones = ones_f32_buf_.Get<float>();
    AscendC::Duplicate(ones, 1.0f, 64);
    AscendC::PipeBarrier<PIPE_ALL>();
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    AscendC::LocalTensor<uint16_t> a_u16 = a_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<uint16_t> b_u16 = b_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> a_bf16 = a_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<bfloat16_t> b_bf16 = b_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> a_f32 = a_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> b_f32 = b_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> tmp_f32 = tmp_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> ones_f32 = ones_f32_buf_.Get<float>();

    // Precompute -exp(A_log[h]) and dt_bias[h] for h = 0..H-1 (H <= 128).
    float neg_exp_A[128];
    float dt_local[128];
    const int64_t h_lim = (H_ < 128) ? H_ : 128;
    for (int64_t h = 0; h < h_lim; ++h) {
      float a_val = (A_is_f32_ != 0)
                        ? ((__gm__ float*)(__gm__ void*)A_addr_)[h]
                        : Bf16BitsToFloat(
                              ((__gm__ uint16_t*)(__gm__ void*)A_addr_)[h]);
      a_f32.SetValue(h, a_val);
      dt_local[h] = (dt_is_f32_ != 0)
                        ? ((__gm__ float*)(__gm__ void*)dt_addr_)[h]
                        : Bf16BitsToFloat(
                              ((__gm__ uint16_t*)(__gm__ void*)dt_addr_)[h]);
    }
    for (int64_t h = h_lim; h < 64; ++h) {
      a_f32.SetValue(h, 0.0f);
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    const int32_t h_vec = (h_lim <= 64) ? 64 : 128;
    if (h_vec == 64) {
      AscendC::Exp(tmp_f32, a_f32, 64);
      AscendC::Muls(tmp_f32, tmp_f32, -1.0f, 64);
      AscendC::PipeBarrier<PIPE_ALL>();
      for (int64_t h = 0; h < h_lim; ++h) {
        neg_exp_A[h] = tmp_f32.GetValue(h);
      }
    } else {
      for (int64_t base = 0; base < h_lim; base += 64) {
        int64_t cnt = ((h_lim - base) < 64) ? (h_lim - base) : 64;
        for (int64_t i = 0; i < cnt; ++i) {
          float av = (A_is_f32_ != 0)
                         ? ((__gm__ float*)(__gm__ void*)A_addr_)[base + i]
                         : Bf16BitsToFloat(
                               ((__gm__ uint16_t*)(__gm__ void*)A_addr_)[base + i]);
          a_f32.SetValue(i, av);
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::Exp(tmp_f32, a_f32, 64);
        AscendC::Muls(tmp_f32, tmp_f32, -1.0f, 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int64_t i = 0; i < cnt; ++i) {
          neg_exp_A[base + i] = tmp_f32.GetValue(i);
        }
      }
    }

    const float inv_beta = 1.0f / beta_sp_;
    const int64_t num_tiles = (N_ + 63) / 64;
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};

    for (int64_t tid = block_idx; tid < num_tiles; tid += block_num) {
      const int64_t off = tid * 64;
      const int64_t cnt = ((N_ - off) < 64) ? (N_ - off) : 64;

      if (ab_contig_ != 0) {
        if (ab_is_f32_ != 0) {
          AscendC::DataCopyExtParams cp_in{
              1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
          AscendC::DataCopyPad(a_f32, a_f32_gm_[off], cp_in, pad_f32);
          AscendC::DataCopyPad(b_f32, b_f32_gm_[off], cp_in, pad_f32);
          AscendC::PipeBarrier<PIPE_ALL>();
        } else {
          AscendC::DataCopyExtParams cp_in{
              1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
          AscendC::DataCopyPad(a_u16, a_bf16_gm_[off], cp_in, pad_u16);
          AscendC::DataCopyPad(b_u16, b_bf16_gm_[off], cp_in, pad_u16);
          AscendC::PipeBarrier<PIPE_ALL>();
          AscendC::Cast(a_f32, a_bf16, AscendC::RoundMode::CAST_NONE, 64);
          AscendC::Cast(b_f32, b_bf16, AscendC::RoundMode::CAST_NONE, 64);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
      } else {
        __gm__ float* af32_p = (__gm__ float*)(__gm__ void*)a_addr_;
        __gm__ float* bf32_p = (__gm__ float*)(__gm__ void*)b_addr_;
        __gm__ uint16_t* abf16_p = (__gm__ uint16_t*)(__gm__ void*)a_addr_;
        __gm__ uint16_t* bbf16_p = (__gm__ uint16_t*)(__gm__ void*)b_addr_;
        for (int64_t i = 0; i < cnt; ++i) {
          const int64_t flat = off + i;
          const int64_t h = flat % H_;
          const int64_t rem = flat / H_;
          const int64_t s = rem % S_;
          const int64_t bi = rem / S_;
          const int64_t a_off = bi * a_s0_ + s * a_s1_ + h;
          const int64_t b_off = bi * b_s0_ + s * b_s1_ + h;
          if (ab_is_f32_ != 0) {
            a_f32.SetValue(i, af32_p[a_off]);
            b_f32.SetValue(i, bf32_p[b_off]);
          } else {
            a_f32.SetValue(i, Bf16BitsToFloat(abf16_p[a_off]));
            b_f32.SetValue(i, Bf16BitsToFloat(bbf16_p[b_off]));
          }
        }
        AscendC::PipeBarrier<PIPE_ALL>();
      }

      // Add dt_bias[h] and clamp exponent input for safe vector Exp/Ln.
      float raw_x[64];
      for (int64_t i = 0; i < cnt; ++i) {
        const int64_t h = (off + i) % H_;
        const float x = a_f32.GetValue(i) + dt_local[h];
        raw_x[i] = x;
        const float bx = beta_sp_ * x;
        a_f32.SetValue(i, (bx > threshold_) ? 0.0f : bx);
      }
      for (int64_t i = cnt; i < 64; ++i) {
        raw_x[i] = 0.0f;
        a_f32.SetValue(i, 0.0f);
        b_f32.SetValue(i, 0.0f);
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      // Vectorized softplus: u = exp(bx), ln(1 + u) / beta_sp with small-u log1p guard
      AscendC::Exp(tmp_f32, a_f32, 64);
      AscendC::PipeBarrier<PIPE_ALL>();
      float exp_bx[64];
      for (int64_t i = 0; i < cnt; ++i) {
        exp_bx[i] = tmp_f32.GetValue(i);
      }
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::Adds(tmp_f32, tmp_f32, 1.0f, 64);
      AscendC::Ln(a_f32, tmp_f32, 64);
      AscendC::Muls(a_f32, a_f32, inv_beta, 64);

      // Vectorized sigmoid(b)
      AscendC::Muls(tmp_f32, b_f32, -1.0f, 64);
      AscendC::Exp(tmp_f32, tmp_f32, 64);
      AscendC::Adds(tmp_f32, tmp_f32, 1.0f, 64);
      AscendC::Div(b_f32, ones_f32, tmp_f32, 64);
      AscendC::PipeBarrier<PIPE_ALL>();

      for (int64_t i = 0; i < cnt; ++i) {
        const int64_t h = (off + i) % H_;
        const float x = raw_x[i];
        float sp;
        if (beta_sp_ * x > threshold_) {
          sp = x;
        } else if (exp_bx[i] < 1e-3f) {
          const float u = exp_bx[i];
          sp = (u * (1.0f - 0.5f * u)) * inv_beta;
        } else {
          const float v = a_f32.GetValue(i);
          sp = (v > 0.0f) ? v : 0.0f;
        }
        a_f32.SetValue(i, neg_exp_A[h] * sp);
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      if (g_is_f32_ != 0) {
        AscendC::DataCopyExtParams cp_g{
            1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
        AscendC::DataCopyPad(g_f32_gm_[off], a_f32, cp_g);
      } else {
        AscendC::Cast(a_bf16, a_f32, AscendC::RoundMode::CAST_RINT, 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp_g{
            1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
        AscendC::DataCopyPad(g_bf16_gm_[off], a_u16, cp_g);
      }

      if (bo_is_f32_ != 0) {
        AscendC::DataCopyExtParams cp_bo{
            1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
        AscendC::DataCopyPad(bo_f32_gm_[off], b_f32, cp_bo);
      } else {
        AscendC::Cast(b_bf16, b_f32, AscendC::RoundMode::CAST_RINT, 64);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyExtParams cp_bo{
            1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
        AscendC::DataCopyPad(bo_bf16_gm_[off], b_u16, cp_bo);
      }
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> a_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> b_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> a_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> b_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> ones_f32_buf_;

  AscendC::GlobalTensor<uint16_t> a_bf16_gm_;
  AscendC::GlobalTensor<uint16_t> b_bf16_gm_;
  AscendC::GlobalTensor<float> a_f32_gm_;
  AscendC::GlobalTensor<float> b_f32_gm_;
  AscendC::GlobalTensor<uint16_t> g_bf16_gm_;
  AscendC::GlobalTensor<float> g_f32_gm_;
  AscendC::GlobalTensor<uint16_t> bo_bf16_gm_;
  AscendC::GlobalTensor<float> bo_f32_gm_;
  GM_ADDR A_addr_{nullptr};
  GM_ADDR dt_addr_{nullptr};
  GM_ADDR a_addr_{nullptr};
  GM_ADDR b_addr_{nullptr};

  int64_t N_{0};
  int64_t S_{0};
  int64_t H_{0};
  float beta_sp_{1.0f};
  float threshold_{20.0f};
  int64_t A_is_f32_{0};
  int64_t dt_is_f32_{0};
  int64_t ab_is_f32_{0};
  int64_t g_is_f32_{1};
  int64_t bo_is_f32_{0};
  int64_t a_s0_{0}, a_s1_{0};
  int64_t b_s0_{0}, b_s1_{0};
  int64_t ab_contig_{1};
};

extern "C" __global__ __aicore__ void qwen4_gdn_gating(
    GM_ADDR A_log, GM_ADDR a, GM_ADDR b, GM_ADDR dt_bias, GM_ADDR g,
    GM_ADDR beta_out, int64_t N, int64_t S, int64_t H, float beta_sp,
    float threshold, int64_t A_is_f32, int64_t dt_is_f32, int64_t ab_is_f32,
    int64_t g_is_f32, int64_t bo_is_f32, int64_t a_s0, int64_t a_s1,
    int64_t b_s0, int64_t b_s1) {
  KernelQwen4GdnGating op;
  op.Init(A_log, a, b, dt_bias, g, beta_out, N, S, H, beta_sp, threshold,
          A_is_f32, dt_is_f32, ab_is_f32, g_is_f32, bo_is_f32, a_s0, a_s1,
          b_s0, b_s1);
  op.Process();
}

// ============================================================================
// 6. Fused GDN Q/K L2-Norm + Strided Q/K/V Pack (D = 128, BF16 output)
// ============================================================================
class KernelQwen4GdnPrepBf16 {
 public:
  __aicore__ inline KernelQwen4GdnPrepBf16() {}

  __aicore__ inline void Init(
      GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR idx_in, GM_ADDR beta_in,
      GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR idx_i32_out,
      GM_ADDR beta_bf16_out, int64_t B, int64_t T, int64_t Hk, int64_t Hv,
      int64_t q_s0, int64_t q_s1, int64_t q_s2, int64_t k_s0, int64_t k_s1,
      int64_t k_s2, int64_t v_s0, int64_t v_s1, int64_t v_s2,
      int64_t use_qk_l2norm, int64_t qkv_is_f32, int64_t has_idx,
      int64_t idx_is_i32, int64_t idx_stride, int64_t has_beta,
      int64_t beta_is_f32, int64_t beta_s0, int64_t beta_s1) {
    B_ = B;
    T_ = T;
    N_ = B * T;
    Hk_ = Hk;
    Hv_ = Hv;
    q_s0_ = q_s0;
    q_s1_ = q_s1;
    q_s2_ = q_s2;
    k_s0_ = k_s0;
    k_s1_ = k_s1;
    k_s2_ = k_s2;
    v_s0_ = v_s0;
    v_s1_ = v_s1;
    v_s2_ = v_s2;
    use_qk_l2norm_ = use_qk_l2norm;
    qkv_is_f32_ = qkv_is_f32;
    has_idx_ = has_idx;
    idx_is_i32_ = idx_is_i32;
    idx_stride_ = idx_stride;
    idx_in_addr_ = idx_in;
    has_beta_ = has_beta;
    beta_is_f32_ = beta_is_f32;
    beta_s0_ = beta_s0;
    beta_s1_ = beta_s1;
    beta_in_addr_ = beta_in;

    const int64_t q_span = (B - 1) * q_s0 + (T - 1) * q_s1 + (Hk - 1) * q_s2 + 128;
    const int64_t k_span = (B - 1) * k_s0 + (T - 1) * k_s1 + (Hk - 1) * k_s2 + 128;
    const int64_t v_span = (B - 1) * v_s0 + (T - 1) * v_s1 + (Hv - 1) * v_s2 + 128;
    if (qkv_is_f32_ != 0) {
      q_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)q, q_span);
      k_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)k, k_span);
      v_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)v, v_span);
    } else {
      q_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)q, q_span);
      k_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)k, k_span);
      v_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)v, v_span);
    }
    q_out_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)q_out,
                              N_ * Hk * 128);
    k_out_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)k_out,
                              N_ * Hk * 128);
    v_out_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)v_out,
                              N_ * Hv * 128);
    if (has_idx_ != 0) {
      idx_out_gm_.SetGlobalBuffer((__gm__ int32_t*)(__gm__ void*)idx_i32_out, B);
    }
    if (has_beta_ != 0) {
      beta_out_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)beta_bf16_out,
                                   N_ * Hv);
      beta_contig_ = (beta_s1 == Hv && beta_s0 == T * Hv) ? 1 : 0;
      if (beta_contig_ != 0) {
        if (beta_is_f32_ != 0) {
          beta_in_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)beta_in,
                                          N_ * Hv);
        } else {
          beta_in_bf16_gm_.SetGlobalBuffer(
              (__gm__ uint16_t*)(__gm__ void*)beta_in, N_ * Hv);
        }
      }
    }

    pipe_.InitBuffer(bf16_buf_, 128 * 2);
    pipe_.InitBuffer(f32_buf_, 128 * 4);
    pipe_.InitBuffer(sq_f32_buf_, 128 * 4);
    pipe_.InitBuffer(reduce_tmp_buf_, 64);
    pipe_.InitBuffer(sum_buf_, 32);
    if (has_idx_ != 0) {
      pipe_.InitBuffer(idx_buf_, 512 * 4);
    }
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    AscendC::LocalTensor<uint16_t> u16_loc = bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> bf16_loc = bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> f32_loc = f32_buf_.Get<float>();
    AscendC::LocalTensor<float> sq_loc = sq_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> r_tmp = reduce_tmp_buf_.Get<float>();
    AscendC::LocalTensor<float> s_loc = sum_buf_.Get<float>();

    AscendC::DataCopyExtParams cp_bf16{1, 128 * 2, 0, 0, 0};
    AscendC::DataCopyExtParams cp_f32{1, 128 * 4, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};

    const int64_t heads_per_tok = 2 * Hk_ + Hv_;
    const int64_t total_items = N_ * heads_per_tok;

    for (int64_t item = block_idx; item < total_items; item += block_num) {
      const int64_t n = item / heads_per_tok;
      const int64_t rem = item - n * heads_per_tok;
      const int64_t b = n / T_;
      const int64_t t = n - b * T_;

      if (rem < Hk_) {
        const int64_t h = rem;
        const int64_t src_off = b * q_s0_ + t * q_s1_ + h * q_s2_;
        const int64_t dst_off = (n * Hk_ + h) * 128;
        if (qkv_is_f32_ != 0) {
          AscendC::DataCopyPad(f32_loc, q_f32_gm_[src_off], cp_f32, pad_f32);
          AscendC::PipeBarrier<PIPE_ALL>();
        } else {
          AscendC::DataCopyPad(u16_loc, q_bf16_gm_[src_off], cp_bf16, pad_u16);
          AscendC::PipeBarrier<PIPE_ALL>();
          if (use_qk_l2norm_ != 0) {
            AscendC::Cast(f32_loc, bf16_loc, AscendC::RoundMode::CAST_NONE, 128);
          }
        }
        if (use_qk_l2norm_ != 0 || qkv_is_f32_ != 0) {
          if (use_qk_l2norm_ != 0) {
            AscendC::Mul(sq_loc, f32_loc, f32_loc, 128);
            AscendC::ReduceSum(s_loc, sq_loc, r_tmp, 128);
            AscendC::PipeBarrier<PIPE_ALL>();
            float ss = s_loc.GetValue(0) + 1e-6f;
            float rstd = FastInvSqrtF32(ss);
            AscendC::Muls(f32_loc, f32_loc, rstd, 128);
          }
          AscendC::Cast(bf16_loc, f32_loc, AscendC::RoundMode::CAST_RINT, 128);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyPad(q_out_gm_[dst_off], u16_loc, cp_bf16);
        AscendC::PipeBarrier<PIPE_ALL>();
      } else if (rem < 2 * Hk_) {
        const int64_t h = rem - Hk_;
        const int64_t src_off = b * k_s0_ + t * k_s1_ + h * k_s2_;
        const int64_t dst_off = (n * Hk_ + h) * 128;
        if (qkv_is_f32_ != 0) {
          AscendC::DataCopyPad(f32_loc, k_f32_gm_[src_off], cp_f32, pad_f32);
          AscendC::PipeBarrier<PIPE_ALL>();
        } else {
          AscendC::DataCopyPad(u16_loc, k_bf16_gm_[src_off], cp_bf16, pad_u16);
          AscendC::PipeBarrier<PIPE_ALL>();
          if (use_qk_l2norm_ != 0) {
            AscendC::Cast(f32_loc, bf16_loc, AscendC::RoundMode::CAST_NONE, 128);
          }
        }
        if (use_qk_l2norm_ != 0 || qkv_is_f32_ != 0) {
          if (use_qk_l2norm_ != 0) {
            AscendC::Mul(sq_loc, f32_loc, f32_loc, 128);
            AscendC::ReduceSum(s_loc, sq_loc, r_tmp, 128);
            AscendC::PipeBarrier<PIPE_ALL>();
            float ss = s_loc.GetValue(0) + 1e-6f;
            float rstd = FastInvSqrtF32(ss);
            AscendC::Muls(f32_loc, f32_loc, rstd, 128);
          }
          AscendC::Cast(bf16_loc, f32_loc, AscendC::RoundMode::CAST_RINT, 128);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyPad(k_out_gm_[dst_off], u16_loc, cp_bf16);
        AscendC::PipeBarrier<PIPE_ALL>();
      } else {
        const int64_t h = rem - 2 * Hk_;
        const int64_t src_off = b * v_s0_ + t * v_s1_ + h * v_s2_;
        const int64_t dst_off = (n * Hv_ + h) * 128;
        if (qkv_is_f32_ != 0) {
          AscendC::DataCopyPad(f32_loc, v_f32_gm_[src_off], cp_f32, pad_f32);
          AscendC::PipeBarrier<PIPE_ALL>();
          AscendC::Cast(bf16_loc, f32_loc, AscendC::RoundMode::CAST_RINT, 128);
          AscendC::PipeBarrier<PIPE_ALL>();
        } else {
          AscendC::DataCopyPad(u16_loc, v_bf16_gm_[src_off], cp_bf16, pad_u16);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyPad(v_out_gm_[dst_off], u16_loc, cp_bf16);
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }

    if (has_beta_ != 0) {
      const int64_t n_beta = N_ * Hv_;
      if (beta_contig_ != 0) {
        const int64_t b_tiles = (n_beta + 127) / 128;
        for (int64_t tid = block_idx; tid < b_tiles; tid += block_num) {
          const int64_t off = tid * 128;
          const int64_t cnt = ((n_beta - off) < 128) ? (n_beta - off) : 128;
          if (beta_is_f32_ != 0) {
            if (cnt < 128) {
              AscendC::Duplicate(f32_loc, 0.0f, 128);
              AscendC::PipeBarrier<PIPE_ALL>();
            }
            AscendC::DataCopyExtParams cp_in{
                1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
            AscendC::DataCopyPad(f32_loc, beta_in_f32_gm_[off], cp_in, pad_f32);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(bf16_loc, f32_loc, AscendC::RoundMode::CAST_RINT,
                          128);
            AscendC::PipeBarrier<PIPE_ALL>();
          } else {
            AscendC::DataCopyExtParams cp_in{
                1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
            AscendC::DataCopyPad(u16_loc, beta_in_bf16_gm_[off], cp_in,
                                 pad_u16);
            AscendC::PipeBarrier<PIPE_ALL>();
          }
          AscendC::DataCopyExtParams cp_out{
              1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
          AscendC::DataCopyPad(beta_out_gm_[off], u16_loc, cp_out);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
      } else {
        const int64_t b_tiles = (n_beta + 63) / 64;
        __gm__ float* bf32_p = (__gm__ float*)(__gm__ void*)beta_in_addr_;
        __gm__ uint16_t* bbf16_p =
            (__gm__ uint16_t*)(__gm__ void*)beta_in_addr_;
        for (int64_t tid = block_idx; tid < b_tiles; tid += block_num) {
          const int64_t off = tid * 64;
          const int64_t cnt = ((n_beta - off) < 64) ? (n_beta - off) : 64;
          for (int64_t i = 0; i < cnt; ++i) {
            const int64_t flat = off + i;
            const int64_t h = flat % Hv_;
            const int64_t rem = flat / Hv_;
            const int64_t t = rem % T_;
            const int64_t b = rem / T_;
            const int64_t s_off = b * beta_s0_ + t * beta_s1_ + h;
            const uint16_t bits =
                (beta_is_f32_ != 0) ? FloatToBf16BitsRne(bf32_p[s_off])
                                    : bbf16_p[s_off];
            u16_loc.SetValue(i, bits);
          }
          AscendC::PipeBarrier<PIPE_ALL>();
          AscendC::DataCopyExtParams cp_beta{
              1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
          AscendC::DataCopyPad(beta_out_gm_[off], u16_loc, cp_beta);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
      }
    }

    if (has_idx_ != 0 && block_idx == 0 && B_ <= 512) {
      AscendC::LocalTensor<int32_t> idx_loc = idx_buf_.Get<int32_t>();
      for (int64_t b = 0; b < B_; ++b) {
        idx_loc.SetValue(
            b, static_cast<int32_t>(
                   ReadIdxGm(idx_in_addr_, b * idx_stride_, idx_is_i32_)));
      }
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopyExtParams cp_idx{
          1, static_cast<uint32_t>(B_ * 4), 0, 0, 0};
      AscendC::DataCopyPad(idx_out_gm_, idx_loc, cp_idx);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sq_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> reduce_tmp_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sum_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> idx_buf_;

  AscendC::GlobalTensor<uint16_t> q_bf16_gm_;
  AscendC::GlobalTensor<uint16_t> k_bf16_gm_;
  AscendC::GlobalTensor<uint16_t> v_bf16_gm_;
  AscendC::GlobalTensor<float> q_f32_gm_;
  AscendC::GlobalTensor<float> k_f32_gm_;
  AscendC::GlobalTensor<float> v_f32_gm_;
  AscendC::GlobalTensor<uint16_t> q_out_gm_;
  AscendC::GlobalTensor<uint16_t> k_out_gm_;
  AscendC::GlobalTensor<uint16_t> v_out_gm_;
  AscendC::GlobalTensor<int32_t> idx_out_gm_;
  AscendC::GlobalTensor<float> beta_in_f32_gm_;
  AscendC::GlobalTensor<uint16_t> beta_in_bf16_gm_;
  AscendC::GlobalTensor<uint16_t> beta_out_gm_;
  GM_ADDR idx_in_addr_{nullptr};
  GM_ADDR beta_in_addr_{nullptr};

  int64_t B_{0};
  int64_t T_{0};
  int64_t N_{0};
  int64_t Hk_{0};
  int64_t Hv_{0};
  int64_t q_s0_{0}, q_s1_{0}, q_s2_{0};
  int64_t k_s0_{0}, k_s1_{0}, k_s2_{0};
  int64_t v_s0_{0}, v_s1_{0}, v_s2_{0};
  int64_t use_qk_l2norm_{1};
  int64_t qkv_is_f32_{0};
  int64_t has_idx_{0};
  int64_t idx_is_i32_{0};
  int64_t idx_stride_{1};
  int64_t has_beta_{0};
  int64_t beta_is_f32_{0};
  int64_t beta_contig_{0};
  int64_t beta_s0_{0}, beta_s1_{0};
};

extern "C" __global__ __aicore__ void qwen4_gdn_prep_bf16(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR idx_in, GM_ADDR beta_in,
    GM_ADDR q_out, GM_ADDR k_out, GM_ADDR v_out, GM_ADDR idx_i32_out,
    GM_ADDR beta_bf16_out, int64_t B, int64_t T, int64_t Hk, int64_t Hv,
    int64_t q_s0, int64_t q_s1, int64_t q_s2, int64_t k_s0, int64_t k_s1,
    int64_t k_s2, int64_t v_s0, int64_t v_s1, int64_t v_s2,
    int64_t use_qk_l2norm, int64_t qkv_is_f32, int64_t has_idx,
    int64_t idx_is_i32, int64_t idx_stride, int64_t has_beta,
    int64_t beta_is_f32, int64_t beta_s0, int64_t beta_s1) {
  KernelQwen4GdnPrepBf16 op;
  op.Init(q, k, v, idx_in, beta_in, q_out, k_out, v_out, idx_i32_out,
          beta_bf16_out, B, T, Hk, Hv, q_s0, q_s1, q_s2, k_s0, k_s1, k_s2, v_s0,
          v_s1, v_s2, use_qk_l2norm, qkv_is_f32, has_idx, idx_is_i32,
          idx_stride, has_beta, beta_is_f32, beta_s0, beta_s1);
  op.Process();
}

// ============================================================================
// 7. Fused GDN State Gather (FP32 -> BF16) & Scatter (BF16 -> FP32)
// ============================================================================
class KernelQwen4StateXfer {
 public:
  __aicore__ inline KernelQwen4StateXfer() {}

  __aicore__ inline void Init(GM_ADDR pool_f32, GM_ADDR st_bf16, GM_ADDR idx,
                              int64_t B, int64_t pool_size,
                              int64_t elems_per_slot, int64_t pool_s0,
                              int64_t has_idx, int64_t idx_is_i32,
                              int64_t idx_stride, int64_t is_scatter) {
    B_ = B;
    pool_size_ = pool_size;
    elems_per_slot_ = elems_per_slot;
    pool_s0_ = pool_s0;
    has_idx_ = has_idx;
    idx_is_i32_ = idx_is_i32;
    idx_stride_ = idx_stride;
    is_scatter_ = is_scatter;
    idx_addr_ = idx;

    pool_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)pool_f32,
                             pool_size * pool_s0);
    st_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)st_bf16,
                           B * elems_per_slot);

    pipe_.InitBuffer(f32_buf_, 1024 * 4);
    pipe_.InitBuffer(bf16_buf_, 1024 * 2);
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();
    const int64_t chunks_per_slot = elems_per_slot_ / 1024;
    const int64_t total_chunks = B_ * chunks_per_slot;

    AscendC::LocalTensor<float> f32_loc = f32_buf_.Get<float>();
    AscendC::LocalTensor<uint16_t> u16_loc = bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> bf16_loc = bf16_buf_.Get<bfloat16_t>();

    AscendC::DataCopyExtParams cp_f32{1, 1024 * 4, 0, 0, 0};
    AscendC::DataCopyExtParams cp_bf16{1, 1024 * 2, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    for (int64_t cid = block_idx; cid < total_chunks; cid += block_num) {
      const int64_t b = cid / chunks_per_slot;
      const int64_t off = (cid - b * chunks_per_slot) * 1024;
      const int64_t slot =
          (has_idx_ != 0) ? ReadIdxGm(idx_addr_, b * idx_stride_, idx_is_i32_)
                          : b;

      if (is_scatter_ == 0) {
        if (slot >= 0 && slot < pool_size_) {
          AscendC::DataCopyPad(f32_loc, pool_gm_[slot * pool_s0_ + off], cp_f32,
                               pad_f32);
          AscendC::PipeBarrier<PIPE_ALL>();
        } else {
          AscendC::Duplicate(f32_loc, 0.0f, 1024);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::Cast(bf16_loc, f32_loc, AscendC::RoundMode::CAST_RINT, 1024);
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopyPad(st_gm_[b * elems_per_slot_ + off], u16_loc,
                             cp_bf16);
        AscendC::PipeBarrier<PIPE_ALL>();
      } else {
        if (slot >= 0 && slot < pool_size_) {
          AscendC::DataCopyPad(u16_loc, st_gm_[b * elems_per_slot_ + off],
                               cp_bf16, pad_u16);
          AscendC::PipeBarrier<PIPE_ALL>();
          AscendC::Cast(f32_loc, bf16_loc, AscendC::RoundMode::CAST_NONE, 1024);
          AscendC::PipeBarrier<PIPE_ALL>();
          AscendC::DataCopyPad(pool_gm_[slot * pool_s0_ + off], f32_loc, cp_f32);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
      }
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bf16_buf_;

  AscendC::GlobalTensor<float> pool_gm_;
  AscendC::GlobalTensor<uint16_t> st_gm_;
  GM_ADDR idx_addr_{nullptr};

  int64_t B_{0};
  int64_t pool_size_{0};
  int64_t elems_per_slot_{0};
  int64_t pool_s0_{0};
  int64_t has_idx_{0};
  int64_t idx_is_i32_{0};
  int64_t idx_stride_{1};
  int64_t is_scatter_{0};
};

extern "C" __global__ __aicore__ void qwen4_state_xfer_f32_bf16(
    GM_ADDR pool_f32, GM_ADDR st_bf16, GM_ADDR idx, int64_t B,
    int64_t pool_size, int64_t elems_per_slot, int64_t pool_s0, int64_t has_idx,
    int64_t idx_is_i32, int64_t idx_stride, int64_t is_scatter) {
  KernelQwen4StateXfer op;
  op.Init(pool_f32, st_bf16, idx, B, pool_size, elems_per_slot, pool_s0,
          has_idx, idx_is_i32, idx_stride, is_scatter);
  op.Process();
}

// ============================================================================
// 8. Fused MoE Expert ID Mapping (caches expert_map[<=1024] in local SRAM!)
//    & Fused MoE Pre-Routing Weight Masking + ID Clamping
// ============================================================================
class KernelQwen4MoeMapIds {
 public:
  __aicore__ inline KernelQwen4MoeMapIds() {}

  __aicore__ inline void Init(GM_ADDR topk_ids, GM_ADDR expert_map,
                              GM_ADDR out_i32, int64_t M, int64_t emap_len,
                              int64_t has_emap, int64_t ids_is_i32,
                              int64_t emap_is_i32) {
    M_ = M;
    emap_len_ = emap_len;
    has_emap_ = has_emap;
    ids_is_i32_ = ids_is_i32;
    emap_is_i32_ = emap_is_i32;
    ids_addr_ = topk_ids;
    emap_addr_ = expert_map;

    out_gm_.SetGlobalBuffer((__gm__ int32_t*)(__gm__ void*)out_i32, M);
    pipe_.InitBuffer(out_buf_, 64 * 4);
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    int32_t emap_local[1024];
    const int64_t lim = (emap_len_ < 1024) ? emap_len_ : 1024;
    if (has_emap_ != 0) {
      for (int64_t i = 0; i < lim; ++i) {
        emap_local[i] =
            static_cast<int32_t>(ReadIdxGm(emap_addr_, i, emap_is_i32_));
      }
    }

    AscendC::LocalTensor<int32_t> out_loc = out_buf_.Get<int32_t>();
    const int64_t num_tiles = (M_ + 63) / 64;

    for (int64_t tid = block_idx; tid < num_tiles; tid += block_num) {
      const int64_t off = tid * 64;
      const int64_t cnt = ((M_ - off) < 64) ? (M_ - off) : 64;

      for (int64_t i = 0; i < cnt; ++i) {
        const int64_t gid = ReadIdxGm(ids_addr_, off + i, ids_is_i32_);
        int32_t lid = static_cast<int32_t>(gid);
        if (has_emap_ != 0) {
          lid = (gid >= 0 && gid < lim) ? emap_local[gid] : -1;
        }
        out_loc.SetValue(i, lid);
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      AscendC::DataCopyExtParams cp{
          1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
      AscendC::DataCopyPad(out_gm_[off], out_loc, cp);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> out_buf_;
  AscendC::GlobalTensor<int32_t> out_gm_;

  GM_ADDR ids_addr_{nullptr};
  GM_ADDR emap_addr_{nullptr};
  int64_t M_{0};
  int64_t emap_len_{0};
  int64_t has_emap_{0};
  int64_t ids_is_i32_{1};
  int64_t emap_is_i32_{1};
};

extern "C" __global__ __aicore__ void qwen4_moe_map_ids(
    GM_ADDR topk_ids, GM_ADDR expert_map, GM_ADDR out_i32, int64_t M,
    int64_t emap_len, int64_t has_emap, int64_t ids_is_i32,
    int64_t emap_is_i32) {
  KernelQwen4MoeMapIds op;
  op.Init(topk_ids, expert_map, out_i32, M, emap_len, has_emap, ids_is_i32,
          emap_is_i32);
  op.Process();
}

class KernelQwen4MoeMaskClampBf16 {
 public:
  __aicore__ inline KernelQwen4MoeMaskClampBf16() {}

  __aicore__ inline void Init(GM_ADDR local_ids_i32, GM_ADDR weights,
                              GM_ADDR masked_w_bf16, GM_ADDR clamped_ids_i32,
                              int64_t M, int64_t E, int64_t w_is_f32) {
    M_ = M;
    E_ = E;
    w_is_f32_ = w_is_f32;
    ids_addr_ = local_ids_i32;
    w_addr_ = weights;

    masked_w_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)masked_w_bf16,
                                 M);
    clamped_gm_.SetGlobalBuffer((__gm__ int32_t*)(__gm__ void*)clamped_ids_i32,
                                M);

    pipe_.InitBuffer(w_buf_, 64 * 2);
    pipe_.InitBuffer(id_buf_, 64 * 4);
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    AscendC::LocalTensor<uint16_t> w_loc = w_buf_.Get<uint16_t>();
    AscendC::LocalTensor<int32_t> id_loc = id_buf_.Get<int32_t>();
    __gm__ int32_t* ids_ptr = (__gm__ int32_t*)(__gm__ void*)ids_addr_;
    __gm__ float* wf32_ptr = (__gm__ float*)(__gm__ void*)w_addr_;
    __gm__ uint16_t* wbf16_ptr = (__gm__ uint16_t*)(__gm__ void*)w_addr_;

    const int32_t e32 = static_cast<int32_t>(E_);
    const int64_t num_tiles = (M_ + 63) / 64;

    for (int64_t tid = block_idx; tid < num_tiles; tid += block_num) {
      const int64_t off = tid * 64;
      const int64_t cnt = ((M_ - off) < 64) ? (M_ - off) : 64;

      for (int64_t i = 0; i < cnt; ++i) {
        const int32_t lid = ids_ptr[off + i];
        if (lid >= 0 && lid < e32) {
          id_loc.SetValue(i, lid);
          const uint16_t wbits =
              (w_is_f32_ != 0) ? FloatToBf16BitsRne(wf32_ptr[off + i])
                               : wbf16_ptr[off + i];
          w_loc.SetValue(i, wbits);
        } else {
          id_loc.SetValue(i, e32);
          w_loc.SetValue(i, 0);
        }
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      AscendC::DataCopyExtParams cp_w{
          1, static_cast<uint32_t>(cnt * 2), 0, 0, 0};
      AscendC::DataCopyExtParams cp_id{
          1, static_cast<uint32_t>(cnt * 4), 0, 0, 0};
      AscendC::DataCopyPad(masked_w_gm_[off], w_loc, cp_w);
      AscendC::DataCopyPad(clamped_gm_[off], id_loc, cp_id);
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> w_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> id_buf_;
  AscendC::GlobalTensor<uint16_t> masked_w_gm_;
  AscendC::GlobalTensor<int32_t> clamped_gm_;

  GM_ADDR ids_addr_{nullptr};
  GM_ADDR w_addr_{nullptr};
  int64_t M_{0};
  int64_t E_{0};
  int64_t w_is_f32_{0};
};

extern "C" __global__ __aicore__ void qwen4_moe_mask_clamp_bf16(
    GM_ADDR local_ids_i32, GM_ADDR weights, GM_ADDR masked_w_bf16,
    GM_ADDR clamped_ids_i32, int64_t M, int64_t E, int64_t w_is_f32) {
  KernelQwen4MoeMaskClampBf16 op;
  op.Init(local_ids_i32, weights, masked_w_bf16, clamped_ids_i32, M, E,
          w_is_f32);
  op.Process();
}

// ============================================================================
// 9. Zero-Copy BF16 SSM State Pool CoW Preparer (0 HBM traffic when init==final)
// ============================================================================
class KernelQwen4PrepareInplaceSsmBf16 {
 public:
  __aicore__ inline KernelQwen4PrepareInplaceSsmBf16() {}

  __aicore__ inline void Init(GM_ADDR pool_bf16, GM_ADDR init_idx,
                              GM_ADDR final_idx, GM_ADDR out_idx_i32, int64_t B,
                              int64_t pool_size, int64_t elems_per_slot,
                              int64_t pool_s0, int64_t init_is_i32,
                              int64_t init_stride, int64_t final_is_i32,
                              int64_t final_stride, int64_t write_out_idx) {
    B_ = B;
    pool_size_ = pool_size;
    elems_per_slot_ = elems_per_slot;
    pool_s0_ = pool_s0;
    init_is_i32_ = init_is_i32;
    init_stride_ = init_stride;
    final_is_i32_ = final_is_i32;
    final_stride_ = final_stride;
    write_out_idx_ = write_out_idx;
    init_addr_ = init_idx;
    final_addr_ = final_idx;

    pool_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)pool_bf16,
                             pool_size * pool_s0);
    if (write_out_idx_ != 0) {
      out_idx_gm_.SetGlobalBuffer((__gm__ int32_t*)(__gm__ void*)out_idx_i32,
                                  B);
      pipe_.InitBuffer(idx_buf_, 512 * 4);
    }
    pipe_.InitBuffer(bf16_buf_, 1024 * 2);
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    if (write_out_idx_ != 0 && block_idx == 0 && B_ <= 512) {
      AscendC::LocalTensor<int32_t> idx_loc = idx_buf_.Get<int32_t>();
      for (int64_t b = 0; b < B_; ++b) {
        idx_loc.SetValue(
            b, static_cast<int32_t>(
                   ReadIdxGm(final_addr_, b * final_stride_, final_is_i32_)));
      }
      AscendC::PipeBarrier<PIPE_ALL>();
      AscendC::DataCopyExtParams cp_idx{
          1, static_cast<uint32_t>(B_ * 4), 0, 0, 0};
      AscendC::DataCopyPad(out_idx_gm_, idx_loc, cp_idx);
      AscendC::PipeBarrier<PIPE_ALL>();
    }

    const int64_t chunks_per_slot = elems_per_slot_ / 1024;
    AscendC::LocalTensor<uint16_t> u16_loc = bf16_buf_.Get<uint16_t>();
    AscendC::DataCopyExtParams cp_bf16{1, 1024 * 2, 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};

    for (int64_t b = 0; b < B_; ++b) {
      const int64_t r_slot =
          ReadIdxGm(init_addr_, b * init_stride_, init_is_i32_);
      const int64_t w_slot =
          ReadIdxGm(final_addr_, b * final_stride_, final_is_i32_);
      if (r_slot == w_slot || w_slot < 0 || w_slot >= pool_size_) {
        continue;
      }
      for (int64_t c = block_idx; c < chunks_per_slot; c += block_num) {
        const int64_t off = c * 1024;
        if (r_slot >= 0 && r_slot < pool_size_) {
          AscendC::DataCopyPad(u16_loc, pool_gm_[r_slot * pool_s0_ + off],
                               cp_bf16, pad_u16);
          AscendC::PipeBarrier<PIPE_ALL>();
        } else {
          AscendC::Duplicate(u16_loc, static_cast<uint16_t>(0), 1024);
          AscendC::PipeBarrier<PIPE_ALL>();
        }
        AscendC::DataCopyPad(pool_gm_[w_slot * pool_s0_ + off], u16_loc,
                             cp_bf16);
        AscendC::PipeBarrier<PIPE_ALL>();
      }
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> idx_buf_;
  AscendC::GlobalTensor<uint16_t> pool_gm_;
  AscendC::GlobalTensor<int32_t> out_idx_gm_;
  GM_ADDR init_addr_{nullptr};
  GM_ADDR final_addr_{nullptr};

  int64_t B_{0};
  int64_t pool_size_{0};
  int64_t elems_per_slot_{0};
  int64_t pool_s0_{0};
  int64_t init_is_i32_{1};
  int64_t init_stride_{1};
  int64_t final_is_i32_{1};
  int64_t final_stride_{1};
  int64_t write_out_idx_{0};
};

extern "C" __global__ __aicore__ void qwen4_prepare_inplace_ssm_bf16(
    GM_ADDR pool_bf16, GM_ADDR init_idx, GM_ADDR final_idx,
    GM_ADDR out_idx_i32, int64_t B, int64_t pool_size, int64_t elems_per_slot,
    int64_t pool_s0, int64_t init_is_i32, int64_t init_stride,
    int64_t final_is_i32, int64_t final_stride, int64_t write_out_idx) {
  KernelQwen4PrepareInplaceSsmBf16 op;
  op.Init(pool_bf16, init_idx, final_idx, out_idx_i32, B, pool_size,
          elems_per_slot, pool_s0, init_is_i32, init_stride, final_is_i32,
          final_stride, write_out_idx);
  op.Process();
}

// ============================================================================
// 10. Fused Multimodal / Partial MRoPE (1D & 2D positions, BF16 Q/K)
// ============================================================================
class KernelQwen4MropeBf16 {
 public:
  __aicore__ inline KernelQwen4MropeBf16() {}

  __aicore__ inline void Init(
      GM_ADDR q, GM_ADDR k, GM_ADDR cos_tbl, GM_ADDR sin_tbl, GM_ADDR pos,
      GM_ADDR axis_i64, GM_ADDR qo, GM_ADDR ko, int64_t tokens, int64_t qheads,
      int64_t kheads, int64_t head_dim, int64_t half_rot, int64_t qs,
      int64_t ks, int64_t qos, int64_t kos, int64_t cs, int64_t ss,
      int64_t cos_max_pos, int64_t p_ndim, int64_t p_s0, int64_t p_s1,
      int64_t p_is_i32, int64_t cs_is_f32, int64_t sn_is_f32) {
    tokens_ = tokens;
    qheads_ = qheads;
    kheads_ = kheads;
    head_dim_ = head_dim;
    half_rot_ = half_rot;
    qs_ = qs;
    ks_ = ks;
    qos_ = qos;
    kos_ = kos;
    cs_ = cs;
    ss_ = ss;
    cos_max_pos_ = cos_max_pos;
    p_ndim_ = p_ndim;
    p_s0_ = p_s0;
    p_s1_ = p_s1;
    p_is_i32_ = p_is_i32;
    cs_is_f32_ = cs_is_f32;
    sn_is_f32_ = sn_is_f32;

    cos_addr_ = cos_tbl;
    sin_addr_ = sin_tbl;
    pos_addr_ = pos;
    axis_addr_ = axis_i64;

    if (qheads > 0) {
      q_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)q,
                            (tokens - 1) * qs + qheads * head_dim);
      qo_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)qo,
                             (tokens - 1) * qos + qheads * head_dim);
    }
    if (kheads > 0) {
      k_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)k,
                            (tokens - 1) * ks + kheads * head_dim);
      ko_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)ko,
                             (tokens - 1) * kos + kheads * head_dim);
    }

    if (cs_is_f32_ != 0) {
      cos_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)cos_tbl,
                                  cos_max_pos * cs);
    } else {
      cos_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)cos_tbl,
                                   cos_max_pos * cs);
    }
    if (sn_is_f32_ != 0) {
      sin_f32_gm_.SetGlobalBuffer((__gm__ float*)(__gm__ void*)sin_tbl,
                                  cos_max_pos * ss);
    } else {
      sin_bf16_gm_.SetGlobalBuffer((__gm__ uint16_t*)(__gm__ void*)sin_tbl,
                                   cos_max_pos * ss);
    }

    pipe_.InitBuffer(head_buf_, 512 * 2);
    pipe_.InitBuffer(tmp_bf16_buf_, 128 * 2);
    pipe_.InitBuffer(cos_f32_buf_, 128 * 4);
    pipe_.InitBuffer(sin_f32_buf_, 128 * 4);
    pipe_.InitBuffer(x_f32_buf_, 128 * 4);
    pipe_.InitBuffer(y_f32_buf_, 128 * 4);
    pipe_.InitBuffer(t0_f32_buf_, 128 * 4);
    pipe_.InitBuffer(t1_f32_buf_, 128 * 4);
  }

  __aicore__ inline void Process() {
    const int64_t block_idx = AscendC::GetBlockIdx();
    const int64_t block_num = AscendC::GetBlockNum();

    int64_t axis_local[128];
    const int64_t hlim = (half_rot_ < 128) ? half_rot_ : 128;
    const bool vec_rot = (hlim > 0) && (hlim <= 128) && (hlim % 16 == 0);
    if (p_ndim_ == 2 && axis_addr_ != nullptr) {
      __gm__ int64_t* ax_p = (__gm__ int64_t*)(__gm__ void*)axis_addr_;
      for (int64_t i = 0; i < hlim; ++i) {
        axis_local[i] = ax_p[i];
      }
    }

    __gm__ float* cf32_p = (__gm__ float*)(__gm__ void*)cos_addr_;
    __gm__ uint16_t* cbf16_p = (__gm__ uint16_t*)(__gm__ void*)cos_addr_;
    __gm__ float* sf32_p = (__gm__ float*)(__gm__ void*)sin_addr_;
    __gm__ uint16_t* sbf16_p = (__gm__ uint16_t*)(__gm__ void*)sin_addr_;

    float cos_val[128];
    float sin_val[128];
    int64_t cached_tok = -1;

    AscendC::LocalTensor<uint16_t> head_u16 = head_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> head_bf16 = head_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<uint16_t> tmp_u16 = tmp_bf16_buf_.Get<uint16_t>();
    AscendC::LocalTensor<bfloat16_t> tmp_bf16 = tmp_bf16_buf_.Get<bfloat16_t>();
    AscendC::LocalTensor<float> cos_f32 = cos_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> sin_f32 = sin_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> x_f32 = x_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> y_f32 = y_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> t0_f32 = t0_f32_buf_.Get<float>();
    AscendC::LocalTensor<float> t1_f32 = t1_f32_buf_.Get<float>();

    AscendC::DataCopyExtParams cp_head{
        1, static_cast<uint32_t>(head_dim_ * 2), 0, 0, 0};
    AscendC::DataCopyExtParams cp_cs_bf16{
        1, static_cast<uint32_t>(hlim * 2), 0, 0, 0};
    AscendC::DataCopyExtParams cp_cs_f32{
        1, static_cast<uint32_t>(hlim * 4), 0, 0, 0};
    AscendC::DataCopyPadExtParams<uint16_t> pad_u16{false, 0, 0, 0};
    AscendC::DataCopyPadExtParams<float> pad_f32{false, 0, 0, 0.0f};

    const int64_t heads_per_tok = qheads_ + kheads_;
    const int64_t total_items = tokens_ * heads_per_tok;
    const int64_t per_core = (total_items + block_num - 1) / block_num;
    const int64_t item_beg = block_idx * per_core;
    const int64_t item_end =
        ((item_beg + per_core) < total_items) ? (item_beg + per_core) : total_items;
    const int32_t h32 = static_cast<int32_t>(hlim);

    for (int64_t item = item_beg; item < item_end; ++item) {
      const int64_t tok = item / heads_per_tok;
      const int64_t h_idx = item - tok * heads_per_tok;

      if (tok != cached_tok) {
        int64_t p0 = 0, p1 = 0, p2 = 0;
        if (p_ndim_ == 1) {
          p0 = ReadIdxGm(pos_addr_, tok * p_s0_, p_is_i32_);
          p1 = p0;
          p2 = p0;
        } else {
          p0 = ReadIdxGm(pos_addr_, 0 * p_s0_ + tok * p_s1_, p_is_i32_);
          p1 = ReadIdxGm(pos_addr_, 1 * p_s0_ + tok * p_s1_, p_is_i32_);
          p2 = ReadIdxGm(pos_addr_, 2 * p_s0_ + tok * p_s1_, p_is_i32_);
        }
        if (p0 < 0) p0 = 0;
        if (p0 >= cos_max_pos_) p0 = cos_max_pos_ - 1;
        if (p1 < 0) p1 = 0;
        if (p1 >= cos_max_pos_) p1 = cos_max_pos_ - 1;
        if (p2 < 0) p2 = 0;
        if (p2 >= cos_max_pos_) p2 = cos_max_pos_ - 1;

        if (vec_rot && (p_ndim_ == 1 || (p0 == p1 && p1 == p2))) {
          if (cs_is_f32_ != 0) {
            AscendC::DataCopyPad(t0_f32, cos_f32_gm_[p0 * cs_], cp_cs_f32,
                                 pad_f32);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(tmp_bf16, t0_f32, AscendC::RoundMode::CAST_RINT, h32);
            AscendC::Cast(cos_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);
          } else {
            AscendC::DataCopyPad(tmp_u16, cos_bf16_gm_[p0 * cs_], cp_cs_bf16,
                                 pad_u16);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(cos_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);
          }
          if (sn_is_f32_ != 0) {
            AscendC::DataCopyPad(t1_f32, sin_f32_gm_[p0 * ss_], cp_cs_f32,
                                 pad_f32);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(tmp_bf16, t1_f32, AscendC::RoundMode::CAST_RINT, h32);
            AscendC::Cast(sin_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);
          } else {
            AscendC::DataCopyPad(tmp_u16, sin_bf16_gm_[p0 * ss_], cp_cs_bf16,
                                 pad_u16);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::Cast(sin_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);
          }
          AscendC::PipeBarrier<PIPE_ALL>();
        } else {
          for (int64_t i = 0; i < hlim; ++i) {
            int64_t pos_i = p0;
            if (p_ndim_ == 2) {
              const int64_t ax = axis_local[i];
              pos_i = (ax == 1) ? p1 : ((ax == 2) ? p2 : p0);
            }
            uint16_t cb = (cs_is_f32_ != 0)
                              ? FloatToBf16BitsRne(cf32_p[pos_i * cs_ + i])
                              : cbf16_p[pos_i * cs_ + i];
            uint16_t sb = (sn_is_f32_ != 0)
                              ? FloatToBf16BitsRne(sf32_p[pos_i * ss_ + i])
                              : sbf16_p[pos_i * ss_ + i];
            const float cv = Bf16BitsToFloat(cb);
            const float sv = Bf16BitsToFloat(sb);
            if (vec_rot) {
              cos_f32.SetValue(i, cv);
              sin_f32.SetValue(i, sv);
            } else {
              cos_val[i] = cv;
              sin_val[i] = sv;
            }
          }
          if (vec_rot) {
            AscendC::PipeBarrier<PIPE_ALL>();
          }
        }
        cached_tok = tok;
      }

      if (h_idx < qheads_) {
        const int64_t in_off = tok * qs_ + h_idx * head_dim_;
        AscendC::DataCopyPad(head_u16, q_gm_[in_off], cp_head, pad_u16);
      } else {
        const int64_t kh = h_idx - qheads_;
        const int64_t in_off = tok * ks_ + kh * head_dim_;
        AscendC::DataCopyPad(head_u16, k_gm_[in_off], cp_head, pad_u16);
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      if (vec_rot) {
        AscendC::Cast(x_f32, head_bf16[0], AscendC::RoundMode::CAST_NONE, h32);
        AscendC::Cast(y_f32, head_bf16[h32], AscendC::RoundMode::CAST_NONE, h32);

        AscendC::Mul(t0_f32, x_f32, cos_f32, h32);
        AscendC::Cast(tmp_bf16, t0_f32, AscendC::RoundMode::CAST_RINT, h32);
        AscendC::Cast(t0_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);

        AscendC::Mul(t1_f32, y_f32, sin_f32, h32);
        AscendC::Cast(tmp_bf16, t1_f32, AscendC::RoundMode::CAST_RINT, h32);
        AscendC::Cast(t1_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);

        AscendC::Sub(t0_f32, t0_f32, t1_f32, h32);
        AscendC::Cast(head_bf16[0], t0_f32, AscendC::RoundMode::CAST_RINT, h32);

        AscendC::Mul(t0_f32, y_f32, cos_f32, h32);
        AscendC::Cast(tmp_bf16, t0_f32, AscendC::RoundMode::CAST_RINT, h32);
        AscendC::Cast(t0_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);

        AscendC::Mul(t1_f32, x_f32, sin_f32, h32);
        AscendC::Cast(tmp_bf16, t1_f32, AscendC::RoundMode::CAST_RINT, h32);
        AscendC::Cast(t1_f32, tmp_bf16, AscendC::RoundMode::CAST_NONE, h32);

        AscendC::Add(t0_f32, t0_f32, t1_f32, h32);
        AscendC::Cast(head_bf16[h32], t0_f32, AscendC::RoundMode::CAST_RINT,
                      h32);
      } else {
        for (int64_t i = 0; i < hlim; ++i) {
          const float x = Bf16BitsToFloat(head_u16.GetValue(i));
          const float y = Bf16BitsToFloat(head_u16.GetValue(half_rot_ + i));
          const float c = cos_val[i];
          const float s = sin_val[i];
          const float xc = Bf16BitsToFloat(FloatToBf16BitsRne(x * c));
          const float ys = Bf16BitsToFloat(FloatToBf16BitsRne(y * s));
          const float yc = Bf16BitsToFloat(FloatToBf16BitsRne(y * c));
          const float xs = Bf16BitsToFloat(FloatToBf16BitsRne(x * s));
          head_u16.SetValue(i, FloatToBf16BitsRne(xc - ys));
          head_u16.SetValue(half_rot_ + i, FloatToBf16BitsRne(yc + xs));
        }
      }
      AscendC::PipeBarrier<PIPE_ALL>();

      if (h_idx < qheads_) {
        const int64_t out_off = tok * qos_ + h_idx * head_dim_;
        AscendC::DataCopyPad(qo_gm_[out_off], head_u16, cp_head);
      } else {
        const int64_t kh = h_idx - qheads_;
        const int64_t out_off = tok * kos_ + kh * head_dim_;
        AscendC::DataCopyPad(ko_gm_[out_off], head_u16, cp_head);
      }
      AscendC::PipeBarrier<PIPE_ALL>();
    }
  }

 private:
  AscendC::TPipe pipe_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> head_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> tmp_bf16_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> cos_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> sin_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> x_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> y_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> t0_f32_buf_;
  AscendC::TBuf<AscendC::TPosition::VECCALC> t1_f32_buf_;
  AscendC::GlobalTensor<uint16_t> q_gm_;
  AscendC::GlobalTensor<uint16_t> k_gm_;
  AscendC::GlobalTensor<uint16_t> qo_gm_;
  AscendC::GlobalTensor<uint16_t> ko_gm_;
  AscendC::GlobalTensor<float> cos_f32_gm_;
  AscendC::GlobalTensor<uint16_t> cos_bf16_gm_;
  AscendC::GlobalTensor<float> sin_f32_gm_;
  AscendC::GlobalTensor<uint16_t> sin_bf16_gm_;

  GM_ADDR cos_addr_{nullptr};
  GM_ADDR sin_addr_{nullptr};
  GM_ADDR pos_addr_{nullptr};
  GM_ADDR axis_addr_{nullptr};

  int64_t tokens_{0};
  int64_t qheads_{0};
  int64_t kheads_{0};
  int64_t head_dim_{0};
  int64_t half_rot_{0};
  int64_t qs_{0}, ks_{0}, qos_{0}, kos_{0}, cs_{0}, ss_{0};
  int64_t cos_max_pos_{0};
  int64_t p_ndim_{1}, p_s0_{1}, p_s1_{1};
  int64_t p_is_i32_{0}, cs_is_f32_{0}, sn_is_f32_{0};
};

extern "C" __global__ __aicore__ void qwen4_mrope_bf16(
    GM_ADDR q, GM_ADDR k, GM_ADDR cos_tbl, GM_ADDR sin_tbl, GM_ADDR pos,
    GM_ADDR axis_i64, GM_ADDR qo, GM_ADDR ko, int64_t tokens, int64_t qheads,
    int64_t kheads, int64_t head_dim, int64_t half_rot, int64_t qs, int64_t ks,
    int64_t qos, int64_t kos, int64_t cs, int64_t ss, int64_t cos_max_pos,
    int64_t p_ndim, int64_t p_s0, int64_t p_s1, int64_t p_is_i32,
    int64_t cs_is_f32, int64_t sn_is_f32) {
  KernelQwen4MropeBf16 op;
  op.Init(q, k, cos_tbl, sin_tbl, pos, axis_i64, qo, ko, tokens, qheads, kheads,
          head_dim, half_rot, qs, ks, qos, kos, cs, ss, cos_max_pos, p_ndim,
          p_s0, p_s1, p_is_i32, cs_is_f32, sn_is_f32);
  op.Process();
}

namespace {
__aicore__ inline float QsaBF(float x) {
  return Bf16BitsToFloat(FloatToBf16BitsRne(x));
}

__aicore__ inline int64_t ClipRow(int64_t p, int64_t n) {
  return p < 0 ? 0 : (p < n ? p : n - 1);
}

// Pooling, normalization and each rotary product have separate BF16 boundaries.
__aicore__ inline void QsaNormalizeRotate(
    AscendC::LocalTensor<float> data, GM_ADDR weight, GM_ADDR cs, GM_ADDR dst,
    int64_t offset, int64_t axis0, int64_t axis1, int64_t axis2, int32_t sh,
    int32_t sw, int32_t rope, int32_t bytes, float eps) {
  auto w = reinterpret_cast<__gm__ uint16_t*>(weight);
  auto result = reinterpret_cast<__gm__ uint16_t*>(dst) + offset;
  float sum = 0.0f;
  for (int j = 0; j < 128; ++j) {
    float x = data.GetValue(j);
    sum += x * x;
  }
  float scale = FastInvSqrtF32(sum / 128.0f + eps);
  for (int j = 0; j < 128; ++j) {
    float v = data.GetValue(j) * scale * (1.0f + Bf16BitsToFloat(w[j]));
    if (j >= rope) result[j] = FloatToBf16BitsRne(v);
    else data.SetValue(j, QsaBF(v));
  }
  for (int j = 0; j < rope / 2; ++j) {
    int64_t row = (j % 3 == 1 && j < 3 * sh) ? axis1 :
                  (j % 3 == 2 && j < 3 * sw) ? axis2 : axis0;
    int64_t a = row + j;
    int64_t b = a + rope / 2;
    auto cache = reinterpret_cast<__gm__ uint16_t*>(cs);
    float c = bytes == 2 ? Bf16BitsToFloat(cache[a]) : reinterpret_cast<__gm__ float*>(cs)[a];
    float s = bytes == 2 ? Bf16BitsToFloat(cache[b]) : reinterpret_cast<__gm__ float*>(cs)[b];
    float x = data.GetValue(j), y = data.GetValue(j + rope / 2);
    result[j] = FloatToBf16BitsRne(QsaBF(x * c) - QsaBF(y * s));
    result[j + rope / 2] = FloatToBf16BitsRne(QsaBF(y * c) + QsaBF(x * s));
  }
}
}  // namespace

extern "C" __global__ __aicore__ void triton_qsa_rmsnorm_mrope(
    GM_ADDR x, GM_ADDR weight, GM_ADDR cache, GM_ADDR pos, GM_ADDR out,
    int64_t n, int64_t heads, int64_t ts, int64_t hs, int64_t npos,
    int64_t cs, int64_t axis, int64_t ps, int64_t pa, int32_t pw,
    int32_t cw, int32_t sh, int32_t sw, int32_t rope, float eps) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 128 * sizeof(float));
  auto data = buf.Get<float>();
  for (int64_t i = AscendC::GetBlockIdx(); i < n * heads; i += AscendC::GetBlockNum()) {
    int64_t t = i / heads;
    auto row = reinterpret_cast<__gm__ uint16_t*>(x) + t * ts + (i % heads) * hs;
    for (int j = 0; j < 128; ++j) data.SetValue(j, Bf16BitsToFloat(row[j]));
    int64_t a = t * cs, b = a + axis, c = b + axis;
    if (pw) {
      a = ClipRow(ReadIdxGm(pos, t * ps, pw == 4), npos) * cs;
      b = ClipRow(ReadIdxGm(pos, t * ps + pa, pw == 4), npos) * cs;
      c = ClipRow(ReadIdxGm(pos, t * ps + 2 * pa, pw == 4), npos) * cs;
    }
    QsaNormalizeRotate(data, weight, cache, out, i * 128, a, b, c, sh, sw, rope, cw, eps);
  }
}

extern "C" __global__ __aicore__ void qsa_compress_norm_mrope_store(
    GM_ADDR keys, GM_ADDR pos, GM_ADDR state, GM_ADDR table, GM_ADDR req,
    GM_ADDR cu, GM_ADDR logical, GM_ADDR slots, GM_ADDR ring_pos, GM_ADDR map,
    GM_ADDR weight, GM_ADDR cs, GM_ADDR output,
    int64_t rows, int64_t requests, int64_t sources, int64_t blocks,
    int64_t ring, int64_t capacity, int64_t limit, int64_t ks, int64_t ps,
    int64_t pc, int64_t sb, int64_t ss, int64_t ts, int64_t rb, int64_t rs,
    int64_t rc, int64_t stride, int32_t pw, int32_t tw, int32_t rw,
    int32_t cw, int32_t lw, int32_t sw, int32_t use_pos, int32_t mw, float eps) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 128 * sizeof(float));
  auto data = buf.Get<float>();
  for (int64_t i = AscendC::GetBlockIdx(); i < rows; i += AscendC::GetBlockNum()) {
    int64_t slot = ReadIdxGm(slots, i, sw == 4);
    if (slot < 0 || slot >= capacity) continue;
    int64_t owner = ReadIdxGm(req, i, rw == 4);
    int64_t end = ReadIdxGm(logical, i, lw == 4);
    bool valid = owner >= 0 && owner < requests && end >= 3;
    int64_t start = valid ? ReadIdxGm(cu, owner, cw == 4) : 0;
    valid = valid && i >= start && i < ReadIdxGm(cu, owner + 1, cw == 4);
    int64_t block = valid ? ReadIdxGm(table, owner * ts, tw == 4) : -1;
    int64_t axes[3] = {0, 0, 0};
    for (int j = 0; j < 128; ++j) data.SetValue(j, 0.0f);
    for (int back = 3; valid && back >= 0; --back) {
      int64_t row = i - back;
      const bool raw = row >= start;
      if (raw && (row < 0 || row >= rows)) continue;
      if (raw && mw) row = ReadIdxGm(map, row, mw == 4);
      if (raw ? (row < 0 || row >= sources) : (block < 0 || block >= blocks)) continue;
      int64_t index = (end - back) % ring;
      auto src = reinterpret_cast<__gm__ uint16_t*>(raw ? keys : state) +
                 (raw ? row * ks : block * sb + index * ss);
      for (int j = 0; j < 128; ++j)
        data.SetValue(j, data.GetValue(j) + Bf16BitsToFloat(src[j]));
      if (back == 3) {
        for (int a = 0; a < 3; ++a) {
          int64_t p = end - 3;
          if (use_pos) {
            p = raw ? ReadIdxGm(pos, row * ps + a * pc, pw == 4)
                    : ReadIdxGm(ring_pos, block * rb + index * rs + a * rc, 0);
          }
          axes[a] = ClipRow(p, limit) * stride;
        }
      }
    }
    for (int j = 0; j < 128; ++j)
      data.SetValue(j, QsaBF(data.GetValue(j) * 0.25f));
    QsaNormalizeRotate(data, weight, cs, output, slot * 128, axes[0], axes[1],
                       axes[2], 11, 10, 64, 2, eps);
  }
}

extern "C" __global__ __aicore__ void fused_gdn_prepare(
    GM_ADDR projection, GM_ADDR ba, GM_ADDR qkv, GM_ADDR z, GM_ADDR b, GM_ADDR a,
    GM_ADDR core, int64_t n, int64_t xs, int64_t bs, int64_t zs,
    int64_t width, int64_t heads, int64_t dim) {
  for (int64_t base = AscendC::GetBlockIdx() * 32; base < n;
       base += AscendC::GetBlockNum() * 32) {
    for (int64_t i = base; i < base + 32 && i < n; ++i) {
      auto src = reinterpret_cast<__gm__ uint16_t*>(projection) + i * xs;
      auto gates = reinterpret_cast<__gm__ uint16_t*>(ba) + i * bs;
      for (int64_t j = 0; j < width; ++j)
        reinterpret_cast<__gm__ uint16_t*>(qkv)[i * width + j] = src[j];
      auto zp = reinterpret_cast<__gm__ uint16_t*>(z) + i * zs;
      for (int64_t j = 0; j < heads * dim; ++j) {
        if (zp != src + width) zp[j] = src[width + j];
        reinterpret_cast<__gm__ uint16_t*>(core)[i * heads * dim + j] = 0;
      }
      for (int64_t j = 0; j < heads; ++j) {
        reinterpret_cast<__gm__ uint16_t*>(b)[i * heads + j] = gates[j];
        reinterpret_cast<__gm__ uint16_t*>(a)[i * heads + j] = gates[heads + j];
      }
    }
  }
}

extern "C" __global__ __aicore__ void triton_split_qkv_rmsnorm_mrope(
    GM_ADDR projection, GM_ADDR qw, GM_ADDR kw, GM_ADDR cs, GM_ADDR positions,
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR gate,
    int64_t n, int64_t nq, int64_t nk, int64_t d, int64_t rope, float eps,
    int32_t st, int32_t sh, int32_t sw, int32_t interleaved, int32_t gated,
    int32_t pw, int64_t ps, int64_t pa, int64_t cache_rows, float offset) {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, 256 * sizeof(float));
  auto data = buf.Get<float>();
  auto table = reinterpret_cast<__gm__ uint16_t*>(cs);
  int64_t mult = gated ? 2 : 1;
  int64_t width = (mult * nq + 2 * nk) * d;
  for (int64_t t = AscendC::GetBlockIdx(); t < n; t += AscendC::GetBlockNum()) {
    auto row = reinterpret_cast<__gm__ uint16_t*>(projection) + t * width;
    for (int64_t h = 0; h < nq + nk; ++h) {
      bool query = h < nq;
      auto x = row + (query ? h * mult : nq * mult + h - nq) * d;
      auto w = reinterpret_cast<__gm__ uint16_t*>(query ? qw : kw);
      int64_t dest = (query ? t * nq + h : t * nk + h - nq) * d;
      auto y = reinterpret_cast<__gm__ uint16_t*>(query ? q : k) + dest;
      float sum = 0.0f;
      for (int j = 0; j < d; ++j) {
        float a = Bf16BitsToFloat(x[j]);
        sum += a * a;
        data.SetValue(j, a);
        if (!query) reinterpret_cast<__gm__ uint16_t*>(v)[dest + j] = x[nk * d + j];
        else if (gated) reinterpret_cast<__gm__ uint16_t*>(gate)[dest + j] = x[d + j];
      }
      float scale = FastInvSqrtF32(sum / static_cast<float>(d) + eps);
      for (int j = 0; j < d; ++j) {
        float a = data.GetValue(j) * scale * QsaBF(Bf16BitsToFloat(w[j]) + offset);
        if (j >= rope) y[j] = FloatToBf16BitsRne(a);
        else data.SetValue(j, a);
      }
      for (int j = 0; j < rope / 2; ++j) {
        int a = interleaved ? ((j % 3 == 1 && j <= sh * 3) ? 1 :
                               (j % 3 == 2 && j <= sw * 3) ? 2 : 0) :
                              (j < st ? 0 : (j < st + sh ? 1 : 2));
        int64_t p = pw ? ClipRow(ReadIdxGm(positions, t * ps + a * pa, pw == 4),
                                 cache_rows) : a * n + t;
        float c = Bf16BitsToFloat(table[p * rope + j]);
        float s = Bf16BitsToFloat(table[p * rope + j + rope / 2]);
        float left = data.GetValue(j), right = data.GetValue(j + rope / 2);
        y[j] = FloatToBf16BitsRne(left * c - right * s);
        y[j + rope / 2] = FloatToBf16BitsRne(right * c + left * s);
      }
    }
  }
}
