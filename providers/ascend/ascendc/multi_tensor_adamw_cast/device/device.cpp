#include "../../ops/device/kernel.h"
#include "batch.h"

using namespace AscendC;
namespace {
// Keep bias correction in binary64 beyond the lookup table as well.
// Reuse the native scalar software operations on this FP32-only vector ISA.
// Once the next power vanishes, every remaining set bit yields bias 1.
namespace wide = infini_vector::f64;
__aicore__ inline uint64_t correction(uint64_t beta, uint64_t t) {
  uint64_t power = wide::one;
  while (t) {
    if (!beta) return wide::one;
    if (t & 1) power = wide::mul(power, beta);
    beta = wide::mul(beta, beta);
    t >>= 1;
  }
  return wide::sub(wide::one, power);
}
} // namespace

extern "C" __global__ __aicore__ void infini_adamw_cast(AdamBatch b) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr uint32_t tile = kAdamTile;
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> reads;
  TQue<QuePosition::VECOUT, 2> writes;
  TBuf<QuePosition::VECCALC> scratch;
  pipe.InitBuffer(reads, 2, 14 * tile);
  pipe.InitBuffer(writes, 2, 14 * tile);
  pipe.InitBuffer(scratch, 3 * tile * sizeof(float));

  uint32_t task = GetBlockIdx();
  int64_t next = 0;
  if (b.advance_only || b.one_block_per_shard) {
    GlobalTensor<int64_t> counter;
    counter.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(b.step[task]));
    next = counter.GetValue(0) + 1;
    // One exact 8-byte transfer, including adjacent independent scalars.
    auto updated = writes.AllocTensor<int64_t>();
    updated.SetValue(0, next);
    PipeBarrier<PIPE_ALL>();
    writes.EnQue(updated);
    updated = writes.DeQue<int64_t>();
    DataCopyExtParams scalar{1, sizeof(int64_t), 0, 0, 0};
    DataCopyPad(counter, updated, scalar);
    writes.FreeTensor(updated);
    if (b.advance_only) return;
  }

  auto g = scratch.Get<float>();
  auto tmp = g[tile];
  auto scale = g[2 * tile];
  // In a split batch, stripe the concatenated tile ranges across cores.
  const uint32_t begin = b.one_block_per_shard ? task : 0;
  const uint32_t end = b.one_block_per_shard ? begin + 1 : b.count;
  const uint32_t stride = b.one_block_per_shard ? 1 : GetBlockNum();
  if (b.one_block_per_shard) task = 0;
  for (uint32_t j = begin; j < end; ++j) {
    const uint32_t length = b.length[j];
    const uint32_t tiles = (length + tile - 1) / tile;
    if (task < tiles) {
      if (!b.one_block_per_shard) {
        GlobalTensor<int64_t> counter;
        counter.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(b.step[j]));
        next = counter.GetValue(0);
      }
      const bool cached = next > 0 && next <= sizeof(b.rates) / sizeof(float);
      const float rate = cached ? b.rates[next - 1] :
          wide::to_float(wide::divide(b.negative_lr, correction(b.exact_beta1, next)));
      const float bias = cached ? b.scales[next - 1] :
          wide::to_float(wide::root(correction(b.exact_beta2, next)));
      GlobalTensor<float> master, first, second;
      GlobalTensor<bfloat16_t> gradient, param;
      master.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b.master[j]));
      first.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b.m[j]));
      second.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(b.v[j]));
      gradient.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b.grad[j]));
      param.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t *>(b.param[j]));
      const uint32_t width = length < tile ? length : tile;
      Duplicate(scale, bias, width);
      PipeBarrier<PIPE_V>();
      for (; task < tiles; task += stride) {
        const uint32_t off = task * tile;
        const uint32_t n = length - off < tile ? length - off : tile;
        DataCopyExtParams fp{1, n * 4, 0, 0, 0}, bf{1, n * 2, 0, 0, 0};
        DataCopyPadExtParams<float> fpad{false, 0, 0, 0};
        DataCopyPadExtParams<bfloat16_t> bpad{false, 0, 0, 0};
        auto in = reads.AllocTensor<float>();
        DataCopyPad(in, master[off], fp, fpad);
        DataCopyPad(in[tile], first[off], fp, fpad);
        DataCopyPad(in[2 * tile], second[off], fp, fpad);
        DataCopyPad(in.ReinterpretCast<bfloat16_t>()[6 * tile], gradient[off], bf, bpad);
        reads.EnQue(in);
        in = reads.DeQue<float>();
        auto out = writes.AllocTensor<float>();
        auto m = out[tile], v = out[2 * tile];
        auto narrow = out.ReinterpretCast<bfloat16_t>()[6 * tile];
        // Preserve the platform scalar chain's FP32 order. In particular
        // ACLNN Lerps rounds the difference and the product separately,
        // and Addcdiv scales the quotient, not the numerator.
        Cast(g, in.ReinterpretCast<bfloat16_t>()[6 * tile], RoundMode::CAST_NONE, n);
        Muls(out, in, b.decay, n);
        Muls(v, in[2 * tile], b.beta2, n);
        PipeBarrier<PIPE_V>();
        if (b.alpha < .5f) {
          Sub(tmp, g, in[tile], n);
          PipeBarrier<PIPE_V>();
          Muls(tmp, tmp, b.alpha, n);
          PipeBarrier<PIPE_V>();
          Add(m, in[tile], tmp, n);
        } else if (b.beta1 != 0.f) {
          Sub(tmp, g, in[tile], n);
          PipeBarrier<PIPE_V>();
          Muls(tmp, tmp, b.alpha - 1.f, n);
          PipeBarrier<PIPE_V>();
          Add(m, g, tmp, n);
        } else {
          // Preserve infinite gradients for beta1=0.
          Muls(m, in[tile], b.beta1, n);
          Muls(tmp, g, b.alpha, n);
          PipeBarrier<PIPE_V>();
          Add(m, m, tmp, n);
        }
        PipeBarrier<PIPE_V>();
        Mul(g, g, g, n);
        PipeBarrier<PIPE_V>();
        Muls(g, g, b.gamma, n);
        PipeBarrier<PIPE_V>();
        Add(v, v, g, n);
        PipeBarrier<PIPE_V>();
        Sqrt(g, v, n);
        PipeBarrier<PIPE_V>();
        Div(g, g, scale, n);
        PipeBarrier<PIPE_V>();
        Adds(g, g, b.eps, n);
        PipeBarrier<PIPE_V>();
        Div(tmp, m, g, n);
        PipeBarrier<PIPE_V>();
        Muls(tmp, tmp, rate, n);
        PipeBarrier<PIPE_V>();
        Add(out, out, tmp, n);
        PipeBarrier<PIPE_V>();
        Cast(narrow, out, RoundMode::CAST_RINT, n);
        // CANN 9.1 CAST_RINT writes 0x7fff for NaN. Only positive
        // NaNs exceed 0x7fc0 in signed order (positive inf is 0x7f80).
        PipeBarrier<PIPE_V>();
        auto bits = narrow.ReinterpretCast<int16_t>();
        Mins(bits, bits, int16_t(0x7fc0), n);
        reads.FreeTensor(in);
        writes.EnQue(out);
        out = writes.DeQue<float>();
        DataCopyPad(master[off], out, fp);
        DataCopyPad(first[off], out[tile], fp);
        DataCopyPad(second[off], out[2 * tile], fp);
        DataCopyPad(param[off], out.ReinterpretCast<bfloat16_t>()[6 * tile], bf);
        writes.FreeTensor(out);
      }
    }
    task -= tiles;
  }
}
