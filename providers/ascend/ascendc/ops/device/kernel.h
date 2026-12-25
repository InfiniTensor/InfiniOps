#pragma once
#include "kernel_operator.h"
// Device pass compiles only the kernel. Registration belongs to the host pass.
#define INFINIOPS_IMPLEMENTATION(role, type)

namespace infini_vector {
template <typename T>
__aicore__ inline T get(GM_ADDR base, int64_t i) {
  AscendC::GlobalTensor<T> data;
  data.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(base));
  return data.GetValue(i);
}
template <typename T>
__aicore__ inline void put(GM_ADDR base, int64_t i, T value) {
  AscendC::GlobalTensor<T> data;
  data.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(base));
  data.SetValue(i, value);
}
__aicore__ inline int64_t index(GM_ADDR base, int64_t i, int dtype) {
  return dtype == 3 ? get<int64_t>(base, i) : int64_t(get<int32_t>(base, i));
}
__aicore__ inline void write_index(GM_ADDR base, int64_t i, int dtype, int64_t value) {
  if (dtype == 3) put<int64_t>(base, i, value);
  else put<int32_t>(base, i, value);
}
} // namespace infini_vector

namespace infini_vector {
union Bits { float f; uint32_t u; };
__aicore__ inline float widen(uint16_t x) {
  Bits bits;
  bits.u = uint32_t(x) << 16;
  return bits.f;
}
__aicore__ inline uint16_t narrow(float x) {
  Bits bits;
  bits.f = x;
  if ((bits.u & 0x7fffffffU) > 0x7f800000U) return 0x7fc0U;
  return (bits.u + 0x7fffU + ((bits.u >> 16) & 1U)) >> 16;
}
__aicore__ inline float rounded(float x, int type) {
  return type == 0 ? x : type == 1 ? float(half(x)) : widen(narrow(x));
}
__aicore__ inline float read(GM_ADDR base, int64_t i, int type) {
  if (type == 0) return get<float>(base, i);
  if (type == 1) return float(get<half>(base, i));
  return widen(get<uint16_t>(base, i));
}
__aicore__ inline void write(GM_ADDR base, int64_t i, int type, float x) {
  if (type == 0) put<float>(base, i, x);
  else if (type == 1) put<half>(base, i, half(x));
  else put<uint16_t>(base, i, narrow(x));
}
__aicore__ inline float absf(float x) { return x < 0 ? -x : x; }
__aicore__ inline int8_t quant(float x) {
  if (x >= 127) return 127;
  if (x <= -127) return -127;
  int32_t whole = int32_t(x);
  float frac = x - float(whole);
  return whole + (frac >= 0.5f) - (frac <= -0.5f);
}

// Scalar control work uses the same vector hardware functions as the
// wide reductions. Each kernel owns one pair of aligned scratch tiles.
class Math {
  AscendC::TPipe pipe;
  AscendC::TBuf<AscendC::TPosition::VECCALC> buf;
  AscendC::LocalTensor<float> in, out;
public:
  __aicore__ inline Math() {
    pipe.InitBuffer(buf, 512);
    in = buf.Get<float>();
    out = in[64];
  }
  __aicore__ inline float exp(float x) {
    in.SetValue(0, x);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Exp(out, in, 1);
    AscendC::PipeBarrier<PIPE_ALL>();
    return out.GetValue(0);
  }
  __aicore__ inline float sqrt(float x) {
    in.SetValue(0, x);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Sqrt(out, in, 1);
    AscendC::PipeBarrier<PIPE_ALL>();
    return out.GetValue(0);
  }
  __aicore__ inline float log(float x) {
    in.SetValue(0, x);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::Ln(out, in, 1);
    AscendC::PipeBarrier<PIPE_ALL>();
    return out.GetValue(0);
  }
  __aicore__ inline float sigmoid(float x) { return 1.f / (1.f + exp(-x)); }
};
} // namespace infini_vector

namespace infini_vector {
// Bit copies preserve NaN payloads, signed zero, and all unsigned high bits.
__aicore__ inline uint64_t load_word(GM_ADDR x, int64_t i, int size) {
  if (size == 8) return get<uint64_t>(x, i);
  if (size == 4) return get<uint32_t>(x, i);
  if (size == 2) return get<uint16_t>(x, i);
  return get<uint8_t>(x, i);
}
__aicore__ inline void store_word(GM_ADDR y, int64_t i, int size, uint64_t bits) {
  if (size == 8) put<uint64_t>(y, i, bits);
  else if (size == 4) put<uint32_t>(y, i, uint32_t(bits));
  else if (size == 2) put<uint16_t>(y, i, uint16_t(bits));
  else put<uint8_t>(y, i, uint8_t(bits));
}
} // namespace infini_vector
#include "binary64.h"

namespace infini_vector {
__aicore__ inline bool inside_window(int64_t offset, int64_t left, int64_t right, bool causal) {
  return (!causal || offset <= 0) && (left < 0 || offset >= -left) && (right < 0 || offset <= right);
}

// Shared online softmax for packed and paged read-only FP32 attention.
__aicore__ inline void attention_row(Math &math, GM_ADDR q, GM_ADDR k, GM_ADDR v,
    GM_ADDR y, GM_ADDR pages, int64_t table_start, int64_t page, int64_t start,
    int64_t length, int64_t anchor, int64_t row, int64_t head, int64_t heads,
    int64_t width, float scale, int64_t left, int64_t right, bool causal) {
  float sums[256];
  for (int64_t d = 0; d < width; ++d) sums[d] = 0.f;
  float peak = -3.40282346e38f, denominator = 0;
  for (int64_t i = 0; i < length; ++i) {
    if (!inside_window(i - anchor, left, right, causal)) continue;
    int64_t token = start + i;
    if (pages) token = int64_t(get<int32_t>(pages, table_start + i / page)) * page + i % page;
    int64_t src = (token * heads + head) * width;
    float dot = 0;
    for (int64_t d = 0; d < width; ++d)
      dot += get<float>(q, row * width + d) * get<float>(k, src + d);
    dot *= scale;
    float next = dot > peak ? dot : peak;
    float alpha = denominator ? math.exp(peak - next) : 0.f;
    float beta = math.exp(dot - next);
    denominator = denominator * alpha + beta;
    for (int64_t d = 0; d < width; ++d)
      sums[d] = sums[d] * alpha + beta * get<float>(v, src + d);
    peak = next;
  }
  for (int64_t d = 0; d < width; ++d)
    put<float>(y, row * width + d, denominator ? sums[d] / denominator : 0.f);
}
} // namespace infini_vector
