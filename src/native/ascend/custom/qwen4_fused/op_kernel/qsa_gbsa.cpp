#include "kernel_operator.h"

namespace {
__aicore__ inline int64_t Read(GM_ADDR addr, int64_t i, int32_t bytes) {
  return bytes == 8 ? reinterpret_cast<__gm__ int64_t*>(addr)[i]
                    : reinterpret_cast<__gm__ int32_t*>(addr)[i];
}

__aicore__ inline void Write(GM_ADDR addr, int64_t i, int32_t bytes, int64_t x) {
  if (bytes == 8) {
    reinterpret_cast<__gm__ int64_t*>(addr)[i] = x;
  } else {
    reinterpret_cast<__gm__ int32_t*>(addr)[i] = static_cast<int32_t>(x);
  }
}
}  // namespace
extern "C" __global__ __aicore__ void prepare_qsa_gbsa_inputs(
    GM_ADDR compact, GM_ADDR pos, GM_ADDR lens, GM_ADDR reqmap,
    GM_ADDR table, GM_ADDR starts, GM_ADDR ids, GM_ADDR counts,
    GM_ADDR visible, GM_ADDR cu, GM_ADDR rows,
    int64_t heads, int64_t n, int64_t k, int64_t requests, int64_t cols,
    int32_t pw, int32_t lw, int32_t mw, int32_t tw, int32_t cw,
    int32_t by_request, int32_t sort) {
  using namespace AscendC;
  TPipe pipe;
  TBuf<TPosition::VECCALC> scratch;
  pipe.InitBuffer(scratch, 1280 * sizeof(int32_t));
  auto values = scratch.Get<int32_t>();
  auto tmp = values[512];
  auto hist = values[1024];
  auto idx = reinterpret_cast<__gm__ int32_t*>(compact);
  if (!GetBlockIdx()) {
    if (by_request) {
      if (starts != cu)
        for (int64_t i = 0; i <= requests; ++i) Write(cu, i, cw, Read(starts, i, cw));
      if (lens != visible)
        for (int64_t i = 0; i < requests; ++i) Write(visible, i, lw, Read(lens, i, lw));
      if (table != rows)
        for (int64_t i = 0; i < requests * cols; ++i) Write(rows, i, tw, Read(table, i, tw));
    } else {
      for (int64_t i = 0; i <= n; ++i) Write(cu, i, cw, i);
    }
  }
  for (int64_t base = GetBlockIdx() * 16; base < n; base += GetBlockNum() * 16) {
    for (int64_t r = base; r < base + 16 && r < n; ++r) {
      int64_t req = Read(reqmap, r, mw);
      if (req < 0) req += requests;
      const bool ok = req >= 0 && req < requests;
      const int64_t len = ok ? Read(lens, req, lw) : 0;
      const int64_t p = Read(pos, r, pw);
      const int64_t limit = p < 0 ? 0 : (p >= len ? len : p + 1);
      auto in = idx + r * (k + 3);
      int64_t end = 0;
      for (int64_t i = k; i < k + 3; ++i)
        if (in[i] >= end && in[i] < len) end = in[i] + 1;
      if (!end) end = limit / 4 * 4;
      if (!by_request) {
        Write(visible, r, 4, end);
        for (int64_t i = 0; i < cols; ++i)
          Write(rows, r * cols + i, tw, ok ? Read(table, req * cols + i, tw) : -1);
      }
      int count = 0;
      for (int i = 0; i < k; ++i)
        if (in[i] >= 0 && in[i] < end / 4) values.SetValue(count++, in[i]);
      const bool ordered = sort && k > 16;
      if (ordered && count > 1) {
        for (int shift = 0; shift < 32; shift += 8) {
          for (int i = 0; i < 256; ++i) hist.SetValue(i, 0);
          for (int i = 0; i < count; ++i) {
            int bin = (values.GetValue(i) >> shift) & 255;
            hist.SetValue(bin, hist.GetValue(bin) + 1);
          }
          int total = 0;
          for (int i = 0; i < 256; ++i) {
            int freq = hist.GetValue(i);
            hist.SetValue(i, total);
            total += freq;
          }
          for (int i = 0; i < count; ++i) {
            int v = values.GetValue(i);
            int bin = (v >> shift) & 255;
            int at = hist.GetValue(bin);
            tmp.SetValue(at, v);
            hist.SetValue(bin, at + 1);
          }
          for (int i = 0; i < count; ++i) values.SetValue(i, tmp.GetValue(i));
        }
      }
      int cursor = count;
      if (!ordered) {
        for (int i = 0; i < k; ++i)
          if (in[i] < 0 || in[i] >= end / 4) values.SetValue(cursor++, in[i]);
      }
      for (int64_t h = 0; h < heads; ++h) {
        const int64_t row = h * n + r;
        Write(counts, row, 4, count);
        for (int i = 0; i < k; ++i)
          Write(ids, row * k + i, 4, i < cursor ? values.GetValue(i) : -1);
      }
    }
  }
}
