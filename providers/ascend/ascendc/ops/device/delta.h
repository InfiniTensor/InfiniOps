#pragma once
namespace infini_vector {
__aicore__ inline void delta_sequence(
    GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR g, GM_ADDR beta, GM_ADDR state, GM_ADDR init,
    GM_ADDR dest, GM_ADDR offsets, GM_ADDR y, GM_ADDR final_state, int64_t requests, int64_t tokens,
    int64_t hk, int64_t hv, int64_t dk, int64_t dv, int64_t pool, int dtype, int gt, int it,
    int ot, int bt, int normalize) {
  Math math;
  // A value lane owns one state row through the entire request. Keep FP32
  // accumulation local and round only on the output and final commit.
  float memory[256], key[256], query[256];
  for (int64_t b = 0; b < requests; ++b) {
    int64_t begin = offsets ? index(offsets, b, bt) : b * tokens;
    int64_t end = offsets ? index(offsets, b + 1, bt) : begin + tokens;
    int64_t src = init ? index(init, b, it) : b;
    int64_t dst = dest ? index(dest, b, ot) : b;
    if (begin < 0 || end < begin || (offsets && end > tokens) ||
        src < 0 || src >= pool || dst < 0 || (dest && dst >= pool)) continue;
    for (int64_t h = 0; h < hv; ++h) {
      for (int64_t j = 0; j < dv; ++j) {
        int64_t start = ((src * hv + h) * dv + j) * dk;
        for (int64_t i = 0; i < dk; ++i) memory[i] = read(state, start + i, dtype);
        for (int64_t t = begin; t < end; ++t) {
          int64_t row = t * hv + h, p = (t * hk + h / (hv / hk)) * dk;
          float kn = 0, qn = 0;
          for (int64_t i = 0; i < dk; ++i) {
            key[i] = read(k, p + i, dtype);
            query[i] = read(q, p + i, dtype);
            kn += key[i] * key[i];
            qn += query[i] * query[i];
          }
          float ki = normalize ? 1.f / math.sqrt(kn + 1e-6f) : 1.f;
          float qi = normalize ? 1.f / math.sqrt(qn + 1e-6f) : 1.f;
          float decay = math.exp(read(g, row, gt));
          float predicted = 0;
          for (int64_t i = 0; i < dk; ++i) {
            memory[i] *= decay;
            predicted += memory[i] * (key[i] * ki);
          }
          float delta = read(beta, row, gt) * (read(v, row * dv + j, dtype) - predicted);
          float result = 0;
          for (int64_t i = 0; i < dk; ++i) {
            memory[i] += delta * (key[i] * ki);
            result += memory[i] * (query[i] * qi);
          }
          write(y, row * dv + j, dtype, result / math.sqrt(float(dk)));
        }
        int64_t finish = ((dst * hv + h) * dv + j) * dk;
        for (int64_t i = 0; i < dk; ++i) write(final_state, finish + i, dtype, memory[i]);
      }
    }
  }
}
} // namespace infini_vector
