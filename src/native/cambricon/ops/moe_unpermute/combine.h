#pragma once

__mlu_global__ void moeCombineBf16FastKernel(
    bfloat16_t* output, const bfloat16_t* source, const int32_t* row_map,
    size_t num_tokens, size_t hidden_size, size_t topk, size_t num_pairs,
    const bfloat16_t* shared) {
  const size_t rem = num_tokens % taskDim;
  const size_t per = num_tokens / taskDim;
  const size_t actual = per + (taskId < rem ? 1 : 0);
  const size_t t_start = taskId < rem ? taskId * (per + 1)
                                      : rem * (per + 1) + (taskId - rem) * per;
  if (actual == 0) {
    return;
  }

  constexpr size_t B = 8;
  char* ptr = reinterpret_cast<char*>(
      (reinterpret_cast<size_t>(nram_buffer) + 127) & ~size_t(127));
  auto alloc = [&](size_t bytes) -> char* {
    char* r = ptr;
    ptr += (bytes + 127) & ~size_t(127);
    return r;
  };

  bfloat16_t* out_buf =
      reinterpret_cast<bfloat16_t*>(alloc(B * hidden_size * 2));
  bfloat16_t* src_bf = reinterpret_cast<bfloat16_t*>(alloc(hidden_size * 2));
  float* acc = reinterpret_cast<float*>(alloc(hidden_size * 4));
  float* tmp = reinterpret_cast<float*>(alloc(hidden_size * 4));
  int32_t* map_buf = reinterpret_cast<int32_t*>(alloc(B * 32 * 4));

  auto* residual = reinterpret_cast<bfloat16_t*>(alloc(B * hidden_size * 2));
  for (size_t off = 0; off < actual; off += B) {
    const size_t cnt = (actual - off) < B ? (actual - off) : B;
    const size_t tok0 = t_start + off;
    if (shared) {
      __memcpy_async(residual, shared + tok0 * hidden_size,
                     cnt * hidden_size * sizeof(bfloat16_t), GDRAM2NRAM);
    }
    __memcpy(map_buf, row_map + tok0 * topk, cnt * topk * sizeof(int32_t),
             GDRAM2NRAM);
    __sync_io();
    for (size_t k = 0; k < cnt; ++k) {
      const int32_t* mp = map_buf + k * topk;
      int32_t valid[32];
      int nv = 0;
      for (size_t sl = 0; sl < topk; ++sl) {
        const int32_t r = mp[sl];
        if (r >= 0 && static_cast<size_t>(r) < num_pairs) {
          valid[nv++] = r;
        }
      }
      bfloat16_t* dst = out_buf + k * hidden_size;
      if (nv == 0) {
        __bang_write_value(dst, hidden_size, bfloat16_t(0));
      } else if (nv == 1) {
        __memcpy(dst, source + static_cast<size_t>(valid[0]) * hidden_size,
                 hidden_size * 2, GDRAM2NRAM);
      } else {
        __memcpy(src_bf, source + static_cast<size_t>(valid[0]) * hidden_size,
                 hidden_size * 2, GDRAM2NRAM);
        __bang_bfloat162float(acc, src_bf, hidden_size);
        for (int v = 1; v < nv; ++v) {
          __memcpy(src_bf, source + static_cast<size_t>(valid[v]) * hidden_size,
                   hidden_size * 2, GDRAM2NRAM);
          __bang_bfloat162float(tmp, src_bf, hidden_size);
          __bang_add(acc, acc, tmp, hidden_size);
        }
        __bang_float2bfloat16(dst, acc, hidden_size);
      }
    }
    if (shared) __bang_add(out_buf, out_buf, residual, cnt * hidden_size);
    __memcpy(output + tok0 * hidden_size, out_buf, cnt * hidden_size * 2,
             NRAM2GDRAM);
  }
}
