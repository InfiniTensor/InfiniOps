#pragma once

// Shared small-batch stable counting sort for contiguous 32-expert shards.
// Requires 1..2048 pairs, one core and at least 64 KiB + 256 B of NRAM.
__mlu_device__ void prepare_local_routes(char* buffer, int32_t* dest_by_pair,
                                         int32_t* expert_offsets,
                                         const int32_t* topk_ids,
                                         size_t num_pairs, int32_t first) {
  auto* counts = reinterpret_cast<int32_t*>(buffer);
  auto* ids = counts + 64;
  auto* dest = ids + 2048;
  auto* local = dest + 2048;
  auto* valid = local + 2048;
  auto* mask = reinterpret_cast<float*>(valid + 2048);
  auto* ramp = reinterpret_cast<int32_t*>(mask + 2048);
  auto* index = ramp + 2048;
  const int n = (num_pairs + 31) / 32 * 32;
  __bang_write_value(counts, 64, 0);
  __bang_write_value(ids + n - 32, 32, -1);
  __memcpy(ids, topk_ids, num_pairs * sizeof(int32_t), GDRAM2NRAM);
  __bang_write_value(dest, n, -1);
  __bang_add_scalar(ids, ids, -first, n);
  __bang_lt_scalar(reinterpret_cast<uint32_t*>(valid),
                   reinterpret_cast<uint32_t*>(ids), uint32_t{32}, n);
  __bang_int322float(mask, valid, n, 0);
#pragma unroll
  for (int i = 0; i < 32; ++i) ramp[i] = i;
  for (int i = 32; i < n; i *= 2) {
    __bang_add_scalar(ramp + i, ramp, i, i);
  }
  const int kept = __bang_filter(reinterpret_cast<float*>(local),
                                 reinterpret_cast<const float*>(ids), mask, n);
  __bang_filter(reinterpret_cast<float*>(index),
                reinterpret_cast<const float*>(ramp), mask, n);
  __sync_compute();
  for (int i = 0; i < kept; ++i) ++counts[local[i]];
  int total = 0;
  for (int i = 0; i < 32; ++i) {
    const int size = counts[i];
    counts[i] = total;
    total += size;
  }
  counts[32] = total;
  __memcpy(expert_offsets, counts, 33 * sizeof(int32_t), NRAM2GDRAM);
  for (int i = 0; i < kept; ++i) dest[index[i]] = counts[local[i]]++;
  __memcpy(dest_by_pair, dest, num_pairs * sizeof(int32_t), NRAM2GDRAM);
}
