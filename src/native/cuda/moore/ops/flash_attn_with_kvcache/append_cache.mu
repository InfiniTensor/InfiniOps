#include "native/cuda/moore/ops/flash_attn_with_kvcache/append_cache.h"

#include <musa_runtime.h>

#include <stdexcept>

namespace infini::ops::native::moore {
namespace {

struct Layout {
  int64_t row;
  int64_t token;
  int64_t head;
};

constexpr int kWarpSize = 32;
constexpr int kThreads = 128;
constexpr int kHeadsPerBlock = kThreads / kWarpSize;
constexpr int kPack = sizeof(uint4) / sizeof(uint16_t);

__global__ void AppendCache(uint4* key_cache, uint4* value_cache,
                            const uint4* key, const uint4* value,
                            const int32_t* past, const int32_t* rows,
                            int32_t* lengths, Layout kc, Layout vc, Layout k,
                            Layout v, int heads, int packs, int cache_rows,
                            int capacity) {
  const int batch = blockIdx.y;
  const int head = blockIdx.x * kHeadsPerBlock + threadIdx.x / kWarpSize;
  const int position = past[batch];
  const int row = rows[batch];
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    lengths[batch] = position >= capacity ? capacity : max(position + 1, 0);
  }
  if (head >= heads || position < 0 || position >= capacity ||
      row < 0 || row >= cache_rows) {
    return;
  }

  const auto* src_key = key + batch * k.row + head * k.head;
  const auto* src_value = value + batch * v.row + head * v.head;
  auto* dst_key = key_cache + row * kc.row + position * kc.token + head * kc.head;
  auto* dst_value =
      value_cache + row * vc.row + position * vc.token + head * vc.head;
  for (int i = threadIdx.x % kWarpSize; i < 2 * packs; i += kWarpSize) {
    if (i < packs) {
      dst_key[i] = src_key[i];
    } else {
      dst_value[i - packs] = src_value[i - packs];
    }
  }
}

}  // namespace

bool TryAppendDecodeCache(Tensor k_cache, Tensor v_cache, Tensor k, Tensor v,
                          Tensor past, Tensor rows, int32_t* lengths,
                          musaStream_t stream) {
  for (const auto& tensor : {k_cache, v_cache, k, v}) {
    if (reinterpret_cast<uintptr_t>(tensor.data()) % sizeof(uint4) != 0 ||
        tensor.stride(0) % kPack != 0 || tensor.stride(1) % kPack != 0 ||
        tensor.stride(2) % kPack != 0) {
      return false;
    }
  }
  const auto layout = [](const Tensor& tensor) {
    return Layout{tensor.stride(0) / kPack, tensor.stride(1) / kPack,
                  tensor.stride(2) / kPack};
  };
  const int heads = k.size(2);
  const dim3 grid((heads + kHeadsPerBlock - 1) / kHeadsPerBlock, k.size(0));
  AppendCache<<<grid, kThreads, 0, stream>>>(
      static_cast<uint4*>(k_cache.data()), static_cast<uint4*>(v_cache.data()),
      static_cast<const uint4*>(k.data()), static_cast<const uint4*>(v.data()),
      static_cast<const int32_t*>(past.data()),
      static_cast<const int32_t*>(rows.data()), lengths, layout(k_cache),
      layout(v_cache), layout(k), layout(v), heads, k.size(3) / kPack,
      k_cache.size(0), k_cache.size(1));
  const auto status = musaGetLastError();
  if (status != musaSuccess) {
    throw std::runtime_error(musaGetErrorString(status));
  }
  return true;
}

}  // namespace infini::ops::native::moore
