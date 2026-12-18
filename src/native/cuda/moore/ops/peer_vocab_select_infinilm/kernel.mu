#include "native/cuda/moore/collective_peer.cuh"

namespace infini::ops::moore_peer_vocab {
using namespace moore_peer;

__global__ void PeerSelect(Pointers peers, int rank, size_t rows, int64_t width,
                           int64_t* out) {
  __shared__ float2 pairs[256];
  const auto i = threadIdx.x;
  Barrier<true>(peers, rank);
  if (i < rows * 8) {
    const auto peer = i % 8;
    pairs[i] = static_cast<const float2*>(peers.input[peer])[i];
  }
  Barrier<false>(peers, rank);
  if (i >= rows) return;
  auto best = pairs[i * 8];
  int64_t shard = 0;
#pragma unroll
  for (int r = 1; r < 8; ++r) {
    const auto next = pairs[i * 8 + r];
    if (next.x > best.x || (isnan(next.x) && !isnan(best.x))) {
      best = next;
      shard = r;
    }
  }
  out[i] = shard * width + static_cast<int64_t>(best.y);
}

void Launch(const void* candidates, int64_t width, void* signals,
            int64_t group_id, int rank, void* out, size_t rows, void* stream) {
  // Disjoint keys reject mismatched operation order across participants.
  auto peers = Gather(group_id, rank, rows + 32, candidates, signals);
  PeerSelect<<<1, 256, 0, static_cast<musaStream_t>(stream)>>>(
      peers, rank, rows, width, static_cast<int64_t*>(out));
  if (musaGetLastError() != musaSuccess)
    throw std::runtime_error("PeerVocabSelect launch failed");
}
}  // namespace infini::ops::moore_peer_vocab
