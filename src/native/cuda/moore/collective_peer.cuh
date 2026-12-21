// Device barrier adapted from MooreThreads/vllm-musa custom_all_reduce.mu.
#pragma once
#include <musa_bf16.h>
#include <musa_runtime.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace infini::ops::moore_peer {
struct Signal {
  unsigned self[32][8];
  unsigned peer[2][32][8];
};
struct Pointers {
  const void* input[8];
  Signal* signal[8];
};

// Exchange only host addresses. The recorded graph retains all participating
// buffers, so replay does not rendezvous on the host or submit a memcpy.
struct Round {
  std::condition_variable ready;
  Pointers pointers{};
  size_t rows = 0;
  int arrived = 0;
  bool failed = false;
};
inline Pointers Gather(int64_t group, int rank, size_t rows, const void* input,
                void* signal) {
  static std::mutex mutex;
  static std::unordered_map<int64_t, std::shared_ptr<Round>> pending;
  std::unique_lock<std::mutex> lock(mutex);
  auto& entry = pending[group];
  if (!entry) entry = std::make_shared<Round>();
  auto round = entry;
  auto& p = round->pointers;
  if (rank < 0 || rank >= 8 || p.input[rank] ||
      (round->arrived && round->rows != rows)) {
    round->failed = true;
  } else {
    p.input[rank] = input;
    p.signal[rank] = static_cast<Signal*>(signal);
    round->rows = rows;
    ++round->arrived;
  }
  if (round->failed || round->arrived == 8) {
    pending.erase(group);
    round->ready.notify_all();
  } else if (!round->ready.wait_for(lock, std::chrono::seconds(15), [&] {
               return round->arrived == 8 || round->failed;
             })) {
    round->failed = true;
    pending.erase(group);
    round->ready.notify_all();
  }
  if (round->failed) throw std::runtime_error("TP peer registration failed");
  return p;
}

// The first eight lanes post one generation each, then wait on that same
// lane's peer. Callers may overlap independent work between the two phases.
__device__ inline unsigned Arrive(const Pointers& p, int rank) {
  const int peer = threadIdx.x;
  const unsigned flag =
      atomicAdd(&p.signal[rank]->self[blockIdx.x][peer], 1) + 1;
  atomicExch(&p.signal[peer]->peer[flag & 1][blockIdx.x][rank], flag);
  return flag;
}

__device__ inline void Wait(const Pointers& p, int rank, unsigned flag) {
  const int peer = threadIdx.x;
  while (atomicAdd(&p.signal[rank]->peer[flag & 1][blockIdx.x][peer], 0) !=
         flag) {
  }
}

template <bool Start>
__device__ void Barrier(const Pointers& p, int rank) {
  if constexpr (!Start) __syncthreads();
  if (threadIdx.x < 8) {
    const auto flag = Arrive(p, rank);
    Wait(p, rank, flag);
  }
  __syncthreads();
}
}  // namespace infini::ops::moore_peer
