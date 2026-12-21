#include <infini/ops.h>
#include <infini/rt/peer_access.h>
#include <musa_bf16.h>
#include <musa_runtime.h>
#include <pthread.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {
using namespace infini::ops;
using Norm = MusaFusedAllreduceResidualRmsNormNoRaw;
using BF = __mt_bfloat16;
constexpr int kRanks = 8;
constexpr int kWidth = 8192;
constexpr int kElements = 16 * kWidth;
constexpr int kOps = 7;
constexpr int kReplays = 5;
pthread_barrier_t ready;

void Check(musaError_t status) {
  if (status != musaSuccess) {
    std::fprintf(stderr, "MUSA failed: %s\n", musaGetErrorString(status));
    std::abort();
  }
}

template <typename T>
T* Allocate(size_t count) {
  void* p = nullptr;
  Check(musaMalloc(&p, count * sizeof(T)));
  return static_cast<T*>(p);
}

void Run(int rank) {
  Check(musaSetDevice(rank));
  const Device device(Device::Type::kMoore, rank);
  musaStream_t stream;
  Check(musaStreamCreateWithFlags(&stream, musaStreamNonBlocking));
  Handle handle;
  handle.set_stream(stream);
  auto config = Norm::DefaultConfig(device.type());
  auto* flags = Allocate<int32_t>(peer_rms::kSignalWords);
  Check(musaMemsetAsync(flags, 0, peer_rms::kSignalWords * sizeof(*flags),
                        stream));
  Tensor signals(flags, {peer_rms::kSignalWords}, DataType::kInt32, device);
  auto full = peer_rms::Register(1, rank, signals);
  auto deferred = peer_rms::RegisterDeferred(1, rank, signals);
  if (peer_rms::Lookup(*full, device).defer_release ||
      !peer_rms::Lookup(*deferred, device).defer_release)
    std::abort();

  // Each replay consumes a different window of the source data. Copy
  // its results aside before launching the next replay without a host wait.
  auto* x = Allocate<BF>(2 * kElements);
  auto* source = Allocate<BF>((kOps + kReplays) * kElements);
  auto* inputs = Allocate<BF>(kOps * kElements);
  auto* outputs = Allocate<BF>(4 * kOps * kElements);
  auto* history = Allocate<BF>(4 * kOps * kReplays * kElements);
  std::vector<BF> data((kOps + kReplays) * kElements);
  std::vector<BF> results(4 * kOps * kReplays * kElements);
  Check(musaStreamSynchronize(stream));
  pthread_barrier_wait(&ready);

  for (int rows : {4, 16, 4, 16}) {
    const int size = rows * kWidth;
    auto tensor = [&](BF* p) {
      return Tensor(p, {static_cast<size_t>(rows), kWidth}, DataType::kBFloat16,
                    device);
    };
    Tensor weight(inputs, {kWidth}, DataType::kBFloat16, device);
    musaGraph_t graph;
    musaGraphExec_t exec;
    Check(musaStreamBeginCapture(stream, musaStreamCaptureModeThreadLocal));
    for (int mode = 0; mode < 2; ++mode) {
      for (int i = 0; i < kOps; ++i) {
        // Reuse each projection buffer immediately after one intervening
        // collective. The last call always fences its own input.
        auto* local = x + (i % 2) * size;
        auto* out = outputs + (mode * kOps + i) * 2 * size;
        Check(musaMemcpyAsync(local, inputs + i * size, size * sizeof(BF),
                              musaMemcpyDeviceToDevice, stream));
        const auto id = mode && i + 1 < kOps ? *deferred : *full;
        Norm::Call(handle, config, tensor(local),
                   tensor(inputs + ((i + 1) % kOps) * size), weight, 1.e-6f, id,
                   tensor(out), tensor(out + size));
      }
    }
    Check(musaStreamEndCapture(stream, &graph));
    Check(musaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int trial = 0; trial < 8; ++trial) {
      const int count = (kOps + kReplays) * size;
      for (int i = 0; i < count; ++i) {
        data[i] =
            BF(float((i * 19 + trial * 31 + 73 * rank) % 971 - 485) / 1234);
      }
      Check(musaMemcpyAsync(source, data.data(), count * sizeof(BF),
                            musaMemcpyHostToDevice, stream));
      const int pair = 4 * kOps * size;
      for (int step = 0; step < kReplays; ++step) {
        Check(musaMemcpyAsync(inputs, source + step * size,
                              kOps * size * sizeof(BF),
                              musaMemcpyDeviceToDevice, stream));
        Check(musaGraphLaunch(exec, stream));
        Check(musaMemcpyAsync(history + step * pair, outputs, pair * sizeof(BF),
                              musaMemcpyDeviceToDevice, stream));
      }
      Check(musaMemcpyAsync(results.data(), history,
                            kReplays * pair * sizeof(BF),
                            musaMemcpyDeviceToHost, stream));
      Check(musaStreamSynchronize(stream));
      for (int step = 0; step < kReplays; ++step) {
        auto* ref = results.data() + step * pair;
        if (std::memcmp(ref, ref + pair / 2, pair / 2 * sizeof(BF)) != 0) {
          std::fprintf(stderr,
                       "Peer RMS mismatch, rank=%d rows=%d trial=%d step=%d\n",
                       rank, rows, trial, step);
          std::abort();
        }
      }
    }
    Check(musaGraphExecDestroy(exec));
    Check(musaGraphDestroy(graph));
    pthread_barrier_wait(&ready);
    if (rank == 0) std::printf("rows=%d, all replays matched\n", rows);
  }
  full.reset();
  deferred.reset();
  for (auto* p : {source, inputs, outputs, history, x}) Check(musaFree(p));
  Check(musaFree(flags));
  Check(musaStreamDestroy(stream));
}
}  // namespace

int main() {
  if (!infini::rt::EnableAtomicPeerAccess(infini::ops::Device::Type::kMoore,
                                          {0, 1, 2, 3, 4, 5, 6, 7}))
    return 2;
  if (pthread_barrier_init(&ready, nullptr, kRanks) != 0) return 1;
  std::thread ranks[kRanks];
  for (int i = 0; i < kRanks; ++i) ranks[i] = std::thread(Run, i);
  for (auto& t : ranks) t.join();
  return pthread_barrier_destroy(&ready);
}
