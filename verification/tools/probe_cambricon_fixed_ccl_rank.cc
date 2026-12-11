// Compare both public initialization modes on one installation of InfiniCCL.
#include "comm.h"

#include <cnrt.h>

#include <array>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

namespace {
constexpr int rank_count = 2;
constexpr std::array<float, 4> expected{3, 2, -1, 1};

template <class Status>
void checked(Status status, const char *call) {
  if (static_cast<int>(status) != 0)
    throw std::runtime_error(std::string(call) + " returned " +
                             std::to_string(static_cast<int>(status)));
}

void all_reduce(int rank, infinicclUniqueId clique, std::array<float, 4> &result) {
  checked(cnrtSetDevice(rank), "cnrtSetDevice");
  infinicclComm_t comm = nullptr;
  checked(infinicclCommInitRank(&comm, rank_count, clique, rank),
          "infinicclCommInitRank");
  if (!comm)
    throw std::runtime_error("CommInitRank returned an empty handle");

  std::array<float, 4> send =
      rank == 0 ? std::array<float, 4>{1, 3, -2, 0} : std::array<float, 4>{2, -1, 1, 1};
  void *input = nullptr, *output = nullptr;
  cnrtQueue_t queue = nullptr;
  const auto bytes = sizeof(send);
  checked(cnrtMalloc(&input, bytes), "cnrtMalloc(input)");
  checked(cnrtMalloc(&output, bytes), "cnrtMalloc(output)");
  checked(cnrtQueueCreate(&queue), "cnrtQueueCreate");
  checked(cnrtMemcpy(input, send.data(), bytes, cnrtMemcpyHostToDev), "cnrtMemcpy(input)");
  checked(infinicclAllReduce(input, output, send.size(), infinicclFloat32, infinicclSum,
                             comm, queue), "infinicclAllReduce");
  checked(cnrtQueueSync(queue), "cnrtQueueSync");
  checked(cnrtMemcpy(result.data(), output, bytes, cnrtMemcpyDevToHost), "cnrtMemcpy(output)");
  checked(infinicclCommDestroy(comm), "infinicclCommDestroy");
  checked(cnrtQueueDestroy(queue), "cnrtQueueDestroy");
  checked(cnrtFree(output), "cnrtFree(output)");
  checked(cnrtFree(input), "cnrtFree(input)");
}
} // namespace

int main() {
  try {
    unsigned device_count = 0;
    checked(cnrtGetDeviceCount(&device_count), "cnrtGetDeviceCount");
    if (device_count != rank_count)
      throw std::runtime_error("probe requires exactly two visible Cambricon devices");
    checked(cnrtSetDevice(0), "cnrtSetDevice");
    const int devices[]{0, 1};
    infinicclComm_t handles[rank_count]{};
    const auto init_all = infinicclCommInitAll(handles, rank_count, devices);
    if (init_all != infinicclNotSupported || handles[0] || handles[1])
      throw std::runtime_error("the pinned CommInitAll result differs from the original wheel");
    std::cout << "FIXED_COMM_INIT_ALL_NOT_SUPPORTED handles=0,0" << std::endl;

    infinicclUniqueId clique{};
    checked(infinicclGetUniqueId(&clique), "infinicclGetUniqueId");
    std::array<std::array<float, 4>, rank_count> results{};
    std::array<std::exception_ptr, rank_count> errors{};
    std::array<std::thread, rank_count> workers;
    for (int rank = 0; rank < rank_count; ++rank)
      workers[rank] = std::thread([&, rank] {
        try {
          all_reduce(rank, clique, results[rank]);
        } catch (...) {
          errors[rank] = std::current_exception();
        }
      });
    for (auto &worker : workers)
      worker.join();
    for (int rank = 0; rank < rank_count; ++rank) {
      if (errors[rank])
        std::rethrow_exception(errors[rank]);
      if (results[rank] != expected)
        throw std::runtime_error("FP32 all-reduce output differs");
      std::cout << "FIXED_COMM_INIT_RANK_ALL_REDUCE rank=" << rank << " values=3,2,-1,1\n";
    }
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
