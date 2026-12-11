#include <infiniccl/infiniccl.h>

#include <array>
#include <iostream>

namespace {
bool check_local_handles(int devices) {
  // The frozen Ascend recipe's OpenMPI build has CPU as its only active
  // device. Exercise the exact CommInitAll interface using virtual CPU IDs.
  const std::array<int, 2> ids{0, 1};
  std::array<infinicclComm_t, 2> handles{};
  const auto status = infinicclCommInitAll(handles.data(), devices, ids.data());
  std::cout << "devices=" << devices << " status=" << status
            << " first=" << bool(handles[0]) << " second=" << bool(handles[1])
            << std::endl;

  bool passed = status == infinicclSuccess && handles[0] && !handles[1];
  if (handles[1] && handles[1] != handles[0])
    passed = infinicclCommDestroy(handles[1]) == infinicclSuccess && passed;
  if (handles[0])
    passed = infinicclCommDestroy(handles[0]) == infinicclSuccess && passed;
  return passed;
}
} // namespace

int main(int argc, char **argv) {
  if (infinicclInit(&argc, &argv) != infinicclSuccess) {
    std::cerr << "InfiniCCL could not initialize its fixed MPI backend\n";
    return 1;
  }
  int rank = -1, size = -1;
  const bool queried = infinicclGetRank(&rank) == infinicclSuccess &&
                       infinicclGetSize(&size) == infinicclSuccess;
  std::cout << "rank=" << rank << " world_size=" << size << std::endl;
  bool passed = queried && rank == 0 && size == 1;
  if (passed)
    passed = check_local_handles(1) && check_local_handles(2);
  return infinicclFinalize() == infinicclSuccess && passed ? 0 : 2;
}
