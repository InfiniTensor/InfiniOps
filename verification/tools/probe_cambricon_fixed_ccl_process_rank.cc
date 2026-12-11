// Model one independent PP rank process with the pinned public CCL API.
#include "comm.h"

#include <cnrt.h>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
template <class Status>
void checked(Status status, const char *call) {
  if (static_cast<int>(status) != 0)
    throw std::runtime_error(std::string(call) + " returned " +
                             std::to_string(static_cast<int>(status)));
}
} // namespace

int main(int argc, char **argv) {
  if (argc != 3)
    return 64;
  try {
    unsigned device_count = 0;
    checked(cnrtGetDeviceCount(&device_count), "cnrtGetDeviceCount");
    if (device_count != 2)
      throw std::runtime_error("probe requires exactly two visible Cambricon devices");

    const std::string mode = argv[1];
    infinicclUniqueId clique{};
    if (mode == "create_clique") {
      checked(cnrtSetDevice(0), "cnrtSetDevice");
      checked(infinicclGetUniqueId(&clique), "infinicclGetUniqueId");
      std::ofstream output(argv[2], std::ios::binary | std::ios::trunc);
      if (!output.write(reinterpret_cast<const char *>(&clique), sizeof(clique)))
        throw std::runtime_error("write clique ID failed");
      return 0;
    }
    if (mode != "0" && mode != "1")
      return 64;
    const auto rank = std::stoi(mode);
    checked(cnrtSetDevice(rank), "cnrtSetDevice");
    std::ifstream input(argv[2], std::ios::binary);
    if (!input.read(reinterpret_cast<char *>(&clique), sizeof(clique)))
      throw std::runtime_error("read clique ID failed");
    infinicclComm_t comm = nullptr;
    std::cout << "ENTER_COMM_INIT_RANK rank=" << rank << " device=" << rank << std::endl;
    const auto status = infinicclCommInitRank(&comm, 2, clique, rank);
    std::cout << "RETURN_COMM_INIT_RANK rank=" << rank << " status=" << status
              << " handle=" << (comm != nullptr) << std::endl;
    if (status == infinicclSuccess) {
      if (!comm)
        throw std::runtime_error("CommInitRank returned an empty handle");
      checked(infinicclCommDestroy(comm), "infinicclCommDestroy");
    }
    return status == infinicclSuccess ? 0 : 2;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
