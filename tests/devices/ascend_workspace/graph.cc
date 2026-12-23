#include "../../../providers/ascend/aclnn/common/f43/workspace_pool_.h"
#include "native/ascend/workspace_pool_.h"

#include <array>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {
using infini::ops::ascend::aclnn::detail::check_workspace;
constexpr std::size_t bytes = 64;

void expect(const void *buffer, unsigned char value) {
  std::array<unsigned char, bytes> data{};
  check_workspace(aclrtMemcpy(data.data(), data.size(), buffer, data.size(),
                             ACL_MEMCPY_DEVICE_TO_HOST), "copy graph output");
  for (auto x : data)
    if (x != value)
      throw std::runtime_error("graph and eager output differ");
}

template <class Pool>
void check_graph(aclrtStream stream, void *output) {
  Pool pool;
  if (!pool.Ensure(nullptr, bytes).buf)
    throw std::runtime_error("default stream could not acquire eager workspace");
  const auto *warm = pool.Ensure(stream, bytes).buf;
  check_workspace(aclmdlRICaptureBegin(stream, static_cast<aclmdlRICaptureMode>(0)),
                  "begin capture");
  auto *recorded_workspace = pool.Ensure(stream, bytes).buf;
  if (recorded_workspace != warm)
    throw std::runtime_error("capture changed the warmed workspace");
  bool rejected = false;
  try {
    pool.Ensure(stream, bytes * 2);
  } catch (const std::runtime_error &error) {
    rejected = std::string(error.what()).find("must be warmed") != std::string::npos;
  }
  if (!rejected || pool.Ensure(stream, 0).buf)
    throw std::runtime_error("pool allowed capture growth or rejected the empty path");

  check_workspace(aclrtMemsetAsync(recorded_workspace, bytes, 0x61, bytes, stream),
                  "record node using warmed workspace");
  check_workspace(aclrtMemsetAsync(output, bytes, 0x23, bytes, stream), "record zero-workspace node");
  aclmdlRI graph = nullptr;
  check_workspace(aclmdlRICaptureEnd(stream, &graph), "finish capture");

  const auto *reuse = pool.Ensure(stream, bytes).buf;
  const auto *grown = pool.Ensure(stream, bytes * 2).buf;
  if (reuse != warm || grown == warm)
    throw std::runtime_error("capture changed eager reuse or growth");

  for (int i = 0; i < 2; ++i) {
    check_workspace(aclrtMemsetAsync(output, bytes, 0x32, bytes, stream), "run eager node");
    check_workspace(aclrtSynchronizeStream(stream), "complete eager");
    expect(output, 0x32);
    check_workspace(aclmdlRIExecuteAsync(graph, stream), "replay graph");
    check_workspace(aclrtSynchronizeStream(stream), "complete graph");
    expect(warm, 0x61);
    expect(output, 0x23);
  }
  check_workspace(aclmdlRIDestroy(graph), "destroy graph");
}
} // namespace

int main(int argc, char **argv) try {
  if (argc != 2)
    throw std::runtime_error("expected an explicit Ascend device ordinal");
  check_workspace(aclInit(nullptr), "initialize CANN");
  const auto ordinal = std::stoi(argv[1]);
  check_workspace(aclrtSetDevice(ordinal), "set device");
  aclrtStream stream = nullptr;
  check_workspace(aclrtCreateStream(&stream), "create stream");
  void *output = nullptr;
  check_workspace(aclrtMalloc(&output, bytes, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate output");
  check_graph<infini::ops::frozen_ascend::WorkspacePool>(stream, output);
  check_graph<infini::ops::ascend::WorkspacePool>(stream, output);
  check_workspace(aclrtFree(output), "release output");
  check_workspace(aclrtDestroyStream(stream), "destroy stream");

  // Installed providers can outlive CANN itself. Leave each policy with
  // a live allocation, then destroy the owning runtime before the pools.
  infini::ops::frozen_ascend::WorkspacePool frozen_after_finalize;
  infini::ops::ascend::WorkspacePool pinned_after_finalize;
  frozen_after_finalize.Ensure(nullptr, bytes);
  pinned_after_finalize.Ensure(nullptr, bytes);
  check_workspace(aclrtResetDevice(ordinal), "reset device");
  check_workspace(aclFinalize(), "finalize CANN");
  std::cout << "PASS both pool paths with real RI graph replay and eager growth\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
