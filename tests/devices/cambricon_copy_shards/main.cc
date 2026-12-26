#include "device.h"
#include <cnnl.h>
#include <infini/ops/contracts/copy.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <vector>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Word = std::uint16_t;
using Copy = contracts::Copy;

// Count public host waits on the submitting thread. Forward even the
// unexpected calls so the test never changes queue ordering.
thread_local unsigned queue_waits = 0, device_waits = 0, notifier_waits = 0;
thread_local cnrtQueue_t expected_queue = nullptr;
thread_local unsigned observed = 0, wrong = 0;

void observe(cnrtQueue_t queue) {
  if (!expected_queue) return;
  ++observed;
  if (queue != expected_queue) ++wrong;
}

unsigned waits() { return queue_waits + device_waits + notifier_waits; }
} // namespace

extern "C" cnrtRet_t cnrtQueueSync(cnrtQueue_t queue) {
  static auto next = reinterpret_cast<decltype(&cnrtQueueSync)>(dlsym(RTLD_NEXT, "cnrtQueueSync"));
  require(next != nullptr, "missing CNRT queue sync");
  ++queue_waits;
  return next(queue);
}

extern "C" cnrtRet_t cnrtSyncDevice() {
  static auto next = reinterpret_cast<decltype(&cnrtSyncDevice)>(dlsym(RTLD_NEXT, "cnrtSyncDevice"));
  require(next != nullptr, "missing CNRT device sync");
  ++device_waits;
  return next();
}

extern "C" cnrtRet_t cnrtWaitNotifier(cnrtNotifier_t notifier) {
  static auto next = reinterpret_cast<decltype(&cnrtWaitNotifier)>(dlsym(RTLD_NEXT, "cnrtWaitNotifier"));
  require(next != nullptr, "missing CNRT notifier wait");
  ++notifier_waits;
  return next(notifier);
}

// A blocking readback can mask a stale queue. Inspect the actual queue at
// the CNNL binding or BANG launch before any readback.
extern "C" cnnlStatus_t cnnlSetQueue(cnnlHandle_t handle, cnrtQueue_t queue) {
  static auto next = reinterpret_cast<decltype(&cnnlSetQueue)>(dlsym(RTLD_NEXT, "cnnlSetQueue"));
  require(next != nullptr, "missing CNNL queue binding");
  observe(queue);
  return next(handle, queue);
}

extern "C" cnrtRet_t cnrtInvokeKernel(const void *kernel, cnrtDim3_t dim,
                                      cnrtFunctionType_t type, void **args,
                                      std::size_t reserved, cnrtQueue_t queue) {
  static auto next = reinterpret_cast<decltype(&cnrtInvokeKernel)>(dlsym(RTLD_NEXT, "cnrtInvokeKernel"));
  require(next != nullptr, "missing CNRT launch");
  observe(queue);
  return next(kernel, dim, type, args, reserved, queue);
}

namespace {
constexpr std::size_t rows = 8;
constexpr Word guard = 0xa5a5;

Word pattern(std::size_t i) {
  constexpr Word special[] = {0, 0x8000, 1, 0x807f, 0x7f80, 0xff80, 0xffc5, 0x7f81};
  if (i % 97 < 8) return special[i % 97];
  return Word(((i * 2654435761u) >> 16) ^ (i >> 23));
}

// Keep the host cost bounded even when the last row starts above 2 GiB.
void source(Buffer &storage, bool initialize, unsigned seed) {
  std::vector<Word> block(1 << 20);
  for (std::size_t i = 0; i < storage.bytes / 2; i += block.size()) {
    auto *ptr = static_cast<Word *>(storage.data) + i;
    const auto n = std::min(block.size(), storage.bytes / 2 - i);
    if (initialize) {
      for (std::size_t j = 0; j < n; ++j) block[j] = pattern(i + j + seed);
      check(cnrtMemcpy(ptr, block.data(), n * 2, cnrtMemcpyHostToDev));
    } else {
      check(cnrtMemcpy(block.data(), ptr, n * 2, cnrtMemcpyDevToHost));
      for (std::size_t j = 0; j < n; ++j)
        require(block[j] == pattern(i + j + seed), "source or row gap modified");
    }
  }
}

void run(std::size_t pitch, const std::vector<std::size_t> &widths) {
  const Device device(Device::Type::kCambricon, 0);
  constexpr auto type = DataType::kBFloat16;
  const auto stride = static_cast<std::ptrdiff_t>(pitch);
  Queue first, second;
  Context ctx(device);
  Buffer input(rows * pitch * 2), other(input.bytes);
  source(input, true, 0);
  source(other, true, 19);

  for (auto width : widths) {
    const Tensor::Shape shape{rows, width};
    std::vector<Word> initial(rows * width + 64, guard);
    Buffer a(initial.size() * 2), b(a.bytes);
    auto bind = [&](Buffer &src, std::size_t col, Buffer &dst, std::size_t offset) {
      return Copy::Args{
          Tensor(static_cast<Word *>(src.data) + col, shape, type, device, {stride, 1}),
          Tensor(static_cast<Word *>(dst.data) + offset, shape, type, device)};
    };
    for (bool hint : {false, true}) {
      ctx.stream = first.value;
      const auto original = bind(input, 0, a, 0);
      auto plan = functional::prepare_copy_args(ctx, original, {hint});
      require(plan.provider_id() == std::string("pilot.cambricon.copy.0:") + Copy::hash,
              "unexpected Copy provider");
      Buffer ws(plan.workspace_size_in_bytes());
      ctx.workspace = ws.data;
      ctx.workspace_size_in_bytes = ws.bytes;
      auto check_one = [&](Buffer &src, std::size_t col, Buffer &dst, std::size_t offset,
                           cnrtQueue_t stream, unsigned seed) {
        ctx.stream = stream;
        const auto args = bind(src, col, dst, offset);
        dst.put(initial);
        auto expected = initial;
        for (std::size_t r = 0; r < rows; ++r)
          for (std::size_t j = 0; j < width; ++j)
            expected[offset + r * width + j] = pattern(seed + col + r * pitch + j);

        Tensor overlap(static_cast<Word *>(src.data) + col + 1, shape, type, device);
        Tensor changed(const_cast<void *>(args.input.data()), shape, type, device, {stride - 1, 1});
        expected_queue = stream;
        const auto submissions = observed;
        const auto before = waits();
        require(!plan.run_if_supported(ctx, {args.input, overlap}, {hint}), "partial overlap");
        require(!plan.run_if_supported(ctx, {changed, args.out}, {hint}), "changed pitch");
        require(!plan.run_if_supported(ctx, args, {!hint}), "changed copy hint");
        require(observed == submissions, "invalid binding submitted work");
        plan.run(ctx, args, {hint});
        expected_queue = nullptr;
        require(observed > submissions && !wrong, "missing or stale queue binding");
        require(before == waits(), "Copy waited inside submission");
        check(cnrtQueueSync(stream));
        require(dst.get<Word>() == expected, "incorrect row, stale address or guard");
      };
      check_one(input, 0, a, 0, first.value, 0);
      check_one(other, pitch - width - 1, b, 3, second.value, 19);
      check_one(input, 1, b, 0, first.value, 0);
      check_one(other, pitch - width, a, 5, second.value, 19);
      ctx.workspace = nullptr;
      ctx.workspace_size_in_bytes = 0;
      auto same = functional::prepare_copy(ctx, original.input, original.input, {hint});
      Buffer alias_ws(same.workspace_size_in_bytes());
      ctx.workspace = alias_ws.data;
      ctx.workspace_size_in_bytes = alias_ws.bytes;
      const auto before = waits();
      expected_queue = second.value;
      const auto submissions = observed;
      same.run(ctx, {original.input, original.input});
      expected_queue = nullptr;
      require(observed == submissions, "identical view submitted work");
      require(before == waits(), "exact alias waited");
      check(cnrtQueueSync(second.value));
      ctx.workspace = nullptr;
      ctx.workspace_size_in_bytes = 0;
    }
  }
  source(input, false, 0);
  source(other, false, 19);
  std::cout << "PASS pitch=" << pitch << " widths=" << widths.size()
            << " last_row_bytes=" << (rows - 1) * pitch * 2 << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
  use_isolated_card();
  infini::rt::set_runtime_device_type(Device::Type::kCambricon);
  Queue q;
  check(cnrtQueueSync(q.value));
  check(cnrtSyncDevice());
  require(queue_waits && device_waits, "host wait counters inactive");
  run(1048579, {15, 16, 17, 128, 512, 1024, 1025, 65535, 65536, 75264, 131071, 131072, 131073});
  // Optional on small devices. The full group needs two independent 3.18 GB inputs.
  if (argc == 2 && std::string(argv[1]) == "--large") {
    run(96473216, {16, 512, 524288, 2097152, 6291456});
    run(120908928, {128, 75264, 131072});
    run(198700160, {128, 512, 131072});
  }
  std::cout << "PASS no submission waits, two streams, both hints, exact alias, queue observations="
            << observed << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
