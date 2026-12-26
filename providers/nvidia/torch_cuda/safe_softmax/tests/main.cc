#include <infini/ops/contracts/safe_softmax.h>
#include "../../../../../tests/devices/cuda_device_fixture.h"
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <thread>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Op = contracts::SafeSoftmax;
constexpr auto fp = DataType::kFloat32;
constexpr auto provider = "nvidia.torch_cuda.safe_softmax";

float *ptr(Buffer &b) { return static_cast<float *>(b.data.get()); }

// Logical rows are columns in a transposed input. Output holes and both
// guards are part of the expected result. Compare finite rows in FP64.
void numerical(const Context &ctx, size_t width) {
  constexpr size_t rows = 19;
  constexpr float inf = std::numeric_limits<float>::infinity();
  const auto step = width * 2 + 5;
  std::vector<float> input(rows * width + 2, -37.f), initial(rows * step + 2, 91.f);
  for (size_t c = 0; c < width; ++c) {
    auto *col = input.data() + 1 + rows * c;
    for (size_t r = 0; r < rows; ++r)
      col[r] = (int((r * 73 + c * 53) % 997) - 499) / 17.f;
    col[0] = -inf;
    col[1] = c ? -inf : NAN;
    col[2] = c ? -inf : inf;
    col[3] = c ? -inf : std::numeric_limits<float>::lowest();
    col[4] = c % 3 ? -inf : -0.f;
    col[5] = c == width / 2 ? NAN : col[5];
    col[6] = c == width - 1 ? inf : col[6];
    col[7] = std::numeric_limits<float>::max();
  }
  Buffer x(input), y(initial);
  const Tensor a(ptr(x) + 1, {width, rows}, fp, ctx.device, {rows, 1});
  const Tensor b(ptr(y) + 1, {width, rows}, fp, ctx.device, {2, std::ptrdiff_t(step)});
  auto plan = sdk::global_registry().prepare<Op>(ctx, {a, b}, {-2}, {provider});
  require(plan.provider_id() == provider, "unexpected explicit provider");
  plan.run(ctx, {a, b});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  require(!std::memcmp(x.read().data(), input.data(), x.bytes()), "changed input");
  auto result = y.read();
  double max_error = 0;
  for (size_t r = 0; r < rows; ++r) {
    auto at = [&](size_t c) { return double(input[1 + rows * c + r]); };
    double peak = -inf;
    for (size_t c = 0; c < width; ++c) peak = std::max(peak, at(c));
    const bool invalid = r == 1 || r == 2 || r == 5 || r == 6;
    double sum = 0;
    if (r && !invalid)
      for (size_t c = 0; c < width; ++c) sum += std::exp(at(c) - peak);
    for (size_t c = 0; c < width; ++c) {
      auto &v = result[1 + r * step + 2 * c];
      if (invalid) require(std::isnan(v), "NaN/+inf failed to propagate");
      else if (at(c) == -inf) require(v == 0 && !std::signbit(v), "expected +0");
      else {
        const double ref = std::exp(at(c) - peak) / sum;
        const double error = std::abs(double(v) - ref);
        require(error <= 1e-7 + 2e-6 * ref, "finite mismatch");
        max_error = std::max(max_error, error);
      }
      v = 91.f;
    }
  }
  require(result == initial, "out-of-view write");
  std::cout << "PASS axis=-2 width=" << width << " rows=" << rows
            << " max_abs=" << max_error << " nonfinite/+0/holes/input\n";
}

struct Fence {
  cudaStream_t stream;
  std::atomic<bool> open{false}, expired{false};
  ~Fence() {
    open = true;
    cudaStreamSynchronize(stream);
  }
  static void CUDART_CB wait(void *p) {
    auto &f = *static_cast<Fence *>(p);
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!f.open.load()) {
      if (std::chrono::steady_clock::now() > deadline) {
        f.expired = true;
        return;
      }
      std::this_thread::yield();
    }
  }
};

void rebind(const Context &first, const Context &second) {
  const auto &registry = sdk::global_registry();
  const auto d = first.device;
  const auto stream = static_cast<cudaStream_t>(second.stream);
  const std::vector<float> sentinel(10, -17.f);
  Buffer old({1, 2, 3, 4}), old_out(sentinel), x({1, 2, 3, 4}), y(sentinel), copy(sentinel);
  const Tensor a(ptr(old), {2, 4}, fp, d, {0, 1}), b(ptr(old_out) + 1, {2, 4}, fp, d);
  const Tensor u(ptr(x), {2, 4}, fp, d, {0, 1}), v(ptr(y) + 1, {2, 4}, fp, d);
  auto plan = registry.prepare<Op>(first, {a, b}, {1});
  require(plan.provider_id() == provider && !plan.capture_safe() &&
          !plan.workspace_size_in_bytes(), "provider capability mismatch");
  require(!registry.can_prepare<Op>(first, {a, b}, {1}, {"missing"}), "explicit ID fell back");
  require(!registry.can_prepare<Op>(first, {a, Tensor(ptr(old) + 1, {2, 4}, fp, d)}, {1}),
          "partial alias accepted");
  require(!registry.can_prepare<Op>(first, {a, Tensor(ptr(y), {2, 4}, fp, d, {1, 1})}, {1}),
          "overlapping output accepted");
  require(!plan.run_if_supported(second, {u, v}, {0}), "changed axis executed");
  require(!plan.run_if_supported(second, {v, u}, {1}), "overlapping output executed");
  require(!plan.run_if_supported(second, {Tensor(ptr(y) + 1, {2, 4}, fp, d, {0, 1}), v}, {1}),
          "alias executed");
  require(!plan.run_if_supported(second, {Tensor(nullptr, {2, 4}, fp, d, {0, 1}), v}, {1}),
          "missing input executed");
  auto other = second;
  other.stream = cudaStreamPerThread;
  require(!plan.run_if_supported(other, {u, v}, {1}), "unsupported stream executed");
  // A private driver context on the same visible ordinal has its own stream.
  // Drop only the context created here, leaving the caller's context intact.
  CUcontext foreign = nullptr;
  require(cuCtxCreate(&foreign, 0, 0) == CUDA_SUCCESS, "create test context");
  {
    const auto cleanup = [](CUcontext handle) { cuCtxDestroy(handle); };
    std::unique_ptr<std::remove_pointer_t<CUcontext>, decltype(cleanup)> owned(foreign, cleanup);
    other.stream = nullptr;
    require(!registry.can_prepare<Op>(other, {u, v}, {1}), "secondary context prepared");
    require(!plan.run_if_supported(other, {u, v}, {1}), "secondary context executed");
    require(!plan.run_if_supported(second, {u, v}, {1}), "foreign stream executed");
  }
  Graph graph;
  capture_graph(graph, stream, [&] {
    require(!plan.run_if_supported(second, {u, v}, {1}), "accepted capture");
  });
  require(y.read() == sentinel, "rejection modified output");

  // Warm the allocator before blocking the producer. A submission to the
  // ambient stream would read stale data before the producer is released.
  const auto ambient = c10::cuda::getStreamFromExternal(static_cast<cudaStream_t>(first.stream), 0);
  const c10::cuda::CUDAStreamGuard guard(ambient);
  plan.run(second, {u, v});
  checked(cudaStreamSynchronize(stream));
  y.reset(sentinel);
  Fence fence{stream};
  checked(cudaLaunchHostFunc(stream, Fence::wait, &fence));
  checked(cudaMemsetAsync(ptr(x), 0, x.bytes(), stream));
  require(plan.run_if_supported(second, {u, v}, {1}), "rebind failed");
  checked(cudaMemcpyAsync(ptr(copy), ptr(y), y.bytes(), cudaMemcpyDeviceToDevice, stream));
  checked(cudaStreamSynchronize(ambient.stream()));
  checked(cudaStreamSynchronize(nullptr));
  fence.open = true;
  checked(cudaStreamSynchronize(stream));
  require(!fence.expired && c10::cuda::getCurrentCUDAStream() == ambient, "stream leaked or blocked");
  auto expected = sentinel;
  std::fill(expected.begin() + 1, expected.end() - 1, .25f);
  require(copy.read() == expected && y.read() == expected, "stream ordering failed");
  require(old_out.read() == sentinel, "stale output address");
  Context implicit(d);
  plan.run(implicit, {a, b});
  checked(cudaStreamSynchronize(nullptr));
  require(old_out.read()[4] > .64f && c10::cuda::getCurrentCUDAStream() == ambient,
          "default stream rebind");
  std::cout << "PASS provider=" << plan.provider_id()
            << " broadcast/rebind/stream-order/restore/capture/context/alias/rejection\n";
}
} // namespace

int main() try {
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "expose one GPU");
  checked(cudaSetDevice(0));
  char bus[32]{};
  checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
  std::cout << "logical=0 bus=" << bus << '\n';
  Stream x, y;
  Context a(Device(Device::Type::kNvidia, 0)), b(a.device);
  a.stream = x.handle;
  b.stream = y.handle;
  for (auto width : {1, 3, 31, 257, 4096, 4097}) numerical(a, width);
  rebind(a, b);
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
