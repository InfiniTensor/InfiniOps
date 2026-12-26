#include <infini/ops/contracts/sum.h>
#include <mcr/mc_runtime.h>
#include <mcr/mc_runtime_api_deprecated.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;

void check(mcError_t status) {
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

using Buffer = std::unique_ptr<void, decltype(&mcFree)>;
Buffer allocate(std::size_t bytes) {
  void *p = nullptr;
  if (bytes) check(mcMalloc(&p, bytes));
  return Buffer(p, mcFree);
}

struct Stream {
  mcStream_t value{};
  Stream() { check(mcStreamCreateWithFlags(&value, mcStreamNonBlocking)); }
  ~Stream() { mcStreamDestroy(value); }
  Stream(const Stream &) = delete;
};

void test_last(Context ctx, std::size_t rows, std::size_t width, bool keep, bool candidate) {
  // Offset both addresses by one float, retaining a guard on either side.
  constexpr auto guard = 0x42aa1234u;
  std::vector<float> host(rows * width + 2, 0.f);
  std::vector<std::uint32_t> expected(rows + 2, guard), actual(rows + 2, guard);
  for (std::size_t row = 0; row < rows; ++row) {
    float *p = host.data() + 1 + row * width;
    const auto half = width == 256 ? 128u : 512u;
    float result = 0;
    switch (row % 6) {
    case 0:
      // Pair the two large values before adding the unit at column 1.
      p[0] = 0x1p80f;
      p[half] = -0x1p80f;
      p[1] = 1.f;
      result = 1.f;
      break;
    case 1:
      // A sequential scan would retain the last unit, but the tree loses it.
      p[0] = 0x1p80f;
      p[1] = -0x1p80f;
      p[half] = 1.f;
      break;
    case 2:
      if (width > 1024) {
        p[0] = 0x1p80f;
        p[512] = -0x1p80f;
        p[1024] = 3.f;
        result = 3.f;
      }
      break;
    case 3:
      std::fill_n(p, width, -0.f);
      break;
    case 4: {
      const std::uint32_t first = 0x7fc01234, second = 0xff811234;
      std::memcpy(p, &first, sizeof(first));
      std::memcpy(p + 1, &second, sizeof(second));
      expected[1 + row] = second | 0x00400000u;
      continue;
    }
    default:
      result = static_cast<float>(row + 1);
      p[width - 1] = result;
    }
    std::memcpy(&expected[1 + row], &result, sizeof(result));
  }
  auto input = allocate(host.size() * sizeof(float)), output = allocate(actual.size() * sizeof(float));
  check(mcMemcpy(input.get(), host.data(), host.size() * sizeof(float), mcMemcpyHostToDevice));
  check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(float), mcMemcpyHostToDevice));
  Tensor x(static_cast<float *>(input.get()) + 1, {1, rows, width}, DataType::kFloat32, ctx.device);
  Tensor y(static_cast<float *>(output.get()) + 1, keep ? Tensor::Shape{1, rows, 1} : Tensor::Shape{1, rows},
           DataType::kFloat32, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? -1 : 2}, keep});
  if (candidate && plan.workspace_size_in_bytes() != 0)
    throw std::runtime_error("dense last-axis Sum unexpectedly requests workspace");
  auto scratch = allocate(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.get();
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
  plan.run(ctx, {x, y});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(float), mcMemcpyDeviceToHost));
  if (actual != expected) throw std::runtime_error("last-axis Sum order, NaN payload or guard");
  std::cout << "PASS last-axis FP32 rows=" << rows << " width=" << width
            << " workspace=" << ctx.workspace_size_in_bytes << '\n';
}

} // namespace

int main(int argc, char **argv) {
  try {
    const int ordinal = argc > 1 ? std::stoi(argv[1]) : 0;
    check(mcSetDevice(ordinal));
    Stream stream;
    Context ctx(Device(Device::Type::kMetax, ordinal));
    ctx.stream = stream.value;
    const bool check_workspace = argc < 3 || std::string(argv[2]) != "--baseline";
    test_last(ctx, 256, 1152, false, check_workspace);
    test_last(ctx, 407, 2560, false, check_workspace);
    test_last(ctx, 3256, 256, true, check_workspace);
    test_last(ctx, 257, 4096, true, check_workspace);
    std::cout << "PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
