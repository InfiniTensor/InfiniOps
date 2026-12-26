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

// All test operands and sums are exactly representable in BF16.
template <class T> T encode(float value) {
  if constexpr (sizeof(T) == 4) return value;
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<T>(bits >> 16);
}

// Dense BF16 column sums with two guards and offset input/output addresses.
void test_columns(Context ctx, std::size_t width, bool keep, bool candidate) {
  using T = std::uint16_t;
  constexpr auto dtype = DataType::kBFloat16;
  std::vector<T> host(4096 * width + 2, 0);
  std::vector<T> expected(width + 2, 0xdead), actual = expected;
  const bool specialized = width == 1152 || width == 4304;
  for (std::size_t col = 0; col < width; ++col) {
    T *p = host.data() + 1 + col;
    auto &result = expected[col + 1];
    // Adjacent widths exercise the fallback with exact, order-independent data.
    switch (specialized ? col % 7 : 6) {
    case 0:
      // Cancel before adding the unit at row 1.
      p[0] = encode<T>(0x1p80f);
      p[512 * width] = encode<T>(-0x1p80f);
      p[width] = result = encode<T>(1);
      break;
    case 1:
      // The unit is lost before the large terms meet.
      p[0] = encode<T>(0x1p80f);
      p[width] = encode<T>(-0x1p80f);
      p[512 * width] = encode<T>(1);
      result = 0;
      break;
    case 2:
      p[0] = encode<T>(256);
      p[512 * width] = encode<T>(1);
      p[1024 * width] = encode<T>(-256);
      result = encode<T>(1);
      break;
    case 3:
      p[0] = 0x7f80;
      p[width] = 0xff80;
      result = 0x7fff;
      break;
    case 4:
      p[4095 * width] = 0xff81;
      result = 0x7fff;
      break;
    case 5:
      for (unsigned row = 0; row < 4096; ++row) p[row * width] = 0x8000;
      result = 0;
      break;
    default:
      p[4095 * width] = result = encode<T>(static_cast<float>(col % 127 + 1));
    }
  }
  auto input = allocate(host.size() * sizeof(T)), output = allocate(actual.size() * sizeof(T));
  check(mcMemcpy(input.get(), host.data(), host.size() * sizeof(T), mcMemcpyHostToDevice));
  check(mcMemcpy(output.get(), actual.data(), actual.size() * sizeof(T), mcMemcpyHostToDevice));
  Tensor x(static_cast<T *>(input.get()) + 1, {4096, width}, dtype, ctx.device);
  Tensor y(static_cast<T *>(output.get()) + 1, keep ? Tensor::Shape{1, width} : Tensor::Shape{width},
           dtype, ctx.device);
  auto plan = functional::prepare_sum(ctx, x, y, {std::vector<std::int64_t>{keep ? 0 : -2}, keep});
  if (candidate && specialized && plan.workspace_size_in_bytes() != 0)
    throw std::runtime_error("dense column Sum unexpectedly requests workspace");
  auto scratch = allocate(plan.workspace_size_in_bytes());
  ctx.workspace = scratch.get();
  ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes();
  plan.run(ctx, {x, y});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  check(mcMemcpy(actual.data(), output.get(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
  if (actual != expected) throw std::runtime_error("column Sum order, NaN payload or guard");

  std::cout << "PASS column BF16 width=" << width << " workspace=" << plan.workspace_size_in_bytes() << '\n';
}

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
    for (auto width : {1151, 1152, 4304, 4305})
      test_columns(ctx, width, width != 1152, check_workspace);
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
