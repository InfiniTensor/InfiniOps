#include "../cuda_eager_fixture.h"
#include <infini/ops/contracts/where_tensor.h>
#include <cstdint>
#include <iostream>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Where = contracts::WhereTensor;
using Strides = Tensor::Strides;
using Index = Tensor::Stride;

template <class T>
void check(Context &ctx, Stream &first, Stream &second, DataType dtype, std::size_t width,
           bool scalar_a, bool scalar_b, bool dense_mask = false) {
  const std::size_t batches = dense_mask ? 1 : 2, heads = dense_mask ? 1 : 3;
  const std::size_t n = batches * heads * width * width, span = n + 32;
  const Tensor::Shape shape{batches, heads, width, width};
  const Strides dense{Index(heads * width * width), Index(width * width), Index(width), 1};
  const Strides scalar{0, 0, 0, 0};
  // Every batch has a distinct pitched mask, reused across heads.
  const Strides rows{Index(2 * width + 1), 0, 2, 0};
  const auto mask_size = dense_mask ? n : batches * (2 * width + 1);
  std::vector<unsigned char> flags(mask_size + 16), actual_flags(flags.size());
  std::vector<T> original(span * 3), actual(original.size());
  constexpr std::uint32_t special[] = {0, 0x80000000u, 0x7f800000u, 0xff800000u,
      0x7fa1abcd, 0xffc34567, 0x7c000000, 0xfc000000, 0x7d110000, 0x7e220000, 0x00010000, 1};
  for (std::size_t i = 0; i < original.size(); ++i) {
    const auto bits = i % 23 < 12 ? special[i % 23] : std::uint32_t(i * 2654435761u);
    original[i] = T(bits >> (sizeof(T) == 2 ? 16 : 0));
  }
  void *data = nullptr, *mask = nullptr;
  const auto bytes = original.size() * sizeof(T);
  checked(cudaMalloc(&data, bytes));
  std::unique_ptr<void, decltype(&cudaFree)> storage(data, cudaFree);
  checked(cudaMalloc(&mask, flags.size()));
  std::unique_ptr<void, decltype(&cudaFree)> predicate(mask, cudaFree);
  auto *base = static_cast<T *>(data);
  auto bind = [&](std::size_t x, std::size_t y, std::size_t m, std::size_t z) {
    return Where::Args{
        Tensor(base + x, shape, dtype, ctx.device, scalar_a ? scalar : dense),
        Tensor(base + y, shape, dtype, ctx.device, scalar_b ? scalar : dense),
        Tensor(static_cast<unsigned char *>(mask) + m, shape, DataType::kBool, ctx.device,
               dense_mask ? dense : rows),
        Tensor(base + z, shape, dtype, ctx.device)};
  };

  ctx.stream = first.handle;
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Where>(ctx, bind(0, span, 0, 2 * span), {});
  require(plan.provider_id() == std::string("hygon.dtk.where_tensor:") + Where::hash,
          "unexpected WhereTensor provider");
  for (std::size_t pass = 0; pass < 3; ++pass) {
    const auto stream = pass == 1 ? second.handle : first.handle;
    ctx.stream = stream;
    // Overlap between the two read-only operands is legal, including a
    // scalar inside the dense tensor. The output must remain separate.
    const std::size_t x = pass == 1 ? 5 : 0;
    const std::size_t y = pass == 1 ? x : span + pass;
    const auto z = 2 * span + pass;
    const auto args = bind(x, y, pass, z);
    for (std::size_t i = 0; i < flags.size(); ++i)
      flags[i] = pass == 2 ? 0 : (i * 17 + pass) % 13 < 6;
    auto expected = original;
    for (std::size_t i = 0; i < n; ++i) {
      const auto r = i / width;
      const auto index = dense_mask ? i : r / (heads * width) * (2 * width + 1) + 2 * (r % width);
      expected[z + i] = flags[pass + index] ? original[x + (scalar_a ? 0 : i)]
                                            : original[y + (scalar_b ? 0 : i)];
    }
    checked(cudaMemcpyAsync(data, original.data(), bytes, cudaMemcpyHostToDevice, stream));
    checked(cudaMemcpyAsync(mask, flags.data(), flags.size(), cudaMemcpyHostToDevice, stream));
    auto reject = [&](const Where::Args &bad) {
      require(!registry.can_prepare<Where>(ctx, bad, {}) && !plan.run_if_supported(ctx, bad, {}),
              "overlapping output accepted");
    };
    reject(bind(x, y, pass, x));
    reject(bind(x, y, pass, y));
    if (!scalar_a) reject(bind(x, y, pass, x + n - 1));
    reject({args.input, args.other, Tensor(base + z, shape, DataType::kBool, ctx.device, rows), args.out});
    plan.run(ctx, args);
    checked(cudaMemcpyAsync(actual.data(), data, bytes, cudaMemcpyDeviceToHost, stream));
    checked(cudaMemcpyAsync(actual_flags.data(), mask, flags.size(), cudaMemcpyDeviceToHost, stream));
    checked(cudaStreamSynchronize(stream));
    require(actual == expected && actual_flags == flags, "selection, input or guard bits changed");
  }
}

void empty(Context &ctx) {
  Buffer data({1.0f});
  for (auto shape : {Tensor::Shape{0, 3, 315, 315}, Tensor::Shape{1, 3, 0, 315},
                     Tensor::Shape{1, 3, 315, 0}}) {
    Tensor t(data.data.get(), shape, DataType::kFloat32, ctx.device);
    Tensor mask(data.data.get(), shape, DataType::kBool, ctx.device);
    Where::Args a{t, t, mask, t};
    sdk::global_registry().prepare<Where>(ctx, a, {}).run(ctx, a);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    require(data.read()[0] == 1.0f, "empty selection wrote data");
  }
}
} // namespace

int main() try {
  checked(cudaSetDevice(0));
  Stream first, second;
  Context ctx(Device(Device::Type::kHygon, 0));
  ctx.stream = first.handle;
  empty(ctx);
  for (bool a : {false, true}) {
    for (bool b : {false, true}) {
      check<std::uint32_t>(ctx, first, second, DataType::kFloat32, 315, a, b);
      check<std::uint16_t>(ctx, first, second, DataType::kBFloat16, 346, a, b);
      check<std::uint16_t>(ctx, first, second, DataType::kFloat16, 455, a, b);
    }
  }
  for (auto w : {255, 256, 512, 513})
    check<std::uint16_t>(ctx, first, second, DataType::kBFloat16, w, true, false);
  check<std::uint16_t>(ctx, first, second, DataType::kBFloat16, 315, true, true, true);
  std::cout << "WhereTensor square selection passed\n";
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
