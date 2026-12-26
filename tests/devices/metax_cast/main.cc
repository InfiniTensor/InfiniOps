#include <infini/ops/contracts/cast.h>
#include "../metax_device_fixture.h"

#include <memory>
#include <vector>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Cast = contracts::Cast;
using U16 = std::uint16_t;
using U32 = std::uint32_t;
using Byte = unsigned char;
constexpr auto bf = DataType::kBFloat16, fp = DataType::kFloat32, mask = DataType::kBool;

template<class T>
struct Array {
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};

  explicit Array(const std::vector<T> &data) {
    void *p = nullptr;
    check(mcMalloc(&p, data.size() * sizeof(T)));
    ptr.reset(p);
    check(mcMemcpy(p, data.data(), data.size() * sizeof(T), mcMemcpyHostToDevice));
  }

  T *data() const { return static_cast<T *>(ptr.get()); }

  void verify(const std::vector<T> &expected) const {
    std::vector<T> actual(expected.size());
    check(mcMemcpy(actual.data(), data(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (actual[i] != expected[i]) {
        std::cerr << "index " << i << " expected " << +expected[i] << " got " << +actual[i] << '\n';
        throw std::runtime_error("MetaX Cast bit mismatch");
      }
    }
  }
};

template<class X, class Y>
void dense(const sdk::Registry &registry, const Context &first, const Context &second,
           DataType from, DataType to, const std::vector<X> &input, const std::vector<Y> &golden) {
  for (std::size_t n : {1, 3, 255, 4095, 4096, 4097, 8194, 65539, 1048576}) {
    std::vector<X> values(n + 1);
    for (std::size_t i = 0; i < values.size(); ++i)
      values[i] = input[i % input.size()];
    const std::vector<Y> guard(n + 2, Y(37));
    Array<X> src(values), moved(values);
    Array<Y> dst(guard), rebound(guard);
    auto args = [&](X *x, Y *y) {
      return Cast::Args{Tensor(x, {n}, from, first.device), Tensor(y, {1, n}, to, first.device)};
    };
    auto a = args(src.data(), dst.data());
    auto plan = registry.prepare<Cast>(first, a, {});
    require(plan.workspace_size_in_bytes() == 0 && !plan.capture_safe(), "unexpected plan policy");
    // Reuse on a different nonblocking stream and naturally aligned, shifted storage.
    auto b = args(moved.data() + 1, rebound.data() + 1);
    plan.run(second, b);
    check(mcStreamSynchronize(static_cast<mcStream_t>(second.stream)));
    dst.verify(guard);
    auto expected = guard;
    for (std::size_t i = 1; i <= n; ++i)
      expected[i] = golden[i % golden.size()];
    rebound.verify(expected);
    plan.run(first, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(first.stream)));
    expected = guard;
    for (std::size_t i = 0; i < n; ++i)
      expected[i] = golden[i % golden.size()];
    dst.verify(expected);
    src.verify(values);
    moved.verify(values);
  }
}

// Both dimensions cross tile boundaries. Padding must never reach the output.
template<class X, class Y>
void transpose(const sdk::Registry &registry, const Context &ctx, DataType from, DataType to) {
  constexpr std::size_t rows = 67, cols = 97, stride = rows + 2;
  std::vector<X> input(cols * stride, X(37));
  std::vector<Y> expected(rows * cols + 1, Y(37));
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t col = 0; col < cols; ++col) {
      const U32 bits = 0x3800 + (row * cols + col) % 0x1000;
      input[col * stride + row] = X(from == fp ? bits << 16 : bits);
      expected[row * cols + col] = Y(to == fp ? bits << 16 : bits);
    }
  }
  Array<X> src(input);
  Array<Y> dst(std::vector<Y>(expected.size(), Y(37)));
  Cast::Args args{Tensor(src.data(), {rows, cols}, from, ctx.device, {1, stride}),
                  Tensor(dst.data(), {rows, cols}, to, ctx.device)};
  registry.prepare<Cast>(ctx, args, {}).run(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  dst.verify(expected);
  src.verify(input);
}

void layouts(const sdk::Registry &registry, const Context &ctx) {
  Array<U32> src({0, 0x3f800000, 0xc0000000, 0x40000000, 0x3f000000, 0x80000000, 0x40400000});
  Array<U16> dst({7, 7, 7, 7, 7, 7, 7});
  const Tensor y(dst.data(), {6}, bf, ctx.device);
  auto verify = [&](const Tensor &x, std::vector<U16> expected) {
    auto plan = registry.prepare<Cast>(ctx, {x, y}, {});
    plan.run(ctx, {x, y});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    dst.verify(expected);
  };
  verify(Tensor(src.data(), {2, 3}, fp, ctx.device, {4, 1}),
         {0, 0x3f80, 0xc000, 0x3f00, 0x8000, 0x4040, 7});
  verify(Tensor(src.data(), {2, 3}, fp, ctx.device, {1, 2}),
         {0, 0xc000, 0x3f00, 0x3f80, 0x4000, 0x8000, 7});
  verify(Tensor(src.data(), {2, 3}, fp, ctx.device, {0, 1}),
         {0, 0x3f80, 0xc000, 0, 0x3f80, 0xc000, 7});

  const Tensor x(src.data(), {6}, fp, ctx.device);
  const Tensor empty(src.data(), {0}, fp, ctx.device);
  const Tensor empty_out(dst.data(), {0}, bf, ctx.device);
  registry.prepare<Cast>(ctx, {empty, empty_out}, {}).run(ctx, {empty, empty_out});
  registry.prepare<Cast>(ctx, {x, x}, {}).run(ctx, {x, x});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  src.verify({0, 0x3f800000, 0xc0000000, 0x40000000, 0x3f000000, 0x80000000, 0x40400000});
  dst.verify({0, 0x3f80, 0xc000, 0, 0x3f80, 0xc000, 7});
  auto plan = registry.prepare<Cast>(ctx, {x, y}, {});
  const Tensor alias(src.data(), {6}, bf, ctx.device);
  require(!plan.run_if_supported(ctx, {x, alias}, {}), "overlap accepted after rebinding");
  const Tensor changed(src.data(), {2, 3}, fp, ctx.device, {4, 1});
  require(!plan.run_if_supported(ctx, {changed, y}, {}), "different metadata accepted");
  const Tensor unsupported(src.data(), {1, 1, 1, 1, 2, 3}, fp, ctx.device, {7, 7, 7, 7, 4, 1});
  require(!registry.can_prepare<Cast>(ctx, {unsupported, y}, {}), "rank-six strided input accepted");
  for (const auto &invalid : {Tensor(src.data() + 1, {6}, fp, ctx.device),
                              Tensor(src.data(), {6}, bf, ctx.device),
                              Tensor(dst.data(), {5}, bf, ctx.device),
                              Tensor(dst.data(), {2, 3}, bf, ctx.device, {2, 1})})
    require(!registry.can_prepare<Cast>(ctx, {x, invalid}, {}), "invalid cast accepted");
}

void nan_to_bfloat(const sdk::Registry &registry, const Context &ctx) {
  constexpr std::size_t n = 4097;
  std::vector<U32> values(n, 0x7fc12345);
  values.front() = 0x7f800001;
  values.back() = 0xff800001;
  Array<U32> src(values);
  Array<U16> dst(std::vector<U16>(n, 0));
  Cast::Args args{Tensor(src.data(), {n}, fp, ctx.device), Tensor(dst.data(), {n}, bf, ctx.device)};
  registry.prepare<Cast>(ctx, args, {}).run(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  std::vector<U16> result(n);
  check(mcMemcpy(result.data(), dst.data(), n * sizeof(U16), mcMemcpyDeviceToHost));
  for (auto bits : result)
    require((bits & 0x7fff) > 0x7f80, "NaN lost during BF16 conversion");
}

// cat.out writes promoted inputs to disjoint column intervals of the same
// eight-row output. Verify source immutability, row padding and every bit.
void shard_columns(const sdk::Registry &registry, const Context &first, const Context &second) {
  constexpr U32 guard = 0xa55afedc;
  for (std::size_t rows : {7, 8, 9}) {
    for (std::size_t cols : {1, 16, 257, 32767, 32768, 32769, 32772, 65537}) {
      const std::size_t pitch = cols + 12;
      auto args = [&](U16 *x, U32 *y) {
        return Cast::Args{Tensor(x, {rows, cols}, bf, first.device),
                          Tensor(y, {rows, cols}, fp, first.device, {static_cast<Tensor::Stride>(pitch), 1})};
      };
      auto plan = registry.prepare<Cast>(first, args(nullptr, nullptr), {});
      require(plan.provider_id() == "metax_maca.metax.conversion.cast.strided" &&
                  !plan.workspace_size_in_bytes() && !plan.capture_safe(), "unexpected shard plan");
      for (std::size_t shift : {0, 1}) {
        std::vector<U16> input(rows * cols + 2);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = U16(i * 40503u + shift);
        Array<U16> src(input);
        std::vector<U32> expected(rows * pitch + 2, guard);
        Array<U32> dst(expected);
        for (std::size_t row = 0; row < rows; ++row)
          for (std::size_t col = 0; col < cols; ++col)
            expected[row * pitch + 4 + shift + col] = U32(input[row * cols + shift + col]) << 16;
        const auto &ctx = shift ? second : first;
        auto a = args(src.data() + shift, dst.data() + 4 + shift);
        plan.call(ctx, a);
        check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
        src.verify(input);
        dst.verify(expected);
      }
    }
  }
}

void verify_all(const sdk::Registry &registry) {
  Stream a, b;
  Context first(Device(Device::Type::kMetax, 0)), second(first.device);
  first.stream = a.value;
  second.stream = b.value;
  // Signed zero, subnormal, both ties to even, finite maximum and infinities.
  dense<U32, U16>(registry, first, second, fp, bf,
                  {0, 0x80000000, 0x10000, 0x3f808000, 0x3f818000, 0x7f7fffff, 0x7f800000, 0xff800000},
                  {0, 0x8000, 1, 0x3f80, 0x3f82, 0x7f80, 0x7f80, 0xff80});
  dense<U16, U32>(registry, first, second, bf, fp,
                  {0, 0x8000, 1, 0xff7f, 0x7f80, 0xff80, 0x7fc0},
                  {0, 0x80000000, 0x10000, 0xff7f0000, 0x7f800000, 0xff800000, 0x7fc00000});
  dense<U32, Byte>(registry, first, second, fp, mask,
                   {0, 0x80000000, 1, 0x80000001, 0xff800000, 0x7fc00000, 0x3f800000},
                   {0, 0, 1, 1, 1, 1, 1});
  const std::vector<Byte> truth{0, 1, 2, 128, 255};
  dense<Byte, float>(registry, first, second, mask, fp, truth, {0, 1, 1, 1, 1});
  dense<Byte, std::int32_t>(registry, first, second, mask, DataType::kInt32, truth, {0, 1, 1, 1, 1});
  dense<Byte, std::int64_t>(registry, first, second, mask, DataType::kInt64, truth, {0, 1, 1, 1, 1});
  dense<std::int32_t, Byte>(registry, first, second, DataType::kInt32, mask,
                            {0, -1, INT32_MIN, INT32_MAX}, {0, 1, 1, 1});
  dense<std::int64_t, Byte>(registry, first, second, DataType::kInt64, mask,
                            {0, -1, INT64_MIN, INT64_MAX}, {0, 1, 1, 1});
  transpose<U16, U32>(registry, first, bf, fp);
  transpose<U32, U16>(registry, first, fp, bf);
  nan_to_bfloat(registry, first);
  layouts(registry, first);
  shard_columns(registry, first, second);
}
} // namespace

int main() {
  try {
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "Expose one MetaX device for this test");
    check(mcSetDevice(0));
    verify_all(sdk::global_registry());
    std::cout << "METAX_CAST_CONFORMANCE_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
