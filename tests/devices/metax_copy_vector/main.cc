#include "../metax_device_fixture.h"
#include <infini/ops/contracts/copy.h>

#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Copy = contracts::Copy;

template <class Word> struct Storage {
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};

  explicit Storage(const std::vector<Word> &initial) {
    void *p = nullptr;
    check(mcMalloc(&p, initial.size() * sizeof(Word)));
    ptr.reset(p);
    check(mcMemcpy(p, initial.data(), initial.size() * sizeof(Word), mcMemcpyHostToDevice));
  }

  Word *data() const { return static_cast<Word *>(ptr.get()); }

  void verify(const std::vector<Word> &expected) const {
    std::vector<Word> actual(expected.size());
    check(mcMemcpy(actual.data(), data(), actual.size() * sizeof(Word), mcMemcpyDeviceToHost));
    require(actual == expected, "MetaX Copy changed a payload bit, gap or guard");
  }
};

// Compare raw storage, including both signed zeros, subnormals, infinities,
// distinct NaN payloads and the integer extrema. No floating-point conversions.
template <class Word>
void vectors(const sdk::Registry &registry, Context first, Context second, DataType dtype,
             const std::vector<Word> &patterns) {
  for (std::size_t n : {1, 127, 128, 129, 257}) {
    std::vector<Word> input(3 * n + 16);
    for (std::size_t i = 0; i < input.size(); ++i)
      input[i] = patterns[i % patterns.size()] ^ Word(i % 4 == 0 ? i : 0);
    const std::vector<Word> guard(input.size(), Word(0xd5a5));
    Storage<Word> src(input);
    for (const auto &layout : {Tensor::Strides{1, 1}, Tensor::Strides{2, 1},
                               Tensor::Strides{1, 3}, Tensor::Strides{2, 3},
                               Tensor::Strides{0, 1}}) {
      const auto dx = layout[0], dy = layout[1];
      Storage<Word> dst(guard);
      auto views = [&](std::size_t x, std::size_t y) {
        return Copy::Args{Tensor(src.data() + x, {n}, dtype, first.device, {dx}),
                          Tensor(dst.data() + y, {n}, dtype, first.device, {dy})};
      };
      const auto aligned = views(0, 0);
      auto plan = registry.prepare<Copy>(first, aligned, {dx != 1});
      require(plan.provider_id() == std::string("pilot.metax.copy.0:") + Copy::hash,
              "expected MetaX native Copy");
      require(plan.workspace_size_in_bytes() == 0, "unexpected short Copy workspace");
      // Rebind the prepared plan to element-aligned offsets and a different stream.
      auto expected = guard;
      plan.run(second, views(1, 3));
      check(mcStreamSynchronize(static_cast<mcStream_t>(second.stream)));
      for (std::size_t i = 0; i < n; ++i)
        expected[3 + i * dy] = input[1 + i * dx];
      dst.verify(expected);
      plan.run(first, aligned);
      check(mcStreamSynchronize(static_cast<mcStream_t>(first.stream)));
      for (std::size_t i = 0; i < n; ++i)
        expected[i * dy] = input[i * dx];
      dst.verify(expected);
      src.verify(input);
    }
  }
}

void aliases(const sdk::Registry &registry, const Context &ctx) {
  const auto type = DataType::kFloat32;
  std::vector<std::uint32_t> words(512);
  for (std::size_t i = 0; i < words.size(); ++i) words[i] = 0x7fc00000u + i;
  Storage<std::uint32_t> storage(words);
  for (std::ptrdiff_t stride : {1, 2}) {
    const Tensor x(storage.data() + 1, {128}, type, ctx.device, {stride});
    const Tensor shifted(storage.data() + 1 + stride, {128}, type, ctx.device, {stride});
    auto plan = registry.prepare<Copy>(ctx, {x, x}, {});
    plan.run(ctx, {x, x});
    require(!registry.can_prepare<Copy>(ctx, {x, shifted}, {}), "accepted partial overlap");
    require(!plan.run_if_supported(ctx, {x, shifted}, {}), "accepted overlapping rebind");
  }
  const Tensor x(storage.data(), {128}, type, ctx.device);
  const Tensor y(storage.data() + 256, {128}, DataType::kBFloat16, ctx.device);
  require(!registry.can_prepare<Copy>(ctx, {x, y}, {}), "accepted mixed dtype as Copy");
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  storage.verify(words);
}

void verify(const sdk::Registry &registry) {
  Stream a, b;
  Context first(Device(Device::Type::kMetax, 0)), second(first.device);
  first.stream = a.value;
  second.stream = b.value;
  vectors<std::uint16_t>(registry, first, second, DataType::kBFloat16,
                         {0, 0x8000, 1, 0xff7f, 0x7f7f, 0x7f80, 0xff80, 0x7fc1, 0x7f81});
  vectors<std::uint16_t>(registry, first, second, DataType::kFloat16,
                         {0, 0x8000, 1, 0xfbff, 0x7bff, 0x7c00, 0xfc00, 0x7e01, 0x7c01});
  vectors<std::uint32_t>(registry, first, second, DataType::kFloat32,
                         {0, 0x80000000, 1, 0xff7fffff, 0x7f7fffff, 0x7f800000, 0xff800000,
                          0x7fc00001, 0x7f800001});
  vectors<std::uint32_t>(registry, first, second, DataType::kInt32,
                         {0, 1, 0xffffffff, 0x80000000, 0x7fffffff});
  vectors<std::uint64_t>(registry, first, second, DataType::kInt64,
                         {0, 1, UINT64_MAX, UINT64_C(1) << 63, INT64_MAX});
  aliases(registry, first);
}
} // namespace

int main() try {
  int count = 0;
  check(mcGetDeviceCount(&count));
  require(count == 1, "Expose one MetaX device for this test");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  verify(sdk::global_registry());
  std::cout << "METAX_COPY_CONFORMANCE_PASS\n";
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
