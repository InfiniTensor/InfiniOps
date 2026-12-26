#include <infini/ops/contracts/copy.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Word = std::uint16_t;
using Size = std::size_t;

struct Storage {
  std::unique_ptr<void, decltype(&cudaFree)> buffer{nullptr, cudaFree};
  explicit Storage(Size count) {
    void *p = nullptr;
    checked(cudaMalloc(&p, count * sizeof(Word)));
    buffer.reset(p);
  }
  Word *data() const { return static_cast<Word *>(buffer.get()); }
  void compare(const std::vector<Word> &expected) const {
    std::vector<Word> got(expected.size());
    checked(cudaMemcpy(got.data(), data(), got.size() * sizeof(Word), cudaMemcpyDeviceToHost));
    require(got == expected, "vision Copy payload, input or guard changed");
  }
};

template <class F>
void rejected(F call) {
  try {
    call();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid vision Copy binding accepted");
}

// Materialize [1, tokens, heads, width] from head-major attention output.
// Padding, broadcasting and odd widths must keep their actual strides.
void exercise(const Context &ctx, const Context &other, Size tokens, Size width = 64,
              Size src_pad = 0, Size dst_pad = 0, bool broadcast = false) {
  constexpr Size heads = 16;
  constexpr auto type = DataType::kBFloat16;
  const Size head_pitch = tokens * width + src_pad, row_pitch = heads * width + dst_pad;
  const Size span = std::max(heads * head_pitch, tokens * row_pitch);
  std::vector<Word> input(span + 64), expected(input.size());
  // Every 64K region traverses all BF16 encodings, including NaN payloads.
  // Changing the high-bit contribution prevents a head swap going unnoticed.
  for (Size i = 0; i < input.size(); ++i)
    input[i] = static_cast<Word>(i * 3559 + (i >> 16) * 71);
  Storage src(input.size()), dst(input.size());
  checked(cudaMemcpy(src.data(), input.data(), input.size() * sizeof(Word), cudaMemcpyHostToDevice));
  // Complete default-stream staging before using either non-blocking stream.
  checked(cudaStreamSynchronize(nullptr));

  using S = Tensor::Stride;
  auto source = [&](void *p) {
    return Tensor(p, {1, tokens, broadcast ? Size{1} : heads, width}, type, ctx.device,
                  {S(span), S(width), S(head_pitch), 1});
  };
  auto target = [&](void *p) {
    return Tensor(p, {1, tokens, heads, width}, type, ctx.device,
                  {S(span), S(row_pitch), S(width), 1});
  };
  const auto x = source(src.data()), y = target(dst.data());
  auto plan = functional::prepare_copy(ctx, x, y, {true});
  require(plan.provider_id() == std::string("pilot.hygon.copy.0:") + contracts::Copy::hash &&
              !plan.workspace_size_in_bytes(), "unexpected Copy implementation");
  functional::copy(ctx, x, x, {false});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  src.compare(input);
  rejected([&] { functional::prepare_copy(ctx, x, target(src.data()), {}); });
  rejected([&] { plan.run(ctx, {x, target(src.data() + 1)}); });
  rejected([&] { plan.run(ctx, {x, target(reinterpret_cast<char *>(dst.data()) + 1)}); });
  if (!broadcast)
    rejected([&] { plan.run(ctx, {x, source(dst.data())}); });

  // Offsets are in BF16 elements. Exercise every packet size, change stream
  // without changing the plan, then restore an aligned binding.
  const std::pair<Size, Size> offsets[] = {
      {0, 0}, {8, 16}, {1, 1}, {1, 0}, {0, 1}, {2, 4}, {4, 0}, {7, 7}, {0, 0}};
  unsigned pass = 0;
  for (auto [from, to] : offsets) {
    from += 16;
    to += 16;
    const auto &active = pass++ % 2 ? other : ctx;
    const auto stream = static_cast<cudaStream_t>(active.stream);
    checked(cudaMemsetAsync(dst.data(), 0xa5, expected.size() * sizeof(Word), stream));
    plan.run(active, {source(src.data() + from), target(dst.data() + to)});
    checked(cudaStreamSynchronize(stream));
    std::fill(expected.begin(), expected.end(), Word{0xa5a5});
    for (Size h = 0; h < heads; ++h)
      for (Size t = 0; t < tokens; ++t)
        std::copy_n(input.data() + from + (broadcast ? 0 : h * head_pitch) + t * width, width,
                    expected.data() + to + t * row_pitch + h * width);
    src.compare(input);
    dst.compare(expected);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_copy_head64 pci-bdf (one visible device)");
    int count = 0;
    checked(cudaGetDeviceCount(&count));
    require(count == 1, "expected one visible DCU");
    char bus[64]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    require(std::string(bus) == argv[1], "wrong DCU");
    checked(cudaSetDevice(0));
    Stream first, second;
    Context ctx(Device(Device::Type::kHygon, 0)), other(ctx.device);
    ctx.stream = first.handle;
    other.stream = second.handle;
    for (Size tokens : {1023, 1024, 1025, 1026, 1517, 2048, 2049})
      exercise(ctx, other, tokens);
    for (Size width : {63, 65})
      exercise(ctx, other, 1025, width);
    exercise(ctx, other, 1025, 64, 8);
    exercise(ctx, other, 1025, 64, 0, 8);
    exercise(ctx, other, 1025, 64, 0, 0, true);
    std::cout << "HYGON_COPY_HEAD64_PASS pci=" << bus << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
