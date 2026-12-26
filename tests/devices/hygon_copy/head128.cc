#include <infini/ops/contracts/copy.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Word = std::uint16_t;
using Size = std::size_t;

// Keep both the payload and the guards in the integer domain, including every
// NaN encoding. Never convert BF16 values to float for comparison.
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
    require(got == expected, "head payload, padding or read-only input changed");
  }
};

template <class F>
void rejected(F call) {
  try {
    call();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid Copy binding accepted");
}

// Shape order and physical order are independent. Cover both directions,
// including a non-contiguous destination and a padded head-major view.
void exercise(const Context &ctx, const Context &other, Size t, Size h,
              bool heads_first, bool to_tokens, Size pad = 0) {
  constexpr Size d = 128;
  const Size pitch = t * d + pad, span = h * pitch;
  std::vector<Word> input(span + 64), expected(input.size());
  for (Size i = 0; i < input.size(); ++i)
    input[i] = static_cast<Word>(i * 3559 + (i >> 16) * 71);
  Storage src(input.size()), dst(input.size());
  checked(cudaMemcpy(src.data(), input.data(), input.size() * sizeof(Word), cudaMemcpyHostToDevice));
  // Complete default-stream staging before using either non-blocking stream.
  checked(cudaStreamSynchronize(nullptr));

  const auto view = [&](Word *p, bool tokens) {
    const Size hs = tokens ? d : pitch, ts = tokens ? h * d : d;
    return Tensor(p, {1, heads_first ? h : t, heads_first ? t : h, d},
                  DataType::kBFloat16, ctx.device,
                  {static_cast<long>(span), static_cast<long>(heads_first ? hs : ts),
                   static_cast<long>(heads_first ? ts : hs), 1});
  };
  const auto x = view(src.data(), !to_tokens), y = view(dst.data(), to_tokens);
  auto plan = functional::prepare_copy(ctx, x, y, {to_tokens});
  require(plan.provider_id() == std::string("pilot.hygon.copy.0:") + contracts::Copy::hash &&
              !plan.workspace_size_in_bytes(), "unexpected Copy implementation");
  functional::copy(ctx, x, x, {});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
  rejected([&] { functional::prepare_copy(ctx, x, view(src.data(), to_tokens), {}); });
  rejected([&] { plan.run(ctx, {x, view(src.data() + 1, to_tokens)}); });
  rejected([&] { plan.run(ctx, {x, view(dst.data(), !to_tokens)}); });

  const std::pair<Size, Size> offsets[] = {{0, 0}, {1, 0}, {0, 1}, {7, 7}, {8, 16}, {0, 0}};
  unsigned pass = 0;
  for (auto offset : offsets) {
    const Size from = 16 + offset.first, to = 16 + offset.second;
    const auto &active = pass++ % 2 ? other : ctx;
    const auto stream = static_cast<cudaStream_t>(active.stream);
    checked(cudaMemsetAsync(dst.data(), 0xa5, expected.size() * sizeof(Word), stream));
    plan.run(active, {view(src.data() + from, !to_tokens), view(dst.data() + to, to_tokens)});
    checked(cudaStreamSynchronize(stream));
    std::fill(expected.begin(), expected.end(), Word{0xa5a5});
    for (Size i = 0; i < t; ++i)
      for (Size j = 0; j < h; ++j) {
        const Size a = (i * h + j) * d, b = j * pitch + i * d;
        std::copy_n(input.data() + from + (to_tokens ? b : a), d,
                    expected.data() + to + (to_tokens ? a : b));
      }
    dst.compare(expected);
    src.compare(input);
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "usage: hygon_copy_head128 pci-bdf (one visible device)");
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
    for (Size t : {255, 256, 337, 768, 769})
      for (Size h : {8, 32})
        for (bool heads_first : {false, true})
          for (bool to_tokens : {false, true})
            exercise(ctx, other, t, h, heads_first, to_tokens);
    for (bool to_tokens : {false, true}) {
      exercise(ctx, other, 337, 8, false, to_tokens, 8);
      exercise(ctx, other, 337, 16, true, to_tokens);
    }
    std::cout << "HYGON_COPY_HEAD128_PASS pci=" << bus << '\n';
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
