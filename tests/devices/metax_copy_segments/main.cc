#include <infini/ops/contracts/copy.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Copy = contracts::Copy;
using Word = std::uint16_t;
const Policy packed{"metax_maca.metax.movement.copy.packed"};
constexpr auto dtype = DataType::kBFloat16;

class Storage {
  std::unique_ptr<void, decltype(&mcFree)> memory_{nullptr, mcFree};

public:
  explicit Storage(const std::vector<Word> &values) {
    void *ptr{};
    check(mcMalloc(&ptr, values.size() * sizeof(Word)));
    memory_.reset(ptr);
    check(mcMemcpy(ptr, values.data(), values.size() * sizeof(Word), mcMemcpyHostToDevice));
  }

  Word *data() const { return static_cast<Word *>(memory_.get()); }

  void verify(const std::vector<Word> &expected) const {
    std::vector<Word> actual(expected.size());
    check(mcMemcpy(actual.data(), data(), actual.size() * sizeof(Word), mcMemcpyDeviceToHost));
    require(actual == expected, "segment contents, source or guards changed");
  }
};

// Copy each parameter into a narrow view of one rank. Adjacent ranks and
// prefix/suffix guards must remain untouched, including on plan reuse.
void segments(const sdk::Registry &registry, const Context &first, const Context &second,
              const Policy &policy) {
  const std::vector<std::size_t> widths{6, 6, 5120, 16, 131072, 131076, 0,
                                        65537, 1, 3, 640, 32767, 32768, 32769};
  const auto pitch = std::accumulate(widths.begin(), widths.end(), std::size_t{});
  std::vector<Word> values(pitch + 32);
  // All BF16 encodings, including signed zeros, subnormals and NaN payloads.
  std::iota(values.begin(), values.end(), 0u);
  const Storage input(values);
  std::vector<Word> reference(8 * pitch + 32, 0xa5a5);
  const Storage output(reference);
  std::size_t offset = 0;
  for (const auto width : widths) {
    auto view = [&](Word *ptr) { return Tensor(ptr, {width}, dtype, first.device); };
    const auto expected = policy.provider_id.empty() ? std::string("pilot.metax.copy.0:") + Copy::hash
                                                     : policy.provider_id;
    auto plan = registry.prepare<Copy>(first, {view(nullptr), view(nullptr)}, {true}, policy);
    require(plan.provider_id() == expected && plan.workspace_size_in_bytes() == 0,
            "unexpected MetaX Copy provider or workspace");
    for (const auto rank : {0u, 5u, 7u}) {
      const auto &ctx = rank == 5 ? second : first;
      const auto src = offset + rank;
      const auto dst = 16 + rank * pitch + offset;
      plan.call(ctx, {view(input.data() + src), view(output.data() + dst)});
      // The exact same view is legal and must leave the result unchanged.
      const auto alias = view(output.data() + dst);
      plan.call(ctx, {alias, alias});
      std::copy_n(values.data() + src, width, reference.data() + dst);
    }
    offset += width;
  }
  check(mcStreamSynchronize(static_cast<mcStream_t>(first.stream)));
  check(mcStreamSynchronize(static_cast<mcStream_t>(second.stream)));
  output.verify(reference);
  input.verify(values);
}

void strided_and_invalid(const sdk::Registry &registry, const Context &ctx) {
  constexpr std::size_t n = 65539;
  std::vector<Word> values(2 * n + 2), reference(2 * n + 2, 0xdead);
  std::iota(values.begin(), values.end(), 0u);
  const Storage input(values), output(reference);
  const Tensor src(input.data(), {n}, dtype, ctx.device);
  const Tensor dst(output.data() + 1, {n}, dtype, ctx.device, {2});
  const Tensor overlap(input.data() + 1, {n}, dtype, ctx.device);
  const Tensor different(output.data(), {n}, DataType::kFloat16, ctx.device);
  require(!registry.can_prepare<Copy>(ctx, {src, overlap}, {}), "partial overlap accepted");
  require(!registry.can_prepare<Copy>(ctx, {src, different}, {}), "dtype conversion accepted");
  require(!registry.can_prepare<Copy>(ctx, {src, overlap}, {}, packed), "packed partial overlap accepted");
  require(!registry.can_prepare<Copy>(ctx, {src, different}, {}, packed), "packed dtype conversion accepted");
  require(!registry.can_prepare<Copy>(ctx, {src, dst}, {}, packed), "packed strided view accepted");
  auto no_stream = ctx;
  no_stream.stream = nullptr;
  require(!registry.can_prepare<Copy>(no_stream, {src, src}, {}, packed), "packed null stream accepted");
  auto plan = registry.prepare<Copy>(ctx, {src, dst}, {});
  plan.call(ctx, {src, dst});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  for (std::size_t i = 0; i < n; ++i) reference[1 + 2 * i] = values[i];
  output.verify(reference);
  input.verify(values);
}

void fp32(const sdk::Registry &registry, const Context &ctx) {
  constexpr std::size_t n = 65537;
  std::vector<Word> values(2 * n + 8), reference(values.size(), 0xdead);
  std::iota(values.begin(), values.end(), 0u);
  const Storage input(values), output(reference);
  const Tensor src(input.data(), {n}, DataType::kFloat32, ctx.device);
  const Tensor dst(output.data() + 2, {n}, DataType::kFloat32, ctx.device);
  auto plan = registry.prepare<Copy>(ctx, {src, dst}, {}, packed);
  plan.call(ctx, {src, dst});
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  std::copy_n(values.begin(), 2 * n, reference.begin() + 2);
  output.verify(reference);
  input.verify(values);
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 2, "pass the MACA device index");
  Device device(Device::Type::kMetax, std::stoi(argv[1]));
  infini::rt::set_runtime_device_type(device.type());
  check(mcSetDevice(device.index()));
  Stream first, second;
  Context a(device), b(device);
  a.stream = first.value;
  b.stream = second.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  segments(registry, a, b, {});
  segments(registry, a, b, packed);
  strided_and_invalid(registry, a);
  fp32(registry, a);
  std::cout << "METAX_COPY_SEGMENTS_PASS\n";
}
