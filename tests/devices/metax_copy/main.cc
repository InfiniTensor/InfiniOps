#include <infini/ops/contracts/copy.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Copy = contracts::Copy;
using Bits = std::uint16_t;

__global__ void empty_kernel() {}

struct Storage {
  std::unique_ptr<void, decltype(&mcFree)> memory{nullptr, mcFree};

  explicit Storage(const std::vector<Bits> &values) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, values.size() * sizeof(Bits)));
    memory.reset(ptr);
    check(mcMemcpy(ptr, values.data(), values.size() * sizeof(Bits), mcMemcpyHostToDevice));
  }

  Bits *data() const { return static_cast<Bits *>(memory.get()); }

  void verify(const std::vector<Bits> &expected) const {
    std::vector<Bits> actual(expected.size());
    check(mcMemcpy(actual.data(), data(), actual.size() * sizeof(Bits), mcMemcpyDeviceToHost));
    require(actual == expected, "MetaX Copy changed data or guards");
  }
};

void split(const sdk::Registry &registry, const Context &ctx, const Context &other,
           std::size_t rows, std::size_t pitch, std::size_t width, std::size_t padding = 0) {
  constexpr Bits special[] = {0, 0x8000, 0x7f80, 0xff80, 0x7fc3, 0x7f81, 0x7f7f, 0xff7f, 1, 0x807f};
  std::vector<Bits> source(rows * pitch + 32);
  for (std::size_t i = 0; i < source.size(); ++i)
    source[i] = i % 31 < 10 ? special[i % 31] : static_cast<Bits>(i * 17 + i / 65536);
  Storage input(source);
  const auto dst_pitch = width + padding;
  const auto view = [&](Bits *ptr, std::size_t stride) {
    return Tensor(ptr, {rows, width}, DataType::kBFloat16, ctx.device,
                  {static_cast<Tensor::Stride>(stride), 1});
  };
  const auto plan_args = Copy::Args{view(nullptr, pitch), view(nullptr, dst_pitch)};
  auto plan = registry.prepare<Copy>(ctx, plan_args, {true});
  require(!plan.workspace_size_in_bytes() && !plan.capture_safe() &&
              plan.provider_id() == std::string("pilot.metax.copy.0:") + Copy::hash,
          "unexpected MetaX Copy plan");
  // Alternate between fully aligned, offset and misaligned views on the
  // same plan. Misalignment at either end must select scalar storage.
  for (std::size_t step = 0; step < 4; ++step) {
    const std::size_t src = step == 1 ? 1 : step * 4;
    const std::size_t dst = step == 2 ? 5 : 4;
    std::vector<Bits> expected(rows * dst_pitch + 32, 0x5555);
    Storage output(expected);
    const auto &active = step % 2 ? ctx : other;
    const auto stream = static_cast<mcStream_t>(active.stream);
    const Copy::Args args{view(input.data() + src, pitch), view(output.data() + dst, dst_pitch)};
    if (width == 131076) {
      // Seed a launch error before both vector and scalar rebindings.
      // A failed submission must not copy any part of the output.
      check(mcGetLastError());
      empty_kernel<<<1, 0, 0, stream>>>();
      require(mcPeekAtLastError() != mcSuccess, "expected invalid block size");
      bool rejected = false;
      try {
        plan.call(active, args);
      } catch (const std::runtime_error &) {
        rejected = true;
      }
      require(rejected, "split copy ignored a pending launch error");
      check(mcGetLastError());
      check(mcStreamSynchronize(stream));
      output.verify(expected);
    }
    plan.call(active, args);
    check(mcStreamSynchronize(stream));
    for (std::size_t row = 0; row < rows; ++row)
      std::copy_n(source.data() + row * pitch + src, width, expected.data() + row * dst_pitch + dst);
    output.verify(expected);
  }
  input.verify(source);
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 2, "pass the MACA device index");
  Device device(Device::Type::kMetax, std::stoi(argv[1]));
  infini::rt::set_runtime_device_type(device.type());
  check(mcSetDevice(device.index()));
  Stream first, second;
  Context ctx(device), other(device);
  ctx.stream = first.value;
  other.stream = second.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();

  for (std::size_t width : {6, 16, 640, 30720, 131068, 131071, 131072, 131073, 131076, 262144})
    split(registry, ctx, other, 8, 262180, width);
  for (std::size_t pitch : {262179, 262180, 262182, 262184})
    split(registry, ctx, other, 8, pitch, 262144);
  for (std::size_t rows : {7, 9})
    split(registry, ctx, other, rows, 262180, 262144);
  split(registry, ctx, other, 8, 262180, 262144, 4);
  std::cout << "METAX_COPY_PASS\n";
}
