#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <cstdlib>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Gemm = contracts::Gemm;
constexpr std::size_t heads = 16, width = 72, guard = 64;
constexpr auto fp32 = DataType::kFloat32;
constexpr float sentinel = -12345.5f;

// Every row selects exactly one K lane. Use distinct integers representable
// in FP32, including low bits that would be lost under a TF32 conversion.
std::size_t lane(std::size_t h, std::size_t row, std::size_t length, unsigned seed) {
  return row + 1 == length ? length - 1 : (row * 17 + h * 13 + seed) % length;
}

void run(Device device, std::size_t length, bool transpose, int padding, float alpha) {
  const auto pitch = static_cast<Tensor::Stride>(heads * width + padding);
  const auto n = static_cast<Tensor::Stride>(length);
  const auto elements = heads * length * width;
  const auto matrix = heads * length * length;
  Buffer a((matrix + 2 * guard) * sizeof(float));
  Buffer b((pitch * length + 2 * guard) * sizeof(float));
  Buffer y((elements + 2 * guard) * sizeof(float));

  const auto left = [&](std::size_t offset) {
    return Tensor(static_cast<float *>(a.data) + offset, {heads, length, length}, fp32, device,
                  {n * n, transpose ? 1 : n, transpose ? n : 1});
  };
  const auto right = [&](std::size_t offset) {
    return Tensor(static_cast<float *>(b.data) + offset, {heads, length, width}, fp32, device,
                  {width, pitch, 1});
  };
  const auto output = [&](std::size_t offset) {
    return Tensor(static_cast<float *>(y.data) + offset, {heads, length, width}, fp32, device);
  };
  Queue first, second;
  Context context(device);
  context.stream = first.value;
  Gemm::Attrs attrs{};
  attrs.full_fp32 = true;
  attrs.alpha = alpha;
  auto plan = sdk::global_registry().prepare<Gemm>(
      context, {left(guard), right(guard), output(guard)}, attrs);
  require(plan.provider_id() == std::string("pilot.cambricon.gemm.0:") + Gemm::hash,
          "expected CNNL Gemm");
  const bool target = length == 4096 && !padding && alpha == 1.f;
  const auto bytes = plan.workspace_size_in_bytes();
  if (target)
    require(bytes >= elements * sizeof(float), "missing transposed product storage");

  Buffer workspace(bytes);
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = bytes;
  for (unsigned seed = 0; seed < (target ? 2u : 1u); ++seed) {
    context.stream = seed ? second.value : first.value;
    const std::size_t offset = guard + seed;
    auto x = left(offset), w = right(offset), z = output(offset);
    Gemm::Args args{x, w, z};
    auto changed = attrs;
    changed.alpha = alpha * 2;
    require(!plan.run_if_supported(context, args, changed), "accepted changed alpha");
    Tensor dense(w.data(), {heads, length, width}, fp32, device);
    require(!plan.run_if_supported(context, {x, dense, z}, attrs), "accepted packed B");
    if (bytes) {
      auto short_context = context;
      short_context.workspace_size_in_bytes = bytes - 1;
      require(!plan.run_if_supported(short_context, args, attrs), "accepted short workspace");
    }

    if (target && seed == 0) {
      auto aliased = context;
      aliased.workspace = z.data();
      bool rejected = false;
      try {
        plan.run(aliased, args, attrs);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "accepted workspace overlapping output");
    }

    std::vector<float> av(a.bytes / sizeof(float), sentinel);
    std::vector<float> bv(b.bytes / sizeof(float), sentinel);
    std::vector<float> expected(y.bytes / sizeof(float), sentinel);
    y.put(expected);
    std::fill_n(av.begin() + offset, matrix, 0.f);
    for (std::size_t h = 0; h < heads; ++h) {
      for (std::size_t row = 0; row < length; ++row) {
        const auto k = lane(h, row, length, seed);
        av[offset + h * length * length + (transpose ? k * length + row : row * length + k)] = 1;
        for (std::size_t col = 0; col < width; ++col) {
          bv[offset + row * pitch + h * width + col] =
              static_cast<float>(1 + (row * heads + h) * width + col + seed);
          expected[offset + (h * length + row) * width + col] =
              alpha * static_cast<float>(1 + (k * heads + h) * width + col + seed);
        }
      }
    }
    a.put(av);
    b.put(bv);
    plan.run(context, args, attrs);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(context.stream)));
    require(y.get<float>() == expected, "wrong FP32 product or overwritten guard");
    require(a.get<float>() == av && b.get<float>() == bv, "inputs modified");
    std::cout << plan.provider_id() << " length=" << length << " transpose=" << transpose
              << " pitch=" << pitch << " alpha=" << alpha << " offset=" << offset
              << " workspace=" << bytes << " exact=" << elements << std::endl;
  }
}
} // namespace

int main() try {
  require(setenv("INFINIOPS_CAMBRICON_VISION_PV", "1", 1) == 0, "set PV mode");
  use_isolated_card();
  const Device device(Device::Type::kCambricon, 0);
  for (const bool transpose : {false, true})
    run(device, 4096, transpose, 0, 1.f);
  run(device, 4095, false, 0, 1.f);
  run(device, 4097, true, 0, 1.f);
  run(device, 4096, false, 8, 1.f);
  run(device, 4096, true, 0, -0.5f);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
