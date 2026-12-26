#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Gemm = contracts::Gemm;
constexpr std::size_t heads = 16, width = 72, pitch = heads * width, guard = 64;
constexpr auto fp32 = DataType::kFloat32;
constexpr float fence = -98765.5f;

void run(Device device, std::size_t length, float alpha) {
  const std::size_t plane = length * length;
  Buffer dy((length * pitch + 2 * guard) * sizeof(float));
  Buffer v(dy.bytes);
  Buffer dp((heads * plane + 2 * guard) * sizeof(float));
  const auto bind = [&](std::size_t offset) -> Gemm::Args {
    return {Tensor(static_cast<float *>(dy.data) + offset, {heads, length, width}, fp32,
                   device, {width, pitch, 1}),
            Tensor(static_cast<float *>(v.data) + offset, {heads, width, length}, fp32,
                   device, {width, 1, pitch}),
            Tensor(static_cast<float *>(dp.data) + offset, {heads, length, length}, fp32, device)};
  };

  Queue first, second;
  Context context(device);
  context.stream = first.value;
  Gemm::Attrs attrs{};
  attrs.alpha = alpha;
  attrs.full_fp32 = true;
  auto &registry = sdk::global_registry();
  // The optional PV staging buffer belongs to the opposite contraction.
  require(setenv("INFINIOPS_CAMBRICON_VISION_PV", "0", 1) == 0, "disable PV");
  const auto bytes = registry.prepare<Gemm>(context, bind(guard), attrs).workspace_size_in_bytes();
  require(setenv("INFINIOPS_CAMBRICON_VISION_PV", "1", 1) == 0, "enable PV");
  auto plan = registry.prepare<Gemm>(context, bind(guard), attrs);
  require(plan.provider_id() == std::string("pilot.cambricon.gemm.0:") + Gemm::hash,
          "expected CNNL Gemm");
  require(plan.workspace_size_in_bytes() == bytes, "PV flag changed dP workspace");
  Buffer workspace(bytes);
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = bytes;
  for (std::size_t pass = 0; pass < 2; ++pass) {
    const auto offset = guard + pass;
    context.stream = pass ? second.value : first.value;
    auto args = bind(offset);
    auto changed = attrs;
    changed.alpha = -alpha;
    require(!plan.run_if_supported(context, args, changed), "accepted changed alpha");
    Tensor dense(args.b.data(), {heads, width, length}, fp32, device);
    require(!plan.run_if_supported(context, {args.a, dense, args.y}, attrs),
            "accepted changed V strides");
    Tensor partial(static_cast<float *>(args.y.data()) + 1, {heads, length, width}, fp32,
                   device, {width, pitch, 1});
    require(!plan.run_if_supported(context, {partial, args.b, args.y}, attrs),
            "accepted output partially overlapping dY");
    Tensor overlap(args.y.data(), {heads, width, length}, fp32, device, {width, 1, pitch});
    require(!plan.run_if_supported(context, {args.a, overlap, args.y}, attrs),
            "accepted output overlapping V");

    // One-hot dY selects a different lane per row, including the last lane.
    // Values encode token, head and lane exactly, retaining FP32 low bits.
    std::vector<float> a(dy.bytes / sizeof(float), fence), b(a.size(), fence);
    const auto lane = [=](std::size_t i, std::size_t h) {
      return i + 1 == length ? width - 1 : (17 * i + 13 * h + pass) % width;
    };
    for (std::size_t i = 0; i < length; ++i) {
      for (std::size_t h = 0; h < heads; ++h) {
        const auto base = offset + i * pitch + h * width;
        for (std::size_t k = 0; k < width; ++k) {
          a[base + k] = k == lane(i, h) ? 1.f : 0.f;
          b[base + k] = static_cast<float>(base + k);
        }
        if (pass && i == 0)
          a[base] = std::numeric_limits<float>::quiet_NaN();
        if (pass && i == 1)
          a[base] = std::numeric_limits<float>::infinity();
      }
    }
    dy.put(a);
    v.put(b);
    // Check a head at a time to bound host memory for the 1 GiB output.
    auto *out = static_cast<float *>(dp.data);
    std::vector<float> block(plane, fence);
    for (std::size_t pos = 0; pos < dp.bytes / sizeof(float);) {
      const auto count = std::min(plane, dp.bytes / sizeof(float) - pos);
      check(cnrtMemcpy(out + pos, block.data(), count * sizeof(float), cnrtMemcpyHostToDev));
      pos += count;
    }
    plan.run(context, args, attrs);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(context.stream)));
    require(std::memcmp(dy.get<float>().data(), a.data(), dy.bytes) == 0 &&
                v.get<float>() == b, "modified dP inputs");
    for (std::size_t h = 0; h < heads; ++h) {
      check(cnrtMemcpy(block.data(), out + offset + h * plane, plane * sizeof(float),
                       cnrtMemcpyDevToHost));
      for (std::size_t i = 0; i < length; ++i) {
        const auto base = offset + h * width + lane(i, h);
        for (std::size_t j = 0; j < length; ++j) {
          const auto actual = block[i * length + j];
          if (pass && i == 0)
            require(std::isnan(actual), "NaN row lost");
          else if (pass && i == 1)
            require(actual == alpha * std::numeric_limits<float>::infinity(), "wrong infinity");
          else
            require(actual == alpha * b[base + j * pitch], "wrong dY times transposed V");
        }
      }
    }
    const auto check_guard = [&](std::size_t pos, std::size_t count) {
      check(cnrtMemcpy(block.data(), out + pos, count * sizeof(float), cnrtMemcpyDevToHost));
      for (std::size_t i = 0; i < count; ++i)
        require(block[i] == fence, "dP guard overwritten");
    };
    check_guard(0, offset);
    check_guard(offset + heads * plane, 2 * guard - offset);
    std::cout << plan.provider_id() << " dP length=" << length << " offset=" << offset
              << " workspace=" << bytes << " checked=" << heads * plane << std::endl;
  }
}
} // namespace

int main() try {
  use_isolated_card();
  const Device device(Device::Type::kCambricon, 0);
  run(device, 4096, 1.f);
  run(device, 257, -0.5f);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
