// Standalone next CNNL Gemm regression. Requires the FullFp32 build option.
#include "device.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <iostream>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Gemm = contracts::Gemm;
constexpr auto fp32 = DataType::kFloat32;
constexpr std::size_t heads = 16, depth = 72, guard = 64;
constexpr float sentinel = -12345.5f;

// One nonzero per row gives an exact FP32 oracle even in the final K lane.
// The key encodes head, token and lane with low bits sensitive to TF32.
std::size_t lane(std::size_t h, std::size_t row, std::size_t length, unsigned seed) {
  return row + 1 == length ? depth - 1 : (row * 17 + h * 13 + seed) % depth;
}

float key(std::size_t h, std::size_t token, std::size_t d, unsigned seed) {
  return static_cast<float>(1 + (token * heads + h) * depth + d + seed);
}

void exercise(Device device, std::size_t length, std::size_t padding, float alpha) {
  const auto pitch = static_cast<Tensor::Stride>(heads * depth + padding);
  const auto plane = length * length;
  const auto input_words = pitch * length + 2 * guard;
  Buffer q(input_words * sizeof(float)), k(q.bytes);
  Buffer scores((heads * plane + 2 * guard) * sizeof(float));
  auto *out = static_cast<float *>(scores.data);
  auto query = [&](float *p) {
    return Tensor(p, {heads, length, depth}, fp32, device, {depth, pitch, 1});
  };
  auto keys = [&](float *p) {
    return Tensor(p, {heads, depth, length}, fp32, device, {depth, 1, pitch});
  };
  auto args = [&](std::size_t offset) -> Gemm::Args {
    return {query(static_cast<float *>(q.data) + offset),
            keys(static_cast<float *>(k.data) + offset),
            Tensor(out + offset, {heads, length, length}, fp32, device)};
  };

  Queue first, second;
  Context context(device);
  context.stream = first.value;
  Gemm::Attrs attrs{};
  attrs.full_fp32 = true;
  attrs.alpha = alpha;
  auto plan = sdk::global_registry().prepare<Gemm>(context, args(guard), attrs);
  require(plan.provider_id() == std::string("pilot.cambricon.gemm.0:") + Gemm::hash,
          "expected CNNL Gemm");
  Buffer workspace(plan.workspace_size_in_bytes());
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = workspace.bytes;

  const bool target = length == 4096 && padding == 0 && alpha == 1.f;
  for (unsigned seed = 0; seed < (target ? 2u : 1u); ++seed) {
    const auto offset = guard + seed;
    context.stream = seed ? second.value : first.value;
    const auto live = args(offset);
    auto changed = attrs;
    changed.alpha = -alpha;
    require(!plan.run_if_supported(context, live, changed), "accepted changed alpha");
    Tensor dense(static_cast<float *>(k.data) + offset, {heads, depth, length}, fp32, device);
    require(!plan.run_if_supported(context, {live.a, dense, live.y}, attrs),
            "accepted changed key strides");
    require(!plan.run_if_supported(context, {query(out + offset), live.b, live.y}, attrs),
            "accepted query overlapping scores");
    require(!plan.run_if_supported(context, {live.a, keys(out + offset - 1), live.y}, attrs),
            "accepted keys partially overlapping scores");

    std::vector<float> a(input_words, sentinel), b(input_words, sentinel);
    for (std::size_t i = 0; i < length; ++i) {
      for (std::size_t h = 0; h < heads; ++h) {
        const auto base = offset + i * pitch + h * depth;
        std::fill_n(a.data() + base, depth, 0.f);
        a[base + lane(h, i, length, seed)] = i % 2 ? 1.f : -1.f;
        for (std::size_t d = 0; d < depth; ++d)
          b[base + d] = key(h, i, d, seed);
      }
    }
    q.put(a);
    k.put(b);
    // Stream one head at a time to avoid a second GiB of host memory.
    std::vector<float> page(plane, sentinel);
    const auto words = scores.bytes / sizeof(float);
    for (std::size_t i = 0; i < words; i += plane)
      check(cnrtMemcpy(out + i, page.data(), std::min(plane, words - i) * sizeof(float),
                       cnrtMemcpyHostToDev));
    plan.run(context, live, attrs);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(context.stream)));
    require(q.get<float>() == a && k.get<float>() == b, "Gemm modified inputs");
    const auto check_guard = [&](std::size_t start, std::size_t count) {
      check(cnrtMemcpy(page.data(), out + start, count * sizeof(float), cnrtMemcpyDevToHost));
      for (std::size_t i = 0; i < count; ++i)
        require(page[i] == sentinel, "Gemm wrote outside scores");
    };
    check_guard(0, offset);
    check_guard(offset + heads * plane, 2 * guard - offset);
    for (std::size_t h = 0; h < heads; ++h) {
      check(cnrtMemcpy(page.data(), out + offset + h * plane, plane * sizeof(float),
                       cnrtMemcpyDevToHost));
      for (std::size_t i = 0; i < length; ++i) {
        const auto d = lane(h, i, length, seed);
        const float scale = i % 2 ? alpha : -alpha;
        for (std::size_t j = 0; j < length; ++j)
          require(page[i * length + j] == scale * key(h, j, d, seed), "wrong FP32 score");
      }
    }
    std::cout << plan.provider_id() << " length=" << length << " pitch=" << pitch
              << " alpha=" << alpha << " offset=" << offset << " exact=" << heads * plane
              << std::endl;
  }
}
} // namespace

int main() try {
  use_isolated_card();
  const Device device(Device::Type::kCambricon, 0);
  exercise(device, 4096, 0, 1.f);
  exercise(device, 4095, 0, 1.f);
  exercise(device, 4097, 0, 1.f);
  exercise(device, 4096, 8, 1.f);
  exercise(device, 4096, 0, -0.5f);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
