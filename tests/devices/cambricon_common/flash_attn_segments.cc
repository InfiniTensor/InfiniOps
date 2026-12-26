// Standalone next consumer for common/aten/operators on Cambricon.
// Zero Q/K make the exact LSE log(visible count). Each V lane marks one
// key, so equal counts alone cannot pass a wrong mask at the sampled keys.
#include "device.h"
#include <infini/ops/contracts/flash_attn_segments.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using Op = contracts::FlashAttnSegments;
using Word = std::uint16_t;
constexpr std::size_t heads = 4, kv = 2, width = 64;
constexpr Word poison = 0x7fc5;

Word bf16(float value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

void exercise(Device device, std::vector<int> lengths, int window) {
  std::vector<int> labels;
  for (std::size_t i = 0; i < lengths.size(); ++i)
    labels.insert(labels.end(), lengths[i], int(i));
  const auto n = labels.size();
  const auto qwords = n * heads * width, kwords = n * kv * width;
  std::vector<int> prefix{0, int(n)};
  Buffer zeros((qwords + 2) * sizeof(Word)), values((kwords + 2) * sizeof(Word));
  Buffer segments((n + 2) * sizeof(int)), cu(2 * sizeof(int));
  Buffer output(zeros.bytes), saved((n * heads + 2) * sizeof(float));
  Queue first, second;
  Context ctx(device);
  ctx.stream = first.value;
  auto args = [&](int offset, bool alias = false) -> Op::Args {
    auto matrix = [&](Buffer &b, std::size_t h) {
      return Tensor(static_cast<Word *>(b.data) + offset, {n, h, width}, DataType::kBFloat16, device);
    };
    Tensor offsets(cu.data, {2}, DataType::kInt32, device);
    return {matrix(zeros, heads), matrix(zeros, kv), matrix(values, kv), offsets, offsets,
            Tensor(static_cast<int *>(segments.data) + offset, {n}, DataType::kInt32, device),
            matrix(alias ? zeros : output, heads),
            Tensor(static_cast<float *>(saved.data) + offset, {heads, n}, DataType::kFloat32, device)};
  };
  Op::Attrs attrs{0.125, window};
  auto plan = sdk::global_registry().prepare<Op>(ctx, args(0), attrs);
  require(plan.provider_id() == std::string("aten.") + Op::key, "wrong provider");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  cu.put(prefix);
  for (int offset : {0, 1}) {
    ctx.stream = offset ? second.value : first.value;
    auto live = args(offset);
    auto alias = args(offset, true);
    require(!plan.run_if_supported(ctx, alias, attrs), "accepted write over Q");
    auto invalid = attrs;
    invalid.scale = std::numeric_limits<double>::infinity();
    require(!sdk::global_registry().can_prepare<Op>(ctx, live, invalid), "accepted infinite scale");

    // Rebind the plan to different addresses and a non-contiguous image ID.
    // Ungrouped tokens must not gain visibility of other -1 tokens.
    if (offset) {
      labels[1] = labels[n - 2] = -1;
      labels[0] = labels[n - 1] = std::numeric_limits<int>::max();
    }
    std::vector<int> ids(n + 2, -1);
    std::copy(labels.begin(), labels.end(), ids.begin() + offset);
    std::vector<Word> q(qwords + 2, 0), v(kwords + 2, 0), expected(qwords + 2, poison);
    std::vector<float> lse(n * heads + 2, -7.f);
    auto marker = [&](std::size_t d) { return d * (n - 1) / (width - 1); };
    for (std::size_t h = 0; h < kv; ++h)
      for (std::size_t d = 0; d < width; ++d)
        v[offset + (marker(d) * kv + h) * width + d] = bf16(h ? -1.f : 1.f);
    zeros.put(q);
    values.put(v);
    segments.put(ids);
    output.put(expected);
    saved.put(lse);
    plan.call(ctx, live);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(zeros.get<Word>() == q && values.get<Word>() == v &&
            segments.get<int>() == ids && cu.get<int>() == prefix, "input modified");
    auto actual = saved.get<float>();
    for (std::size_t i = 0; i < n; ++i) {
      auto visible = [&](std::size_t j) {
        return (j <= i && (window < 0 || i - j < std::size_t(window))) ||
               (labels[i] >= 0 && labels[j] == labels[i]);
      };
      int count = 0;
      for (std::size_t j = 0; j < n; ++j) count += visible(j);
      for (std::size_t h = 0; h < heads; ++h) {
        auto pos = offset + h * n + i;
        require(std::abs(actual[pos] - std::log(float(count))) < 2e-6f, "wrong LSE");
        lse[pos] = actual[pos];
        for (std::size_t d = 0; d < width; ++d) {
          float value = h / (heads / kv) ? -1.f : 1.f;
          expected[offset + (i * heads + h) * width + d] = visible(marker(d)) ? bf16(value / count) : 0;
        }
      }
    }
    require(lse == actual && output.get<Word>() == expected, "output or guard mismatch");
    std::cout << "PASS " << plan.provider_id() << " T=" << n << " window=" << window
              << " offset=" << offset << std::endl;
  }
}
} // namespace

int main() {
  use_isolated_card();
  Device device(Device::Type::kCambricon, 0);
  exercise(device, {576}, -1);
  exercise(device, {576, 576}, -1);
  exercise(device, {576, 317}, 17);
  exercise(device, {576, 576, 576, 576}, -1);
  exercise(device, {576, 313, 575, 1}, 1);
}
