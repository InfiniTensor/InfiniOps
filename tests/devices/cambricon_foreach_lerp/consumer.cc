#include "device.h"
#include <infini/ops/contracts/foreach_lerp_scalar.h>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>

namespace {
using namespace cambricon_test;
using namespace infini::ops;
using F = contracts::ForeachLerpScalar;
using Word = std::uint32_t;

template<class T, class V> T bits(V v) {
  static_assert(sizeof(T) == sizeof(V));
  T out;
  std::memcpy(&out, &v, sizeof(v));
  return out;
}

float reference(float x, float y, float a) {
  // Separate the FP32 roundings even when the host compiler permits FMA.
  volatile float d = y - x;
  if (std::fabs(a) < .5f) {
    volatile float t = a * d;
    return x + t;
  }
  volatile float t = (1.f - a) * d;
  return y - t;
}

void check_rejections(const Context &ctx) {
  Buffer data(1024 * sizeof(Word));
  auto tensor = [&](std::size_t pos) {
    return Tensor(static_cast<Word *>(data.data) + pos, {64}, DataType::kFloat32, ctx.device);
  };
  const auto &registry = sdk::global_registry();
  const Policy policy{"cambricon_bang.cambricon.arithmetic.foreach_lerp_scalar.batched"};
  auto accepts = [&](const F::Args &args, double weight) {
    return bool(registry.can_prepare<F>(ctx, args, {weight}, policy));
  };
  F::Args args;
  for (int i = 0; i < 9; ++i) {
    args.self.push_back(tensor(i * 64));
    args.other.push_back(tensor(i * 64));
  }
  require(accepts(args, .1), "expected exact alias support");
  require(!accepts(args, std::numeric_limits<double>::max()), "FP32 overflow accepted");
  require(!accepts(args, std::numeric_limits<double>::quiet_NaN()), "NaN weight accepted");
  require(!accepts(args, std::numeric_limits<double>::infinity()), "infinite weight accepted");
  args.other.pop_back();
  args.other.push_back(tensor(513));
  require(!accepts(args, .1), "partial overlap accepted");
  args.other.pop_back();
  args.other.push_back(tensor(0));
  require(!accepts(args, .1), "cross-batch read dependency accepted");
  args.other.pop_back();
  args.other.push_back(tensor(640));
  args.self.pop_back();
  args.self.push_back(tensor(0));
  require(!accepts(args, .1), "cross-batch write dependency accepted");
  args.self.pop_back();
  args.self.push_back(tensor(512));
  args.other.pop_back();
  require(!accepts(args, .1), "unequal lengths accepted");
}

void exercise(Context ctx, cnrtQueue_t second, double alpha) {
  const std::vector<std::size_t> sizes{0, 1, 63, 64, 65, 255, 256, 257, 4095, 0,
                                       4096, 4097, 8191, 8192, 8193, 1048579,
                                       33, 0, 17, 128, 2097153, 0, 1572869};
  const auto total = std::accumulate(sizes.begin(), sizes.end(), sizes.size() * 5 + 9);
  Buffer x(total * sizeof(Word)), y(total * sizeof(Word));
  auto arguments = [&](std::size_t pos) {
    F::Args args;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      const Tensor::Shape shape{sizes[i]};
      args.self.emplace_back(static_cast<Word *>(x.data) + pos, shape, DataType::kFloat32, ctx.device);
      args.other.emplace_back(static_cast<Word *>(i % 5 == 2 ? x.data : y.data) + pos,
                              shape, DataType::kFloat32, ctx.device);
      pos += sizes[i] + 5;
    }
    return args;
  };
  const auto &registry = sdk::global_registry();
  const std::string id = "cambricon_bang.cambricon.arithmetic.foreach_lerp_scalar.batched";
  auto plan = registry.prepare<F>(ctx, arguments(1), {alpha}, Policy{id});
  require(plan.provider_id() == id
          && !plan.workspace_size_in_bytes(), "foreach lerp route");
  const Word edges[] = {0, 0x80000000, 1, 0x80000001, 0x007fffff, 0x00800000, 0x3f800001,
                        0xbf800001, 0x7f7fffff, 0xff7fffff, 0x7f800000, 0xff800000,
                        0x7fc01234, 0xffc00001, 0x7f800001, 0x3f7fffff};
  for (std::size_t start : {1, 4}) {
    if (start == 4) ctx.stream = second;
    std::vector<Word> a(total, 0xdeadbeef), b(total, 0x12345678), expected = a;
    std::size_t pos = start;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
      for (std::size_t j = 0; j < sizes[i]; ++j) {
        const auto k = pos + j;
        a[k] = j < 256 ? edges[j % 16] : Word(k * 2654435761u);
        b[k] = j < 256 ? edges[j / 16] : Word(k * 2246822519u);
        expected[k] = bits<Word>(reference(bits<float>(a[k]), bits<float>(i % 5 == 2 ? a[k] : b[k]),
                                           float(alpha)));
      }
      pos += sizes[i] + 5;
    }
    x.put(a);
    y.put(b);
    plan.run(ctx, arguments(start));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    require(y.get<Word>() == b, "modified other");
    auto result = x.get<Word>();
    auto nan = [](Word w) { return (w & 0x7fffffff) > 0x7f800000; };
    for (std::size_t k = 0; k < total; ++k) {
      if (result[k] == expected[k] || (nan(result[k]) && nan(expected[k]))) continue;
      std::cerr << "alpha " << alpha << " at " << k << std::hex << " x " << a[k] << " y " << b[k]
                << " got " << result[k] << " expected " << expected[k] << '\n';
      throw std::runtime_error("lerp result or guard mismatch");
    }
  }
}
} // namespace

int main() try {
  use_isolated_card();
  Queue first, second;
  Context ctx(Device(Device::Type::kCambricon, 0));
  ctx.stream = first.value;
  check_rejections(ctx);
  for (double alpha : {1. - .9, 0., -0., 1., .75, double(std::nextafter(.5f, 0.f)),
                       .5, -.5, -1.25, 2., double(std::numeric_limits<float>::max())})
    exercise(ctx, second.value, alpha);
  std::cout << "Cambricon foreach lerp PASS\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
