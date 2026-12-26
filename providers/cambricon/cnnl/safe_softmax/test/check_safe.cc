#include "device.h"
#include <infini/ops/contracts/safe_softmax.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <unistd.h>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::SafeSoftmax;
constexpr auto fp = DataType::kFloat32;
const Device dev(Device::Type::kCambricon, 0);

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (int i = 0; i < 16; ++i)
    std::snprintf(uuid + i * 2, 3, "%02x", static_cast<unsigned char>(prop.uuid.uuid[i]));
  const char *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "UUID mismatch");
  std::cout << "pid=" << getpid() << " visible=1 PCI=" << std::getenv("INFINIOPS_TEST_CAMBRICON_PCI")
            << " UUID=" << uuid << std::endl;
}

void qualify(Context ctx) {
  const auto &reg = sdk::global_registry();
  Buffer input(128), output(128);
  Tensor x(input.data, {3, 2}, fp, dev), y(output.data, {3, 2}, fp, dev);
  Tensor shifted(static_cast<float *>(input.data) + 1, {3, 2}, fp, dev);
  Tensor gap(input.data, {3, 2}, fp, dev, {3, 1});
  Tensor gap_y(output.data, {3, 2}, fp, dev, {4, 1});
  Tensor wide(nullptr, {2, 8193}, fp, dev), wide_y(nullptr, {2, 8193}, fp, dev);
  Tensor empty(input.data, {0, 2}, fp, dev), empty_y(output.data, {0, 2}, fp, dev);
  Context missing(dev);
  require(reg.has_default(Op::key, dev.type()) && reg.can_prepare<Op>(ctx, {x, y}, {-1}),
          "missing SafeSoftmax");
  require(!reg.can_prepare<Op>(missing, {x, y}, {-1}) &&
          !reg.can_prepare<Op>(ctx, {x, y}, {0}) && !reg.can_prepare<Op>(ctx, {x, y}, {2}) &&
          !reg.can_prepare<Op>(ctx, {gap, y}, {-1}) && !reg.can_prepare<Op>(ctx, {x, gap_y}, {-1}) &&
          !reg.can_prepare<Op>(ctx, {wide, wide_y}, {-1}) &&
          !Op::validate(ctx, {x, x}, {}, true) && !Op::validate(ctx, {x, shifted}, {}, true),
          "unexpected qualification");
  std::vector<float> data(32, 7.f);
  output.put(data);
  auto noop = reg.prepare<Op>(ctx, {empty, empty_y}, {});
  noop.run(ctx, {empty, empty_y});
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  require(output.get<float>() == data, "empty write");
  data = {3.f, 3.f, -INFINITY, -INFINITY, -INFINITY, -5.f};
  data.resize(32);
  input.put(data);
  auto plan = reg.prepare<Op>(ctx, {x, y}, {1});
  plan.run(ctx, {x, y});
  check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
  auto z = output.get<float>();
  z.resize(6);
  require(z == std::vector<float>({.5f, .5f, 0.f, 0.f, 0.f, 1.f}), "shared positive");
  bool rejected = false;
  try {
    plan.run(missing, {x, y});
  } catch (const std::invalid_argument &) {
    rejected = true;
  }
  require(rejected, "missing queue rebind");
  std::cout << plan.provider_id() << " queue=" << ctx.stream << " shared=pass" << std::endl;
}

void exercise(std::size_t width, Queue &first, Queue &second) {
  constexpr std::size_t rows = 129;
  constexpr float guard = -1337.f;
  const auto count = rows * width;
  Buffer a((count + 3) * 4), b(a.bytes), c(a.bytes), d(a.bytes);
  auto tensor = [&](Buffer &buf, int offset) {
    return Tensor(static_cast<float *>(buf.data) + offset, {rows, width}, fp, dev);
  };
  Context ctx(dev);
  ctx.stream = first.value;
  auto plan = sdk::global_registry().prepare<Op>(ctx, {tensor(a, 1), tensor(b, 1)}, {-1});
  require(plan.provider_id() == std::string("cambricon.cnnl.safe_softmax:") + Op::hash &&
          !plan.capture_safe() && !plan.workspace_size_in_bytes(), "plan properties");
  std::vector<float> x(count + 3, guard), poison(count + 3, guard);
  for (int pass = 0; pass < 3; ++pass) {
    auto &input = pass == 1 ? c : a;
    auto &output = pass == 1 ? d : b;
    auto queue = pass == 1 ? second.value : first.value;
    ctx.stream = queue;
    const int offset = pass == 1 ? 2 : 1;
    x = poison;
    for (std::size_t r = 0; r < rows; ++r) {
      auto *row = x.data() + offset + r * width;
      const auto mode = pass == 2 ? 0 : (r + pass) % 9;
      std::fill_n(row, width, -INFINITY);
      if (mode == 1) row[width - 1] = std::numeric_limits<float>::quiet_NaN();
      if (mode == 2) row[width / 2] = INFINITY;
      if (mode == 3) row[width - 1] = -std::numeric_limits<float>::max();
      if (mode == 4) row[0] = -0.f;
      if (mode == 5) row[width / 2] = std::numeric_limits<float>::denorm_min();
      if (mode >= 6)
        for (std::size_t j = 0; j < width; ++j)
          row[j] = float(int((j * 79 + r) % 101) - 50) / 8.f;
      if (mode == 7) row[width - 1] = NAN;
      if (mode == 8) row[0] = INFINITY;
    }
    input.put(x);
    output.put(poison);
    plan.run(ctx, {tensor(input, offset), tensor(output, offset)});
    check(cnrtQueueSync(queue));
    require(!std::memcmp(input.get<float>().data(), x.data(), a.bytes), "input write");
    auto y = output.get<float>();
    for (std::size_t j = 0; j < y.size(); ++j)
      if (j < std::size_t(offset) || j >= count + offset) require(y[j] == guard, "guard");
    for (std::size_t r = 0; r < rows; ++r) {
      const float *row = x.data() + offset + r * width;
      const float *out = y.data() + offset + r * width;
      bool invalid = false;
      double peak = -INFINITY, sum = 0;
      for (std::size_t j = 0; j < width; ++j) {
        invalid |= std::isnan(row[j]) || row[j] == INFINITY;
        peak = std::max(peak, double(row[j]));
      }
      if (!invalid && std::isfinite(peak))
        for (std::size_t j = 0; j < width; ++j) sum += std::exp(row[j] - peak);
      for (std::size_t j = 0; j < width; ++j) {
        if (invalid) require(std::isnan(out[j]), "invalid row");
        else if (row[j] == -INFINITY) require(out[j] == 0 && !std::signbit(out[j]), "masked zero");
        else require(std::abs(out[j] - std::exp(row[j] - peak) / sum) <= 1.e-6, "probability");
      }
    }
    std::cout << "checked width=" << width << " pass=" << pass << " queue=" << queue << std::endl;
  }
}
} // namespace

int main() try {
  identify();
  Queue a, b;
  Context ctx(dev);
  ctx.stream = a.value;
  qualify(ctx);
  for (int w : {1, 2, 3, 63, 64, 65, 314, 512, 1025, 4096, 4097, 8192}) exercise(w, a, b);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
