#include "device.h"
#include <infini/ops/contracts/rms_norm_with_stats.h>
#include <cnnl.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>

#ifdef RMS_TRACE
void expect_forward(cnrtQueue_t, const void *, const void *, void *, void *, void *);
void verify_calls(unsigned, unsigned);
#endif

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::RmsNormWithStats;
using B = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
const Device device(Device::Type::kCambricon, 0);
const Policy selected{"cambricon.cnnl.rms_norm_with_stats"};

B round_bf(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return B((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

float widen(B b) {
  std::uint32_t u = std::uint32_t(b) << 16;
  float x;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (unsigned i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  auto expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "MLU UUID mismatch");
  std::cout << "logical0=" << prop.name << " uuid=" << uuid << std::endl;
}

unsigned calls, staged;
void exercise(std::size_t rows, std::size_t cols, int mode, float eps,
              std::istream *fixture = nullptr, bool reject = false) {
  const auto &reg = sdk::global_registry();
  const auto n = rows * cols;
  const Op::Attrs v{eps, mode};
  Queue queues[2];
  Context ctx(device);
  ctx.stream = queues[0].value;
  Buffer x(2 * (n + 8)), w(2 * (cols + 8)), y(x.bytes), r(4 * (rows + 8));
  auto matrix = [&](Buffer &buffer, int offset) {
    return Tensor(static_cast<B *>(buffer.data) + offset, {rows, cols}, bf, device);
  };
  auto args = [&](int k) {
    return Op::Args{matrix(x, k), Tensor(static_cast<B *>(w.data) + k, {cols}, bf, device),
                    matrix(y, k), Tensor(static_cast<float *>(r.data) + k, {rows}, DataType::kFloat32, device)};
  };
  auto a = args(0);
  std::vector<B> hx(n + 8, 0x51aa), hw(cols + 8, 0x51aa), hy(n + 8, 0x51aa);
  std::vector<float> hr(rows + 8, -71.f);
  if (fixture) {
    auto read_bf = [&] {
      float f;
      require(bool(*fixture >> f), "fixture input");
      return round_bf(f);
    };
    for (std::size_t i = 0; i < n; ++i) hx[i] = read_bf();
    for (std::size_t j = 0; j < cols; ++j) hw[j] = read_bf();
  }
  if (reject) {
    require(!reg.can_prepare<Op>(ctx, a, v, selected), "bad fixture accepted");
    return;
  }
  auto plan = reg.prepare<Op>(ctx, a, v, selected);
  require(plan.provider_id() == selected.provider_id && !plan.capture_safe(), "wrong provider");
  Buffer space(plan.workspace_size_in_bytes());
  ctx.workspace = space.data;
  ctx.workspace_size_in_bytes = space.bytes;
  require(!reg.can_prepare<Op>(ctx, a, {eps, 2}, selected) &&
          !reg.can_prepare<Op>(ctx, a, {INFINITY, mode}, selected) &&
          !reg.can_prepare<Op>(ctx, a, {NAN, mode}, selected) &&
          !reg.can_prepare<Op>(ctx, a, {-eps, mode}, selected) &&
          !reg.can_prepare<Op>(ctx, a, {0.f, mode}, selected), "bad attributes");
  Tensor flat(x.data, {n}, bf, device);
  Tensor bad_stats(r.data, {rows}, bf, device);
  Tensor wide_weight(w.data, {cols + 1}, bf, device);
  require(!reg.can_prepare<Op>(ctx, {flat, a.w, a.y, a.r}, v, selected) &&
          !reg.can_prepare<Op>(ctx, {a.x, a.w, a.y, bad_stats}, v, selected) &&
          !reg.can_prepare<Op>(ctx, {a.x, wide_weight, a.y, a.r}, v, selected),
          "invalid metadata accepted");
  if (cols > 1) {
    Tensor gap(w.data, {cols}, bf, device, {2});
    require(!reg.can_prepare<Op>(ctx, {a.x, gap, a.y, a.r}, v, selected), "strided weight");
  }
  if (rows > 1) {
    Tensor strided(r.data, {rows}, DataType::kFloat32, device, {2});
    require(!reg.can_prepare<Op>(ctx, {a.x, a.w, a.y, strided}, v, selected), "strided stats");
    Tensor gap(x.data, {rows, cols}, bf, device, {std::ptrdiff_t(cols + 1), 1});
    Tensor padded(y.data, {rows, cols}, bf, device, {std::ptrdiff_t(cols + 1), 1});
    require(!reg.can_prepare<Op>(ctx, {gap, a.w, a.y, a.r}, v, selected) &&
            !reg.can_prepare<Op>(ctx, {a.x, a.w, padded, a.r}, v, selected), "row pitch accepted");
  }
  Tensor weight_in_y(y.data, {cols}, bf, device);
  require(!plan.run_if_supported(ctx, {a.x, weight_in_y, a.y, a.r}, v) &&
          !plan.run_if_supported(ctx, {a.x, a.w, a.x, a.r}, v) &&
          (n == 1 || !plan.run_if_supported(ctx, {a.x, a.w, matrix(x, 1), a.r}, v)) &&
          !plan.run_if_supported(ctx, {a.x, a.w, a.y,
              Tensor(y.data, {rows}, DataType::kFloat32, device)}, v), "alias accepted");
  ctx.stream = nullptr;
  require(!plan.run_if_supported(ctx, a, v) && !reg.can_prepare<Op>(ctx, a, v, selected),
          "missing queue accepted");
  ctx.stream = queues[0].value;
  if (space.bytes) {
    --ctx.workspace_size_in_bytes;
    require(!plan.run_if_supported(ctx, a, v), "short scratch");
    ++ctx.workspace_size_in_bytes;
    for (void *bad : {x.data, w.data, y.data, r.data,
                      static_cast<void *>(static_cast<char *>(space.data) + 1)}) {
      ctx.workspace = bad;
      bool refused = false;
      try {
        plan.run(ctx, a);
      } catch (const std::invalid_argument &) {
        refused = true;
      }
      require(refused, "invalid workspace accepted");
    }
    ctx.workspace = space.data;
  }
  std::mt19937 gen(1729);
  std::normal_distribution<float> dist;
  for (int k = 0; k < (fixture ? 1 : 2); ++k) {
    ctx.stream = queues[k].value;
    if (!fixture) {
      for (std::size_t i = 0; i < n; ++i) hx[k + i] = round_bf(dist(gen));
      for (std::size_t j = 0; j < cols; ++j) hw[k + j] = round_bf(dist(gen));
      if (k) {
        for (std::size_t j = 0; j < cols; ++j) hx[k + j] = j % 2 ? 0x8000 : 0;
        if (rows > 2) hx[k + cols] = 0x7fc1;
        if (rows > 3) hx[k + 2 * cols] = 0x7f80;
        if (rows > 4) hx[k + 3 * cols] = 0xff80;
      }
    }
    x.put(hx);
    w.put(hw);
    y.put(hy);
    r.put(hr);
    auto live = args(k);
#ifdef RMS_TRACE
    expect_forward(queues[k].value, live.x.data(), live.w.data(), const_cast<void *>(live.y.data()),
                   const_cast<void *>(live.r.data()), mode ? nullptr : space.data);
#endif
    plan.run(ctx, live);
    check(cnrtQueueSync(queues[k].value));
    ++calls;
    staged += !mode;
    require(x.get<B>() == hx && w.get<B>() == hw, "input changed");
    auto out = y.get<B>();
    auto stats = r.get<float>();
    for (std::size_t i = 0; i < 8; ++i) {
      auto j = i < std::size_t(k) ? i : n + i;
      auto t = i < std::size_t(k) ? i : rows + i;
      require(out[j] == hy[j] && stats[t] == hr[t], "output guards");
    }
    if (fixture) {
      for (int stat = 0; stat <= 1; ++stat) {
        double atol, expected;
        require(bool(*fixture >> atol), "fixture tolerance");
        for (std::size_t i = 0; i < (stat ? rows : n); ++i) {
          require(bool(*fixture >> expected), "fixture reference");
          require(std::abs((stat ? stats[i] : widen(out[i])) - expected) <= atol, "suite mismatch");
        }
      }
    }
    for (std::size_t row = 0; row < rows; ++row) {
      double squares = 0;
      for (std::size_t j = 0; j < cols; ++j) {
        auto i = k + row * cols + j;
        float f = widen(hx[i]), g = widen(hw[k + j]);
        squares += double(f) * f;
        float u = f * stats[k + row];
        float value = mode ? u * (1.f + g) : widen(round_bf(u)) * g;
        require(std::isnan(value) ? std::isnan(widen(out[i])) : round_bf(value) == out[i],
                "affine order or rounding mismatch");
      }
      auto ref = 1. / std::sqrt(squares / cols + eps);
      require(std::isnan(ref) ? std::isnan(stats[k + row]) :
              std::abs(stats[k + row] - ref) <= 2.e-6 * ref, "inverse RMS mismatch");
    }
  }
  std::cout << "PASS " << rows << 'x' << cols << " mode=" << mode
            << " workspace=" << space.bytes << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  identify();
  require(argc == 2, "pass fixtures");
  std::ifstream input(argv[1]);
  unsigned count;
  require(bool(input >> count) && count >= 3, "missing fixtures");
  while (count--) {
    std::string name;
    int rows, cols, mode;
    float eps;
    bool reject;
    require(bool(input >> name >> rows >> cols >> mode >> eps >> reject), "fixture metadata");
    std::cout << name << std::endl;
    exercise(rows, cols, mode, eps, &input, reject);
  }
  for (int mode : {0, 1}) exercise(1, 1, mode, 1.e-6f);
  // Training trace lengths. Q and K flatten only for a dense head layout.
  for (auto rows : {303, 346}) {
    exercise(rows, 4096, 0, 1.e-6f);
    exercise(rows * 32, 128, 0, 1.e-6f);
    exercise(rows * 8, 128, 0, 1.e-6f);
  }
  for (auto rows : {674, 719}) exercise(rows, 4096, 0, 1.e-5f);
  for (auto rows : {1, 63, 64, 286, 314, 319, 341, 475, 759, 760, 4097})
    for (int mode : {0, 1}) exercise(rows, 4096, mode, 1.e-6f);
  for (auto rows : {2552, 10048, 10208})
    for (int mode : {0, 1}) exercise(rows, 128, mode, 1.e-6f);
  for (auto cols : {1, 131, 3584, 4095, 4097, 5120})
    for (int mode : {0, 1}) exercise(129, cols, mode, 1.e-5f);
#ifdef RMS_TRACE
  verify_calls(calls, staged);
#endif
  std::cout << "PASS calls=" << calls << " staged=" << staged << std::endl;
}
