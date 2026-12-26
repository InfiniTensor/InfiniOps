#include <infini/ops/contracts/sum.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using C = contracts::Sum;
using Axes = std::vector<int64_t>;
using Words = std::vector<uint16_t>;
const Policy striped{"ascend_vector.ascend.reduction.sum.striped"};
const std::string baseline = std::string("ascend.aclnn.sum:") + C::hash;
constexpr auto bf16 = DataType::kBFloat16;
constexpr size_t guard = 128;

float decode(uint16_t w) {
  uint32_t bits = uint32_t(w) << 16;
  float f;
  std::memcpy(&f, &bits, sizeof(f));
  return f;
}

uint16_t round_bf16(float f) {
  if (std::isnan(f)) return 0x7fc0;
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

struct Case {
  std::string name;
  Tensor::Shape shape;
  int64_t axis;
  bool keep = true, timed = false, hit = true;
};

std::vector<Case> cases() {
  std::vector<Case> result;
  for (size_t t : {316, 330, 360, 362, 324, 327})
    result.push_back({"gqa" + std::to_string(t), {1, 4, 2, t, 256}, 2, true, true});
  result.push_back({"vision", {577, 1024}, 0, true, true});
  result.push_back({"negative", {1, 4, 2, 327, 256}, -3, false});
  result.push_back({"minimum", {2, 16}, 0, false});
  result.push_back({"uneven", {3, 2, 176}, 1});
  result.push_back({"max_pair", {4, 2, 102400}, 1});
  result.push_back({"max_rows", {640, 1280}, -2, false});
  result.push_back({"tail", {3, 32}, 0});
  result.push_back({"odd_tree", {511, 64}, 0});
  result.push_back({"large_pair", {2, 102416}, 0, false, false, false});
  result.push_back({"large_rows", {641, 1024}, 0, false, false, false});
  result.push_back({"odd_width", {2, 257}, 0, false, false, false});
  result.push_back({"last", {3, 64}, -1, false, false, false});
  return result;
}

void measure(const Context &ctx, const C::Args &args, sdk::Plan<C> &base,
             sdk::Plan<C> &fast, const std::string &name) {
  auto time = [&](sdk::Plan<C> &plan, int count) {
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < count; ++i) plan.run(ctx, args);
    check(rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)), "sync timed Sum");
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / count;
  };
  for (int i = 0; i < 12; ++i) { time(base, 1); time(fast, 1); }
  for (int count : {1, 32}) {
    std::vector<double> a, b;
    for (int i = 0; i < (count == 1 ? 61 : 15); ++i) {
      if (i % 2) b.push_back(time(fast, count));
      a.push_back(time(base, count));
      if (!(i % 2)) b.push_back(time(fast, count));
    }
    for (size_t i = 0; i < a.size(); ++i)
      std::cout << "RAW " << name << ' ' << count << ' ' << i << ' ' << a[i] << ' ' << b[i] << '\n';
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::cout << "MEDIAN " << name << ' ' << count << ' ' << a[a.size()/2] << ' ' << b[b.size()/2] << '\n';
  }
}

void exercise(const Context &ctx, const Case &c, bool candidate, bool timing) {
  std::cout << "BEGIN " << c.name << std::endl;
  const auto stream = static_cast<rt::Stream>(ctx.stream);
  const auto axis = size_t(c.axis < 0 ? c.axis + int64_t(c.shape.size()) : c.axis);
  Tensor::Shape shape;
  for (size_t i = 0; i < c.shape.size(); ++i)
    if (i != axis || c.keep) shape.push_back(i == axis ? 1 : c.shape[i]);
  const auto rows = c.shape[axis];
  size_t outer = 1, inner = 1;
  for (size_t i = 0; i < axis; ++i) outer *= c.shape[i];
  for (size_t i = axis + 1; i < c.shape.size(); ++i) inner *= c.shape[i];
  const auto n = outer * inner;
  const size_t offset = c.name == "uneven" ? 1 : guard;
  Words x(offset + n * rows + guard, 0xdead), initial(offset + n + guard, 0x55aa);
  Words ref = initial;
  std::mt19937 gen(734 + rows);
  for (size_t i = 0; i < n; ++i) {
    double sum = 0;
    for (size_t r = 0; r < rows; ++r) {
      // Exact multiples of 1/256 keep all partial sums representable in FP32.
      float value = (int(gen() % 2049) - 1024) / 256.f;
      switch (timing ? 100 : i % 257) {
        case 0: value = r == rows - 1 ? 1.f : 0.f; break;
        case 1: value = r == 0 ? 131072.f : (r == 1 ? -65536.f : 0.f); break;
        case 2: value = r == 0 ? 1.f : (r == 1 ? 1.f / 256 : 0.f); break;
        case 3: value = r == 0 ? 1.f : (r == 1 ? 3.f / 256 : 0.f); break;
        case 4: value = r == 0 ? 65536.f : r == 1 ? -65536.f : r == 2 ? 1.f : 0.f; break;
        case 5: value = r == 0 ? 0x1p-90f : 0.f; break;
        case 6: value = r == 0 ? INFINITY : 0.f; break;
        case 7: value = r == 0 ? -INFINITY : 0.f; break;
        case 8: value = r == 0 ? NAN : 0.f; break;
        case 9: value = r == 0 ? INFINITY : r == 1 ? -INFINITY : 0.f; break;
      }
      auto &word = x[offset + ((i / inner) * rows + r) * inner + i % inner];
      word = round_bf16(value);
      sum += double(decode(word));
    }
    ref[offset + i] = round_bf16(float(sum));
  }
  Buffer<uint16_t> input(stream, x), output(stream, initial);
  auto view = [&](const Buffer<uint16_t> &buf, const Tensor::Shape &s) {
    auto t = buf.view(ctx.device, s, bf16);
    t.data() = static_cast<uint16_t *>(t.data()) + offset;
    return t;
  };
  C::Args args{view(input, c.shape), view(output, shape)};
  C::Attrs attrs{Axes{c.axis}, c.keep};
  auto base = functional::prepare_sum_args(ctx, args, attrs);
  require(base.provider_id() == baseline, "unexpected default");
  auto verify = [&](const Buffer<uint16_t> &buf) {
    auto actual = buf.read();
    for (size_t i = 0; i < ref.size(); ++i) {
      if (actual[i] == ref[i] || (std::isnan(decode(ref[i])) && std::isnan(decode(actual[i])))) continue;
      std::cerr << "index=" << i << " expected=" << decode(ref[i]) << " actual=" << decode(actual[i]) << '\n';
      throw std::runtime_error("FP64 reference or guard mismatch");
    }
    input.compare(x);
  };
  if (!candidate || !c.hit) {
    base.run(ctx, args);
    verify(output);
    if (candidate) require(!functional::can_prepare_sum(ctx, args, attrs, striped), "unexpected hit");
    std::cout << "PASS " << c.name << " fp64 " << base.provider_id() << std::endl;
    return;
  }
  auto fast = functional::prepare_sum_args(ctx, args, attrs, striped);
  require(fast.provider_id() == striped.provider_id && !fast.capture_safe() && !fast.workspace_size_in_bytes(),
          "wrong plan properties");
  Buffer<uint16_t> rebound(stream, initial);
  fast.run(ctx, args);
  fast.run(ctx, {args.input, view(rebound, shape)});
  verify(output);
  verify(rebound);
  std::cout << "PASS " << c.name << " fp64 " << fast.provider_id() << std::endl;
  if (timing && c.timed) {
    measure(ctx, args, base, fast, c.name);
    verify(output);
  }
}

void negative(const Context &ctx) {
  auto stream = static_cast<rt::Stream>(ctx.stream);
  Words data(128, 0x3f80), init(64, 0xabcd);
  Buffer<uint16_t> x(stream, data), y(stream, init);
  auto a = x.view(ctx.device, {2, 32}, bf16), b = y.view(ctx.device, {32}, bf16);
  const C::Attrs attrs{Axes{0}, false};
  auto reject = [&](C::Args args, C::Attrs v) {
    require(!functional::can_prepare_sum(ctx, args, v, striped), "bad candidate qualified");
  };
  reject({a, b}, {Axes{0, -2}, false});
  reject({a, b}, {Axes{2}, false});
  reject({a, b}, {Axes{0}, true});
  reject({a, b}, {});
  reject({a, x.view(ctx.device, {32}, bf16)}, attrs);
  reject({a, Tensor(b.data(), {32}, bf16, ctx.device, {2})}, attrs);
  reject({Tensor(a.data(), {2, 32}, bf16, ctx.device, {33, 1}), b}, attrs);
  for (auto type : {DataType::kFloat16, DataType::kFloat32})
    reject({x.view(ctx.device, {2, 32}, type), y.view(ctx.device, {32}, type)}, attrs);
  require(!functional::can_prepare_sum(Context(ctx.device), {a, b}, attrs, striped), "null stream accepted");
  auto plan = functional::prepare_sum_args(ctx, {a, b}, attrs, striped);
  bool caught = false;
  try { plan.run(ctx, {a, x.view(ctx.device, {32}, bf16)}); }
  catch (const std::invalid_argument &) { caught = true; }
  require(caught, "alias rebind accepted");
  x.compare(data);
  y.compare(init);
  Stream second;
  Context other(ctx.device);
  other.stream = second.value;
  plan.run(other, {a, b});
  check(rt::StreamSynchronize(second.value), "sync other stream");
  std::fill_n(init.begin(), 32, 0x4000);
  y.compare(init);
  std::cout << "PASS rejection and cross-stream rebind\n";
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 3, "usage: ascend_sum ISOLATED_DEVICE_INDEX baseline|check|bench");
  const std::string mode = argv[2];
  require(mode == "baseline" || mode == "check" || mode == "bench", "invalid mode");
  Context ctx(select_device(std::stoi(argv[1])));
  Stream stream;
  ctx.stream = stream.value;
  if (mode != "bench")
    for (const auto &c : cases()) exercise(ctx, c, false, false);
  if (mode != "baseline") {
    negative(ctx);
    for (const auto &c : cases())
      if (mode == "check" || c.timed) exercise(ctx, c, true, mode == "bench");
  }
  std::cout << "SUM_OK " << mode << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
