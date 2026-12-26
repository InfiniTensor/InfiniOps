#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/gemm.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Gemm = contracts::Gemm;
using Word = std::uint16_t;
using Words = std::vector<Word>;
constexpr auto bf16 = DataType::kBFloat16;
constexpr std::size_t m = 4096, n = 1152, k = 4304;
constexpr Word guard = 0x7fc5;

Word exact(float f) {
  std::uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  require((bits & 0xffff) == 0, "inexact BF16 test value");
  return static_cast<Word>(bits >> 16);
}

template <class F> void reject(F submit) {
  try {
    submit();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid GEMM binding accepted");
}

Tensor matrix(Buffer<Word> &buf, Device device, std::size_t offset,
              std::size_t rows, std::size_t cols) {
  auto storage = buf.view(device, {rows * cols + 2}, bf16);
  return Tensor(static_cast<Word *>(storage.data()) + offset, {rows, cols}, bf16, device);
}

void exercise(Device device, bool explicit_transpose) {
  Stream first, second;
  Context ctx(device), other(device);
  ctx.stream = first.value;
  other.stream = second.value;
  Gemm::Attrs attrs;
  if (explicit_transpose)
    attrs.trans_b = 1;
  auto bind = [&](auto &x, auto &w, auto &out, std::size_t off) {
    auto weight = matrix(w, device, off, n, k);
    return Gemm::Args{matrix(x, device, off, m, k),
                      explicit_transpose ? weight : weight.T(),
                      matrix(out, device, off, m, n)};
  };

  // In units of 1/128, every partial sum fits in 24 bits. The first
  // and last products cancel, exposing contributions too small to add
  // directly to the leading term in BF16. The final 16-wide tile matters.
  auto row = [](std::size_t i) { return i % 3 ? 1.f : -2.f; };
  auto col = [](std::size_t j) { return j % 5 ? -1.f : 2.f; };
  Words a(m * k + 2, guard), b(n * k + 2, guard), y(m * n + 2, guard);
  for (std::size_t i = 0; i < m; ++i) {
    auto base = a.begin() + i * k;
    std::fill_n(base, k, 0);
    base[0] = exact(row(i) * 8192);
    std::fill_n(base + 1, 4288, exact(row(i) / 128));
    base[k - 1] = exact(row(i) * -8192);
  }
  for (std::size_t j = 0; j < n; ++j)
    std::fill_n(b.begin() + j * k, k, exact(col(j)));
  Buffer<Word> x(first.value, a), w(first.value, b), out(first.value, y);
  auto live = bind(x, w, out, 0);
  auto plan = functional::prepare_gemm_args(ctx, live, attrs);
  require(plan.provider_id() == std::string("pilot.ascend.gemm.0:") + Gemm::hash,
          "unexpected GEMM provider");
  auto restricted = attrs;
  restricted.allow_split_k = false;
  require(!functional::can_prepare_gemm(ctx, live, restricted, Policy{plan.provider_id()}),
          "unsupported split-K prohibition accepted");
  auto expected = y;
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j)
      expected[i * n + j] = exact(33.5f * row(i) * col(j));
  plan.call(ctx, live);
  check(rt::StreamSynchronize(first.value), "drain down projection");
  out.compare(expected);

  Words a2(m * k + 2, guard), b2(n * k + 2, guard);
  std::fill_n(a2.begin() + 1, m * k, 0);
  for (std::size_t i = 0; i < m; ++i)
    a2[1 + i * k + k - 1] = exact(row(i));
  for (std::size_t j = 0; j < n; ++j)
    std::fill_n(b2.begin() + 1 + j * k, k, exact(-col(j)));
  Buffer<Word> x2(first.value, a2), w2(first.value, b2), out2(first.value, y);
  auto moved = bind(x2, w2, out2, 1);
  reject([&] { plan.call(other, moved); });
  auto changed = attrs;
  changed.alpha = -1.f;
  reject([&] { plan.run(ctx, moved, changed); });
  Tensor padded(moved.a.data(), {m, k}, bf16, device, {k + 1, 1});
  reject([&] { plan.call(ctx, {padded, moved.b, moved.y}); });
  for (auto *in : {&moved.a, &moved.b}) {
    for (int delta : {0, 1}) {
      auto bad = moved;
      bad.y.data() = static_cast<Word *>(in->data()) + delta;
      reject([&] { plan.call(ctx, bad); });
    }
  }
  for (auto member : {&Gemm::Args::a, &Gemm::Args::b, &Gemm::Args::y}) {
    auto bad = moved;
    auto &t = bad.*member;
    t.data() = static_cast<char *>(t.data()) + 1;
    reject([&] { plan.call(ctx, bad); });
  }
  out2.compare(y);
  auto rebound = y;
  for (int sign : {-1, 1}) {
    if (sign == 1)
      moved.b.data() = live.b.data();
    plan.call(ctx, moved);
    check(rt::StreamSynchronize(first.value), "drain rebound projection");
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < n; ++j)
        rebound[1 + i * n + j] = exact(sign * row(i) * col(j));
    out2.compare(rebound);
  }
  x.compare(a);
  w2.compare(b2);
  x2.compare(a2);
  out.compare(expected);

  auto fresh = functional::prepare_gemm_args(other, moved, attrs);
  for (Word special : {0x7f80, 0xff80, 0x7fc1}) {
    a2[1] = special;
    check(rt::MemcpyAsync(moved.a.data(), a2.data() + 1, sizeof(Word),
                          rt::kMemcpyHostToDevice, second.value), "replace first input");
    fresh.call(other, moved);
    check(rt::StreamSynchronize(second.value), "drain nonfinite projection");
    auto got = out2.read();
    for (std::size_t j = 0; j < n; ++j) {
      auto value = got[1 + j];
      require(special == 0x7fc1 ? (value & 0x7fff) > 0x7f80
                                : value == (special ^ (col(j) < 0 ? 0x8000 : 0)),
              "wrong nonfinite sign or class");
      got[1 + j] = rebound[1 + j];
    }
    require(got == rebound, "nonfinite input affected other rows or guards");
    x2.compare(a2);
    w.compare(b);
  }
  std::cout << "PASS Ascend BF16 4096x1152x4304 explicit=" << explicit_transpose << '\n';
}

// Weight gradient uses a [4096,1152] activation gradient as a transpose
// view. Each right column selects a different row, including the last one.
void gradient(Device device) {
  Stream stream, other;
  Context ctx(device), foreign(device);
  ctx.stream = stream.value;
  foreign.stream = other.value;
  Words a(m * n + 2, guard), b(m * k + 2, guard), y(n * k + 2, guard);
  Buffer<Word> x(stream.value, a), w(stream.value, b), out(stream.value, y);
  auto args = [&](std::size_t off) {
    return Gemm::Args{matrix(x, device, off, m, n).T(), matrix(w, device, off, m, k),
                      matrix(out, device, off, n, k)};
  };
  auto plan = functional::prepare_gemm_args(ctx, args(0));
  require(plan.provider_id() == std::string("pilot.ascend.gemm.0:") + Gemm::hash,
          "unexpected weight gradient provider");
  auto live = args(0);
  reject([&] { plan.call(foreign, live); });
  for (auto *input : {&live.a, &live.b}) {
    for (int delta : {0, 1}) {
      auto bad = live;
      bad.y.data() = static_cast<Word *>(input->data()) + delta;
      reject([&] { plan.call(ctx, bad); });
    }
  }
  for (auto member : {&Gemm::Args::a, &Gemm::Args::b, &Gemm::Args::y}) {
    auto bad = live;
    auto &t = bad.*member;
    t.data() = static_cast<char *>(t.data()) + 1;
    reject([&] { plan.call(ctx, bad); });
  }
  out.compare(y);
  auto upload = [&](const Tensor &dst, const Word *data) {
    check(rt::MemcpyAsync(const_cast<void *>(dst.data()), data, dst.numel() * sizeof(Word),
                          rt::kMemcpyHostToDevice, stream.value), "upload gradient operand");
  };
  // Exercise the same address with updated values, then change alignment
  // on the same plan and return to the original addresses.
  for (int step : {0, 1, 2, 3}) {
    const std::size_t off = step == 2 ? 1 : 0;
    auto bound = args(off);
    for (std::size_t r = 0; r < m; ++r)
      for (std::size_t i = 0; i < n; ++i)
        a[off + r * n + i] = exact(int((r + 3 * i + step) % 17) - 8);
    std::fill_n(b.begin() + off, m * k, 0);
    for (std::size_t j = 0; j < k; ++j)
      b[off + (j % m) * k + j] = exact(1);
    upload(bound.a, a.data() + off);
    upload(bound.b, b.data() + off);
    plan.call(ctx, bound);
    check(rt::StreamSynchronize(stream.value), "drain weight gradient");
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < k; ++j)
        y[off + i * k + j] = a[off + (j % m) * n + i];
    out.compare(y);
    x.compare(a);
    w.compare(b);
  }

  // Shared read-only storage is legal. Both inputs now refer to ones.
  std::fill_n(b.begin(), m * k, exact(1));
  upload(live.b, b.data());
  auto shared = live;
  shared.a.data() = live.b.data();
  plan.call(ctx, shared);
  check(rt::StreamSynchronize(stream.value), "drain shared operands");
  std::fill_n(y.begin(), n * k, exact(m));
  out.compare(y);
  w.compare(b);

  auto fresh = functional::prepare_gemm_args(foreign, live);
  std::fill_n(a.begin(), m * n, exact(1));
  a[0] = 0x7f80;
  a[1] = 0xff80;
  a[2] = 0x7fc1;
  upload(live.a, a.data());
  check(rt::StreamSynchronize(stream.value), "finish special values");
  fresh.call(foreign, live);
  check(rt::StreamSynchronize(other.value), "drain other stream");
  auto got = out.read();
  for (std::size_t j = 0; j < k; ++j) {
    require(got[j] == 0x7f80 && got[k + j] == 0xff80 && (got[2 * k + j] & 0x7fff) > 0x7f80,
            "wrong gradient infinity sign or NaN class");
  }
  require(std::equal(got.begin() + 3 * k, got.end(), y.begin() + 3 * k),
          "gradient changed finite rows or guard");
  x.compare(a);
  w.compare(b);
  std::cout << "PASS BF16 weight gradient 1152x4304x4096\n";
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass visible device ordinal");
    const auto device = select_device(std::stoi(argv[1]));
    exercise(device, false);
    exercise(device, true);
    gradient(device);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL Ascend GEMM 4304 " << e.what() << '\n';
    return 1;
  }
}
