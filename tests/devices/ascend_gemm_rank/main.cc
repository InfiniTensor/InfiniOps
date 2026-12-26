#include <infini/ops/contracts/gemm.h>
#include "../ascend_common/device_fixture.h"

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
constexpr auto bf16 = DataType::kBFloat16;
constexpr Word guard = 0x7fc5;

template <class F> void reject(F run) {
  try {
    run();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("invalid prepared GEMM binding accepted");
}

// The finite cases have at most eight nonzero products per output.
// Every product, partial sum and scaled result is exactly representable.
Word exact(int value) {
  float f = static_cast<float>(value);
  std::uint32_t u;
  std::memcpy(&u, &f, sizeof(u));
  return static_cast<Word>(u >> 16);
}

Tensor matrix(const Buffer<Word> &buffer, Device device, std::size_t offset,
              std::size_t rows, std::size_t cols) {
  auto base = buffer.view(device, {offset + rows * cols + 1}, bf16);
  return Tensor(static_cast<Word *>(base.data()) + offset, {rows, cols}, bf16, device);
}

void exercise(Device device, std::size_t m, std::size_t k, bool view) {
  Stream first, other;
  Context ctx(device), foreign(device);
  ctx.stream = first.value;
  foreign.stream = other.value;
  Gemm::Attrs attrs;
  attrs.trans_b = view ? 0 : 1;
  attrs.alpha = -1.f;
  std::vector<Word> a(m * k + 2, guard), b(8 * k + 2, guard), y(m * 8 + 2, guard);
  auto args = [&](const auto &x, const auto &w, const auto &out, std::size_t off) {
    auto weight = matrix(w, device, off, 8, k);
    return Gemm::Args{matrix(x, device, off, m, k), view ? weight.T() : weight,
                      matrix(out, device, off, m, 8)};
  };

  Buffer<Word> x(first.value, a), w(first.value, b), out(first.value, y);
  const auto initial = args(x, w, out, 0);
  auto plan = functional::prepare_gemm_args(ctx, initial, attrs);
  require(plan.provider_id() == std::string("pilot.ascend.gemm.0:") + Gemm::hash,
          "unexpected Ascend GEMM provider");
  auto upload = [&](auto &tensor, const auto &data) {
    check(rt::MemcpyAsync(tensor.data(), data.data(), data.size() * sizeof(Word),
                          rt::kMemcpyHostToDevice, first.value), "upload GEMM operand");
  };
  // First launch uses aligned addresses. Keep all allocations alive through
  // the second launch so that allocator reuse cannot hide a stale binding.
  auto aligned = initial;
  std::vector<Word> ones(m * k, exact(1)), selector(8 * k, 0);
  for (std::size_t j = 0; j < 8; ++j)
    selector[j * k + j] = exact(1);
  upload(aligned.a, ones);
  upload(aligned.b, selector);
  plan.run(ctx, aligned, attrs);
  check(rt::StreamSynchronize(first.value), "drain aligned GEMM");
  auto expected = y;
  std::fill_n(expected.begin(), m * 8, exact(-1));
  out.compare(expected);
  auto original_a = a, original_b = b;
  std::copy(ones.begin(), ones.end(), original_a.begin());
  std::copy(selector.begin(), selector.end(), original_b.begin());

  std::fill(a.begin() + 1, a.end() - 1, 0);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t r = 0; r < 8; ++r)
      a[1 + i * k + (r + 1) * k / 8 - 1] = exact(int((i + r) % 5) + 1);
  std::fill(b.begin() + 1, b.end() - 1, 0);
  Buffer<Word> x2(first.value, a), w2(first.value, b), out2(first.value, y);
  auto live = args(x2, w2, out2, 1);
  reject([&] { plan.run(foreign, live); });
  for (auto *input : {&live.a, &live.b}) {
    for (std::size_t delta : {0, 1}) {
      auto invalid = live;
      invalid.y.data() = static_cast<Word *>(input->data()) + delta;
      reject([&] { plan.run(ctx, invalid); });
    }
  }
  auto odd = live;
  odd.a.data() = static_cast<char *>(odd.a.data()) + 1;
  reject([&] { plan.run(ctx, odd); });
  auto changed = attrs;
  changed.alpha = 1.f;
  reject([&] { plan.run(ctx, live, changed); });
  const Tensor padded(live.a.data(), {m, k}, bf16, device,
                      {static_cast<Tensor::Stride>(k + 1), 1});
  const Gemm::Args bad_stride{padded, live.b, live.y};
  reject([&] { plan.run(ctx, bad_stride); });
  out2.compare(y);

  for (int sign : {1, -1}) {
    for (std::size_t j = 0; j < 8; ++j)
      b[1 + j * k + (j + 1) * k / 8 - 1] = exact(sign);
    const std::vector<Word> update(b.begin() + 1, b.end() - 1);
    upload(live.b, update);
    plan.run(ctx, live);
    check(rt::StreamSynchronize(first.value), "drain rebound GEMM");
    auto ref = y;
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < 8; ++j)
        ref[1 + i * 8 + j] = exact(-sign * (int((i + j) % 5) + 1));
    out2.compare(ref);
    x2.compare(a);
    w2.compare(b);
    x.compare(original_a);
    w.compare(original_b);
    out.compare(expected);
  }
  if (m == 1) {
    // Each column multiplies the special value by -1. Keep other terms
    // finite to avoid mixing invalid products with the infinity checks.
    std::fill(b.begin() + 1, b.end() - 1, 0);
    for (std::size_t j = 0; j < 8; ++j)
      b[1 + j * k] = exact(-1);
    const std::vector<Word> update(b.begin() + 1, b.end() - 1);
    upload(live.b, update);
    for (Word special : {0x7f80, 0xff80, 0x7fc1}) {
      a[1] = special;
      const std::vector<Word> row(a.begin() + 1, a.end() - 1);
      upload(live.a, row);
      plan.run(ctx, live);
      check(rt::StreamSynchronize(first.value), "drain nonfinite GEMM");
      auto got = out2.read();
      require(got.front() == guard && got.back() == guard, "special value guard");
      for (std::size_t j = 1; j <= 8; ++j)
        require(special == 0x7fc1 ? (got[j] & 0x7fff) > 0x7f80 : got[j] == special,
                "special value classification or sign");
      x2.compare(a);
      w2.compare(b);
    }
  }
  std::cout << "PASS BF16 T=" << m << " K=" << k << " view=" << view << '\n';
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass physical device ordinal");
    const auto device = select_device(std::stoi(argv[1]));
    for (std::size_t k : {17408, 4096, 5120})
      for (std::size_t m : {1, 119, 121})
        for (bool view : {false, true})
          exercise(device, m, k, view);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL Ascend GEMM rank eight " << e.what() << '\n';
    return 1;
  }
}
