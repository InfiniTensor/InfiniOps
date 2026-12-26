#include <infini/ops/contracts/silu_and_mul.h>
#ifdef SWIGLU_WITH_STAGED
#include <infini/ops/contracts/silu_and_mul_staged.h>
#endif
#include <cnnl_extra.h>
#include "device.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

#ifdef SWIGLU_TRACE
void expect_glu(cnrtQueue_t, const void *, const void *);
void verify_glu(unsigned);
#endif

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::SiluAndMul;
const Device device(Device::Type::kCambricon, 0);
const Policy selected{"cambricon.cnnl.silu_and_mul"};

void submit(sdk::Plan<Op> &plan, Context &ctx, const Op::Args &args) {
#ifdef SWIGLU_TRACE
  if (args.out.numel())
    expect_glu(static_cast<cnrtQueue_t>(ctx.stream), args.input.data(), args.out.data());
#endif
  plan.run(ctx, args);
}

void identify() {
  use_isolated_card();
  cnrtDeviceProp_t prop{};
  check(cnrtGetDeviceProperties(&prop, 0));
  char uuid[33]{};
  for (unsigned i = 0; i < 16; ++i)
    std::snprintf(uuid + 2 * i, 3, "%02x", unsigned(static_cast<unsigned char>(prop.uuid.uuid[i])));
  const auto *expected = std::getenv("INFINIOPS_TEST_CAMBRICON_UUID");
  require(expected && !std::strcmp(uuid, expected), "wrong MLU UUID");
  int a, b, c;
  cnnlGetLibVersion(&a, &b, &c);
  std::cout << "logical0=" << prop.name << " uuid=" << uuid << " CNNL=" << a << '.' << b << '.' << c;
  cnnlExtraGetLibVersion(&a, &b, &c);
  std::cout << " Extra=" << a << '.' << b << '.' << c << std::endl;
}

#ifdef SWIGLU_WITH_STAGED
// Verify two independently selected contracts in a mixed SDK. An eligibility
// miss on a retained plan permits preparing a matching plan before enqueue.
void coexist() {
  using Staged = contracts::SiluAndMulStaged;
  constexpr auto bf = DataType::kBFloat16;
  const auto &reg = sdk::global_registry();
  Queue queue;
  Context ctx(device);
  ctx.stream = queue.value;
  std::vector<std::uint16_t> words{0x3f80, 0x3f8e};
  Buffer x(4), y(2), z(2);
  x.put(words);
  Op::Args rank_one{Tensor(x.data, {2}, bf, device), Tensor(y.data, {1}, bf, device)};
  Op::Args matrix{Tensor(x.data, {1, 2}, bf, device), Tensor(y.data, {1, 1}, bf, device)};
  Staged::Args split{matrix.input, Tensor(z.data, {1, 1}, bf, device)};
  auto held = reg.prepare<Op>(ctx, rank_one, {});
  require(!held.run_if_supported(ctx, matrix, {}), "changed rank submitted");
  auto packed = reg.prepare<Op>(ctx, matrix, {});
  auto staged = reg.prepare<Staged>(ctx, split, {});
  require(packed.provider_id() == selected.provider_id &&
          staged.provider_id() == "cambricon.cnnl.silu_and_mul_staged.v2", "wrong defaults");
  require(!reg.can_prepare<Op>(ctx, matrix, {}, {staged.provider_id()}) &&
          !reg.can_prepare<Staged>(ctx, split, {}, selected), "cross-contract fallback");
  Buffer workspace(staged.workspace_size_in_bytes());
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = workspace.bytes;
  submit(packed, ctx, matrix);
  staged.run(ctx, split);
  check(cnrtQueueSync(queue.value));
  const auto a = y.get<std::uint16_t>()[0], b = z.get<std::uint16_t>()[0];
  std::cout << "reprepared " << packed.provider_id() << "=" << std::hex << a
            << " " << staged.provider_id() << "=" << b << std::dec << std::endl;
  require(a == 0x3f50 && b == 0x3f4f, "wrong BF16 rounding contract");
  require(x.get<std::uint16_t>() == words, "coexistence input changed");
}
#endif

template <class Word> struct View {
  std::size_t rank, count;
  std::vector<std::size_t> shape;
  std::vector<std::ptrdiff_t> strides;
  std::vector<Word> initial;
  Buffer buffer;
  Tensor tensor;
  View(std::istream &in, DataType dtype)
      : rank(read_words<unsigned>(in, 1)[0]), count(read_words<unsigned>(in, 1)[0]),
        shape(read_words<std::size_t>(in, rank)), strides(read_words<std::ptrdiff_t>(in, rank)),
        initial(read_words<Word>(in, count)), buffer(count * sizeof(Word)),
        tensor(buffer.data, shape, dtype, device, strides) {
    buffer.put(initial);
  }
};

template <class Word>
void fixture(std::istream &in, Context &ctx, DataType dtype, bool reject) {
  View<Word> x(in, dtype), y(in, dtype);
  const auto &reg = sdk::global_registry();
  Op::Args args{x.tensor, y.tensor};
  if (reject) {
    require(!reg.can_prepare<Op>(ctx, args, {}, selected), "unsupported case accepted");
    require(y.buffer.template get<Word>() == y.initial, "rejection wrote output");
  } else {
    const auto expected = read_words<Word>(in, y.count);
    auto plan = reg.prepare<Op>(ctx, args, {});
    require(plan.provider_id() == selected.provider_id, "wrong inferred default");
    submit(plan, ctx, args);
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    const auto actual = y.buffer.template get<Word>();
    for (std::size_t i = 0; i < y.count; ++i) {
      float f, g;
      std::memcpy(&f, &actual[i], 4);
      std::memcpy(&g, &expected[i], 4);
      require(std::abs(f - g) <= 1e-6f, "shared output");
    }
  }
  require(x.buffer.template get<Word>() == x.initial, "shared input changed");
}

void shared(std::istream &in) {
  Queue q;
  Context ctx(device);
  ctx.stream = q.value;
  auto count = read_words<unsigned>(in, 1)[0];
  while (count--) {
    std::string name, dtype;
    bool reject;
    require(bool(in >> name >> dtype >> reject), "missing fixture");
    if (dtype == "float64")
      fixture<std::uint64_t>(in, ctx, DataType::kFloat64, reject);
    else
      fixture<std::uint32_t>(in, ctx, DataType::kFloat32, reject);
    std::cout << name << (reject ? " rejected" : " passed") << std::endl;
  }
}

template <class Word>
void exercise(std::istream &in, const char *name, DataType dt) {
  auto count = read_words<unsigned>(in, 1)[0];
  auto oracle = read_words<Word>(in, count * 4);
  const auto &reg = sdk::global_registry();
  Queue queues[2];
  Context ctx(device);
  for (std::size_t width : {1, 3, 4097, 12288}) {
    const std::size_t rows = width == 1 ? 1 : (width == 12288 ? 330 : 6);
    const auto n = width * rows;
    const auto input_bytes = (2 * n + rows + 3) * sizeof(Word);
    const auto output_bytes = (n + rows + 3) * sizeof(Word);
    Buffer xs[] = {Buffer(input_bytes), Buffer(input_bytes)};
    Buffer ys[] = {Buffer(output_bytes), Buffer(output_bytes)};
    auto view = [&](void *ptr, std::size_t cols) {
      if (rows == 1)
        return Tensor(ptr, {cols}, dt, device);
      return Tensor(ptr, {2, rows / 2, cols}, dt, device);
    };
    auto binding = [&](int k) -> Op::Args {
      return {view(static_cast<Word *>(xs[k].data) + k, 2 * width),
              view(static_cast<Word *>(ys[k].data) + k, width)};
    };
    ctx.stream = queues[0].value;
    auto plan = reg.prepare<Op>(ctx, binding(0), {}, selected);
    require(plan.provider_id() == selected.provider_id && !plan.capture_safe() &&
            !plan.workspace_size_in_bytes(), "provider properties");
    auto a = binding(0);
    if (width > 1) {
      Tensor strided(xs[0].data, {rows, 2 * width}, dt, device,
                     {std::ptrdiff_t(2 * width + 1), 1});
      Tensor out(ys[0].data, {rows, width}, dt, device);
      Tensor padded(ys[0].data, {rows, width}, dt, device, {std::ptrdiff_t(width + 1), 1});
      Tensor overlap(ys[0].data, {rows, width}, dt, device, {1, 1});
      Tensor dense(xs[0].data, {rows, 2 * width}, dt, device);
      require(!reg.can_prepare<Op>(ctx, {strided, out}, {}, selected), "padded input");
      require(!reg.can_prepare<Op>(ctx, {dense, padded}, {}, selected), "padded output");
      require(!reg.can_prepare<Op>(ctx, {dense, overlap}, {}, selected), "overlapping output");
      require(!plan.run_if_supported(ctx, {dense, out}, {}), "changed rank");
      require(!reg.can_prepare<Op>(ctx, {dense, out}, {}, {"missing.provider"}), "ID fallback");
    }
    require(!plan.run_if_supported(ctx, {a.input, view(xs[0].data, width)}, {}), "alias");
    require(!plan.run_if_supported(ctx, {a.input, view(static_cast<Word *>(xs[0].data) + 1, width)}, {}),
            "partial alias");
    ctx.stream = nullptr;
    require(!plan.run_if_supported(ctx, a, {}), "null queue");
    for (int k : {0, 1}) {
      const Word guard = 0x5a5a;
      std::vector<Word> x(2 * n + rows + 3, guard), y(n + rows + 3, guard);
      auto index = [&](std::size_t i) { return ((i + 13 * k) % count) * 4; };
      for (std::size_t i = 0; i < n; ++i) {
        auto j = k + i + i / width * width;
        x[j] = oracle[index(i)];
        x[j + width] = oracle[index(i) + 1];
      }
      xs[k].put(x);
      ys[k].put(y);
      ctx.stream = queues[k].value;
      auto args = binding(k);
      submit(plan, ctx, args);
      check(cnrtQueueSync(queues[k].value));
      require(xs[k].get<Word>() == x, "input modified");
      auto actual = ys[k].get<Word>();
      std::size_t once = 0, staged = 0;
      unsigned max_ulp = 0;
      for (std::size_t i = 0; i < n; ++i) {
        const auto v = actual[i + k], ref = oracle[index(i) + 2];
        once += v != ref;
        staged += v != oracle[index(i) + 3];
        max_ulp = std::max(max_ulp, unsigned(v > ref ? v - ref : ref - v));
        y[i + k] = v;
      }
      require(actual == y, "overwrote padding");
      std::cout << name << " rows=" << rows << " width=" << width << " queue=" << k
                << " first=" << std::hex << actual[k] << " ref=" << oracle[index(0)+2]
                << " staged=" << oracle[index(0)+3] << std::dec << " n=" << n
                << " once_diff=" << once << " staged_diff=" << staged
                << " max_ulp=" << max_ulp << std::endl;
      if (sizeof(Word) == 2) {
        require(once == 0, "single-rounding mismatch");
        if (n >= count)
          require(staged > 0, "missing rounding discriminators");
      } else {
        require(max_ulp <= 16, "FP32 accuracy");
      }
#ifndef SWIGLU_TRACE
      if (width == 12288 && !k) {
        for (int i = 0; i < 5; ++i)
          submit(plan, ctx, args);
        check(cnrtQueueSync(queues[k].value));
        auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 30; ++i)
          submit(plan, ctx, args);
        check(cnrtQueueSync(queues[k].value));
        auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start);
        std::cout << name << " wall_us_per_call=" << us.count() / 30 << std::endl;
      }
#endif
    }
  }
}
} // namespace

int main(int argc, char **argv) {
  require(argc == 2, "expected oracle path");
  std::ifstream in(argv[1]);
  identify();
  std::cout << "provider=" << selected.provider_id << std::endl;
  const auto ids = sdk::global_registry().provider_ids<Op>(device.type());
  require(ids.size() == 1 && ids.front() == selected.provider_id, "expected standalone SDK");
  shared(in);
#ifdef SWIGLU_WITH_STAGED
  coexist();
#endif
  exercise<std::uint16_t>(in, "bf16", DataType::kBFloat16);
  exercise<std::uint16_t>(in, "fp16", DataType::kFloat16);
  exercise<std::uint32_t>(in, "fp32", DataType::kFloat32);
#ifdef SWIGLU_TRACE
  unsigned expected = 1 + 3 * 4 * 2; // Shared positive, then shape/queue pairs.
#ifdef SWIGLU_WITH_STAGED
  ++expected;
#endif
  verify_glu(expected);
#endif
  std::cout << "PASS single rounding, guards, queue/address rebinding, rejection" << std::endl;
}
