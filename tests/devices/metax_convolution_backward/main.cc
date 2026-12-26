#include <infini/ops/contracts/convolution_backward.h>
#include <infini/ops/local_providers.h>

#include "../metax_device_fixture.h"

#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::ConvolutionBackward;
constexpr int filters = 3 * 14 * 14;
constexpr float marker = -12345.f;

Tensor view(const Context &ctx, const Buffer &buffer, const Tensor::Shape &shape) {
  Tensor::Strides strides(shape.size(), 1);
  for (int i = int(shape.size()) - 2; i >= 0; --i)
    strides[i] = strides[i + 1] * shape[i + 1];
  return Tensor(buffer.storage.get(), shape, DataType::kFloat32, ctx.device, strides);
}

std::vector<float> values(int n, int seed) {
  if (!seed) return std::vector<float>(n, 1.f);
  std::mt19937 engine(seed);
  std::uniform_real_distribution<float> sample(-1.f, 1.f);
  std::vector<float> result(n);
  for (float &x : result) x = sample(engine);
  return result;
}

struct Data {
  const int h, side, positions, channels;
  std::vector<float> x, w, dy;
  Buffer input, weight, grad;
  Data(int size, int seed)
      : h(size), side(h / 14), positions(side * side), channels(h == 896 ? 1152 : 1024),
        x(values(3 * h * h, seed)), w(values(channels * filters, seed ? seed + 1 : 0)),
        dy(values(channels * positions, seed ? seed + 2 : 0)), input(x), weight(w), grad(dy) {}
};

struct Result {
  Buffer dx, dw, db;
  explicit Result(const Data &data)
      : dx(std::vector<float>(data.x.size(), marker)),
        dw(std::vector<float>(data.w.size(), marker)),
        db(std::vector<float>(data.channels, marker)) {}

  Op::Args args(const Context &ctx, const Data &a, int mask) const {
    Op::Args args{view(ctx, a.grad, {1, size_t(a.channels), size_t(a.side), size_t(a.side)}),
                  view(ctx, a.input, {1, 3, size_t(a.h), size_t(a.h)}),
                  view(ctx, a.weight, {size_t(a.channels), 3, 14, 14}), {}, {}, {}};
    if (mask & 1) args.grad_input.emplace(view(ctx, dx, {1, 3, size_t(a.h), size_t(a.h)}));
    if (mask & 2) args.grad_weight.emplace(view(ctx, dw, {size_t(a.channels), 3, 14, 14}));
    if (mask & 4) args.grad_bias.emplace(view(ctx, db, {size_t(a.channels)}));
    return args;
  }

  void compare(const Result &ref) const {
    require(dx.matches(ref.dx.read()), "dX mismatch");
    require(dw.matches(ref.dw.read()), "dW mismatch");
    require(db.matches(ref.db.read()), "db mismatch");
  }
};

// Independent CPU checks at corners, interior pixels, channel/patch
// boundaries and the last partial filter tile.
void oracle(const Data &a, const Result &out, int mask) {
  const auto dx = out.dx.read(), dw = out.dw.read(), db = out.db.read();
  auto untouched = [](const auto &v) {
    for (float x : v) require(x == marker, "masked output changed");
  };
  if (!(mask & 1)) untouched(dx);
  if (!(mask & 2)) untouched(dw);
  if (!(mask & 4)) untouched(db);
  auto pixel = [&](int p, int f) {
    const int y = p / a.side * 14 + f % 196 / 14;
    const int x = p % a.side * 14 + f % 14;
    return (f / 196 * a.h + y) * a.h + x;
  };
  auto same = [](float got, float ref) {
    require((std::isnan(got) && std::isnan(ref)) || !std::memcmp(&got, &ref, sizeof(float)),
            "CPU FP32 order mismatch");
  };
  for (int f : {0, 6, 7, 13, 14, 63, 64, 195, 196, 391, 392, 575, 576, 587}) {
    if (mask & 1) {
      for (int p : {0, 1, 63, 64, a.positions / 2, a.positions - 1}) {
        float ref = 0;
        for (int c = 0; c < a.channels; ++c)
          ref = std::fma(a.w[c * filters + f], a.dy[c * a.positions + p], ref);
        same(dx[pixel(p, f)], ref);
      }
    }
    for (int c : {0, 1, 3, 255, 512, a.channels - 1}) {
      float wt[256]{}, bias[256]{};
      for (int p = 0; p < a.positions; ++p) {
        float d = a.dy[c * a.positions + p];
        wt[p % 256] = std::fma(a.x[pixel(p, f)], d, wt[p % 256]);
        bias[p % 256] += d;
      }
      for (int step = 128; step; step /= 2)
        for (int i = 0; i < step; ++i) {
          wt[i] += wt[i + step];
          bias[i] += bias[i + step];
        }
      if (mask & 2) same(dw[c * filters + f], wt[0]);
      if (mask & 4) same(db[c], bias[0]);
    }
  }
}

// Mask 6 must overwrite both gradients even when rebound to offset storage
// containing NaNs. Compare every byte, including both guard words.
void overwrite(const sdk::Registry &local, const Context &ctx, int h) {
  Data a(h, 47);
  Result expected(a), unused(a);
  auto padded = [](std::vector<float> v) {
    v.insert(v.begin(), marker);
    v.push_back(marker);
    return v;
  };
  a.x[0] = -0.f;
  a.x.back() = std::numeric_limits<float>::denorm_min();
  a.dy[0] = std::numeric_limits<float>::infinity();
  a.dy.back() = std::numeric_limits<float>::quiet_NaN();
  check(mcMemcpy(a.input.storage.get(), a.x.data(), a.input.bytes, mcMemcpyHostToDevice));
  check(mcMemcpy(a.grad.storage.get(), a.dy.data(), a.grad.bytes, mcMemcpyHostToDevice));
  const auto x = padded(a.x), w = padded(a.w), dy = padded(a.dy);
  Buffer input(x), weight(w), grad(dy);
  auto poison = [](size_t n) {
    std::vector<float> v(n + 2, std::numeric_limits<float>::quiet_NaN());
    v.front() = v.back() = marker;
    return v;
  };
  Buffer dw(poison(a.w.size())), db(poison(a.channels));
  const auto ref = expected.args(ctx, a, 6);
  auto offset = [&](const Buffer &buf, const Tensor &like) {
    return Tensor(static_cast<float *>(buf.storage.get()) + 1, Tensor::Shape(like.shape()),
                  DataType::kFloat32, ctx.device);
  };
  Op::Args args{offset(grad, ref.grad_out), offset(input, ref.input), offset(weight, ref.weight),
                {}, offset(dw, *ref.grad_weight), offset(db, *ref.grad_bias)};
  const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, false};
  auto plan = local.prepare<Op>(ctx, unused.args(ctx, a, 6), attrs);
  require(!plan.workspace_size_in_bytes(), "unexpected RGB workspace");
  auto reject = [&](Context context, const Op::Args &bad) {
    try {
      plan.run(context, bad);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("invalid RGB rebind accepted");
  };
  auto bad = args;
  bad.grad_bias.emplace(view(ctx, dw, {size_t(a.channels)}));
  reject(ctx, bad);
  auto read_overlap = args;
  read_overlap.grad_weight.emplace(view(ctx, weight, Tensor::Shape(ref.weight.shape())));
  reject(ctx, read_overlap);
  Stream other;
  auto changed = ctx;
  changed.stream = other.value;
  reject(changed, args);
  const auto junk = poison(128);
  Buffer scratch(junk);
  auto extra = ctx;
  extra.workspace = scratch.storage.get();
  extra.workspace_size_in_bytes = scratch.bytes;
  plan.run(extra, args);
  sdk::global_registry().prepare<Op>(ctx, ref, attrs).run(ctx, ref);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  oracle(a, expected, 6);
  oracle(a, unused, 0);
  require(dw.matches(padded(expected.dw.read())) && db.matches(padded(expected.db.read())),
          "RGB first write or guard mismatch");
  require(input.matches(x) && weight.matches(w) && grad.matches(dy) && scratch.matches(junk),
          "RGB inputs or spare workspace modified");
  std::cout << "PASS H=" << h << " mask 6 offset, dirty outputs, stream, overlap, scratch\n";
}

void verify(const sdk::Registry &local, const Context &ctx, int h) {
  const auto stream = static_cast<mcStream_t>(ctx.stream);
  Data a(h, 17), b(h, 29);
  const Op::Attrs det{{14, 14}, {0, 0}, {1, 1}, 1, true};
  Result original(a);
  const auto all = original.args(ctx, a, 7);
  require(!local.can_prepare<Op>(ctx, original.args(ctx, a, 0), det), "empty mask");
  Tensor transposed(a.input.storage.get(), Tensor::Shape(all.input.shape()), DataType::kFloat32,
                    ctx.device, {h * h * 3, h * h, 1, h});
  require(!local.can_prepare<Op>(ctx, {all.grad_out, transposed, all.weight,
          all.grad_input, all.grad_weight, all.grad_bias}, det), "noncontiguous input");
  auto bad = all;
  bad.grad_bias.emplace(original.db.storage.get(), Tensor::Shape{size_t(a.channels)},
                        DataType::kFloat32, ctx.device, Tensor::Strides{2});
  require(!local.can_prepare<Op>(ctx, bad, det), "noncontiguous bias");
  auto plan = local.prepare<Op>(ctx, all, det);
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(), "plan properties");
  auto reject = [&](const Context &context, const Op::Args &args) {
    try {
      plan.run(context, args);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::runtime_error("invalid rebind accepted");
  };
  auto read_alias = all;
  read_alias.grad_weight.emplace(all.weight);
  reject(ctx, read_alias);
  auto write_alias = all;
  write_alias.grad_bias.emplace(view(ctx, original.dw, {size_t(a.channels)}));
  reject(ctx, write_alias);
  write_alias.grad_bias.emplace(static_cast<float *>(original.dw.storage.get()) + 1,
                               Tensor::Shape{size_t(a.channels)}, DataType::kFloat32, ctx.device);
  reject(ctx, write_alias);
  reject(ctx, original.args(ctx, a, 6));
  Stream another;
  auto changed = ctx;
  changed.stream = another.value;
  reject(changed, all);

  // Bits 0, 1 and 2 select dX, dW and db respectively.
  for (int mask = 1; mask <= 7; ++mask) {
    Result first(a), second(b), repeated(b), reference(b);
    auto attrs = det;
    if (mask & 4) attrs.deterministic = false;
    const auto left = first.args(ctx, a, mask), right = second.args(ctx, b, mask);
    {
      auto exec = local.prepare<Op>(ctx, original.args(ctx, a, mask), attrs);
      exec.run(ctx, left);
      exec.run(ctx, right);
      exec.run(ctx, repeated.args(ctx, b, mask));
    }
    check(mcStreamSynchronize(stream));
    oracle(a, first, mask);
    oracle(b, second, mask);
    repeated.compare(second);
    const auto ref = reference.args(ctx, b, mask);
    auto baseline = sdk::global_registry().prepare<Op>(ctx, ref, attrs);
    baseline.run(ctx, ref);
    check(mcStreamSynchronize(stream));
    second.compare(reference);
  }
  oracle(a, original, 0);
  require(a.input.matches(a.x) && a.weight.matches(a.w) && a.grad.matches(a.dy) &&
          b.input.matches(b.x) && b.weight.matches(b.w) && b.grad.matches(b.dy),
          "inputs overwritten");
  std::cout << "PASS H=" << h << " masks 1..7, CPU order, replay, rebind, rejects\n";
}

// Odd output extent and a trailing input row/column must stay on the
// general path. The unused pixels get zero gradient.
void edge(const sdk::Registry &local, const Context &ctx, int h) {
  Data data(h, 112);
  data.x[0] = std::numeric_limits<float>::max();
  data.x[1] = std::numeric_limits<float>::infinity();
  data.w[6] = -std::numeric_limits<float>::infinity();
  data.w[7] = std::numeric_limits<float>::quiet_NaN();
  data.dy[0] = 2.f;
  data.dy[1] = -0.f;
  data.dy.back() = std::numeric_limits<float>::max();
  auto put = [](Buffer &buffer, const std::vector<float> &v) {
    check(mcMemcpy(buffer.storage.get(), v.data(), buffer.bytes, mcMemcpyHostToDevice));
  };
  put(data.input, data.x);
  put(data.weight, data.w);
  put(data.grad, data.dy);
  Result out(data), ref(data);
  const auto args = out.args(ctx, data, 7), base = ref.args(ctx, data, 7);
  const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, true};
  local.prepare<Op>(ctx, args, attrs).run(ctx, args);
  sdk::global_registry().prepare<Op>(ctx, base, attrs).run(ctx, base);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  out.compare(ref);
  oracle(data, out, 7);
  if (h % 14) require(out.dx.read().back() == 0.f, "uncovered pixel");
  std::cout << "PASS H=" << h << " extrema and tails\n";
}

// Dense requests without bias or a deterministic flag stay on mcDNN.
// Unit operands have exact FP32 gradients independent of reduction order.
void vendor(const sdk::Registry &local, const Context &ctx, int h) {
  Data data(h, 0);
  const Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, false};
  for (int mask : {1, 2, 3}) {
    Result out(data);
    const auto args = out.args(ctx, data, mask);
    auto plan = local.prepare<Op>(ctx, args, attrs);
    auto invocation = ctx;
    auto bytes = plan.workspace_size_in_bytes();
    Buffer scratch(std::vector<float>(bytes / sizeof(float) + 1));
    invocation.workspace = scratch.storage.get();
    invocation.workspace_size_in_bytes = bytes;
    plan.run(invocation, args);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    require(out.dx.matches(std::vector<float>(data.x.size(), mask & 1 ? data.channels : marker)),
            "vendor dX");
    require(out.dw.matches(std::vector<float>(data.w.size(), mask & 2 ? data.positions : marker)),
            "vendor dW");
  }
  std::cout << "PASS H=" << h << " mcDNN masks 1..3\n";
}

void measure(const sdk::Registry &local, const Context &ctx, const Data &a, int mask) {
  const auto stream = static_cast<mcStream_t>(ctx.stream);
  Result base(a), candidate(a);
  auto args = base.args(ctx, a, mask), rebound = candidate.args(ctx, a, mask);
  Op::Attrs attrs{{14, 14}, {0, 0}, {1, 1}, 1, !(mask & 4)};
  auto original = sdk::global_registry().prepare<Op>(ctx, args, attrs);
  auto test = local.prepare<Op>(ctx, args, attrs);
  require(original.provider_id() == "metax.mcdnn.convolution_backward" &&
          test.provider_id() == original.provider_id(), "unexpected convolution provider");
  auto time = [&](auto &plan, const auto &bindings, int reps) {
    check(mcStreamSynchronize(stream));
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i) plan.run(ctx, bindings);
    check(mcStreamSynchronize(stream));
    return std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count() / reps;
  };
  time(original, args, 3);
  time(test, rebound, 3);
  candidate.compare(base);
  for (int round = 0; round < 9; ++round) {
    double before, after;
    if (round % 2) {
      after = time(test, rebound, 5);
      before = time(original, args, 5);
    } else {
      before = time(original, args, 5);
      after = time(test, rebound, 5);
    }
    std::cout << "us " << a.h << ' ' << mask << ' ' << round << ' '
              << before << ' ' << after << '\n';
  }
  candidate.compare(base);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 1 || (argc == 2 && std::string(argv[1]) == "--bench"),
            "expected optional --bench");
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "isolate one MACA device");
    Device device(Device::Type::kMetax, 0);
    infini::rt::set_runtime_device_type(device.type());
    check(mcSetDevice(0));
    Stream stream;
    Context ctx(device);
    ctx.stream = stream.value;
    sdk::Registry local;
    sdk::register_local_providers(local);
    local.freeze();
    if (argc == 1) edge(local, ctx, 351);
    for (int h : {336, 448, 896}) {
      if (argc == 1) {
        verify(local, ctx, h);
        if (h == 336 || h == 896) overwrite(local, ctx, h);
        edge(local, ctx, h);
        vendor(local, ctx, h);
        continue;
      }
      Data data(h, 453);
      for (int mask = 1; mask <= 7; ++mask) measure(local, ctx, data, mask);
    }
    local.clear_plan_cache();
    std::cout << "PASS metax convolution backward\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
