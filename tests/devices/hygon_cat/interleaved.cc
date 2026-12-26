// Build against the installed DTK Cat package plus the interleaved candidate.
#include "../hygon_cat_shards/sample.h"
#include <iostream>

namespace {
using namespace cat_test;
const Policy challenger{"hygon_dtk.hygon.movement.cat.interleaved"};

struct PairCase {
  Storage a, b, out;
  Cat::Args args;

  PairCase(Device device, std::size_t h, std::size_t t, std::size_t w, unsigned offset,
           bool interleaved = true)
      : a(2 * h * t * w), b(4 * h * t * w), out(4 * h * t * w),
        args{{Tensor(a.at(16), {1, h, t, w}, DataType::kBFloat16, device),
              Tensor(b.at(offset), {1, h, t, w}, DataType::kBFloat16, device,
                     {std::ptrdiff_t(2 * h * t * w),
                      std::ptrdiff_t(2 * w * (interleaved ? 1 : t)),
                      std::ptrdiff_t(2 * w * (interleaved ? h : 1)), 1})},
             Tensor(out.at(16), {1, h, t, 2 * w}, DataType::kBFloat16, device)} {
    // Exercise all 65536 BF16 encodings, including signaling NaN payloads.
    for (std::size_t i = 0; i < h * t * w; ++i) {
      const auto row = i / w, col = i % w;
      const auto src = interleaved ? (row % t) * h + row / t : row;
      const std::uint16_t x = i, y = i * 37 + offset;
      std::memcpy(a.bytes.data() + 16 + 2 * i, &x, 2);
      std::memcpy(b.bytes.data() + offset + 2 * (2 * src * w + col), &y, 2);
    }
    a.upload();
    b.upload();
    out.upload();
    // Reassemble each output row independently from the physical inputs.
    for (std::size_t i = 0; i < h * t; ++i) {
      auto *dst = out.bytes.data() + 16 + 4 * i * w;
      const auto src = interleaved ? (i % t) * h + i / t : i;
      std::memcpy(dst, a.bytes.data() + 16 + 2 * i * w, 2 * w);
      std::memcpy(dst + 2 * w, b.bytes.data() + offset + 4 * src * w, 2 * w);
    }
  }

  void verify(const Context &ctx) const {
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    a.verify();
    b.verify();
    out.verify();
  }
};

void regression(Context ctx, std::size_t h, std::size_t t, std::size_t w) {
  auto &r = sdk::global_registry();
  PairCase first(ctx.device, h, t, w, 16), next(ctx.device, h, t, w, 32);
  PairCase skew(ctx.device, h, t, w, 18), sliced(ctx.device, h, t, w, 16, false);
  const auto &a = first.args;
  require(r.can_replace<Cat>(ctx, a, {-1}, challenger, true), "candidate unavailable");
  auto plan = r.prepare<Cat>(ctx, a, {-1}, challenger);
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(), "wrong resource policy");
  require(!r.can_prepare<Cat>(Context(ctx.device), a, {-1}, challenger), "missing stream");
  require(!r.can_prepare<Cat>(ctx, sliced.args, {-1}, challenger), "ordinary slice");
  require(!r.can_prepare<Cat>(ctx, skew.args, {-1}, challenger), "misaligned right");
  plan.run(ctx, a);
  first.verify(ctx);
  Stream other;
  ctx.stream = other.handle;
  plan.run(ctx, next.args);
  next.verify(ctx);
  require(!plan.run_if_supported(ctx, skew.args, {-1}), "misaligned rebind");
  require(!plan.run_if_supported(ctx, sliced.args, {-1}), "stride change");
  require(!plan.run_if_supported(ctx, a, {2}), "axis change");
  const Tensor overlap(first.b.at(16), {1, h, t, 2 * w}, DataType::kBFloat16, ctx.device);
  require(!plan.run_if_supported(ctx, {a.inputs, overlap}, {-1}), "overlap");
  for (auto *p : {&skew, &sliced}) {
    functional::cat_args(ctx, p->args, {-1});
    p->verify(ctx);
  }
  for (auto use : {sdk::Use::Immediate, sdk::Use::Retained, sdk::Use::Cached}) {
    auto old = r.prepare_for<Cat>(ctx, a, {-1}, use);
    require(old.provider_id() == std::string("hygon.dtk.cat:") + Cat::hash, "unexpected default");
    old.run(ctx, skew.args);
    skew.verify(ctx);
  }
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 2, "usage: interleaved ordinal");
  const int ordinal = std::stoi(argv[1]);
  checked(cudaSetDevice(ordinal));
  Stream stream;
  Context ctx(Device(Device::Type::kHygon, ordinal));
  ctx.stream = stream.handle;
  regression(ctx, 4, 316, 128);
  regression(ctx, 32, 681, 64);
  regression(ctx, 7, 333, 32);
  PairCase tail(ctx.device, 7, 257, 63, 16);
  require(!sdk::global_registry().can_prepare<Cat>(ctx, tail.args, {3}, challenger), "odd width");
  functional::cat_args(ctx, tail.args, {3});
  tail.verify(ctx);
  std::cout << "PASS interleaved, rebind, policy, fallback and guards\n";
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
