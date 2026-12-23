#include "lm_nvidia_fixture.h"
#ifdef TEST_EXTENDED_CUDA
#include <infini/ops/contracts/topk_softmax_shared_route.h>
#endif

using namespace lm_nvidia_test;

namespace {
#ifdef TEST_EXTENDED_CUDA
void check_controls(Stream &s) {
  using Op = contracts::TopkSoftmaxSharedRoute;
  Buffer<float> logits(s, 2), shared(s, 1), weights(s, 2);
  Buffer<int32_t> ids(s, 2), positions(s, 2);
  Op::Args args{logits.view({1,2}), std::nullopt, std::nullopt, shared.view({1,1}),
                weights.view({1,2}), ids.view({1,2}), positions.view({1,2})};
  Context ctx(args.gating_output.device());
  require(Op::validate(ctx, args, {}, true).supported, "valid routing controls rejected");
  require(!Op::validate(ctx, args, {false,0,-1.f,0.f}, true), "negative softcap accepted");
  require(!Op::validate(ctx, args, {false,0,0.f,-1.f}, true), "negative min_sum accepted");
}

void check_product(Stream &s, Handle &h) {
  Buffer<float> a(s, std::vector<float>{1,2,3,4,5,6}), b(s, std::vector<float>{1,0,0,1,2,3});
  Buffer<float> out(s, 8), next(s, 8);
  auto lhs = a.view({2,1,3});
  auto rhs = b.view({3,2});
  auto dst = out.strided({2,1,2}, {4,4,2});
  auto alt = next.strided({2,1,2}, {4,4,2});
  const auto config = configuration<Matmul>();
  auto plan = Matmul::Make(config, lhs, rhs, dst);
  require(plan->capture_safe(), "Matmul should be capturable");
  const std::vector<float> expected{7,0,11,0,16,0,23,0};
  next.upload(std::vector<float>(8));
  (*plan)(h, lhs, rhs, alt);
  require(next.download() == expected, "Matmul rebind and strides");
  out.upload(std::vector<float>(8));
  capture_and_replay(s, [&] { (*plan)(h, lhs, rhs, dst); },
    [&] { require(out.download() == std::vector<float>(8), "capture wrote output"); },
    [&] { require(out.download() == expected, "Matmul graph result"); });
}
#endif

#ifndef TEST_PAGED_ONLY
void check_routing(Stream &s, Handle &h) {
  constexpr int n = 256;
  Buffer<float> input(s, n), output(s, n);
  const auto run = [&](std::vector<float> scores, std::vector<int> winners) {
    input.upload(scores);
    output.poison();
    CloverCoreset::Call(h, configuration<CloverCoreset>(), input.view({1, n}),
                        size_t{1}, size_t{8}, 1.0, output.view({1, n}));
    const auto result = output.download();
    for (int i = 0; i < n; ++i) {
      const bool keep = std::find(winners.begin(), winners.end(), i) != winners.end();
      require(result[i] == (keep ? scores[i] : -INFINITY), "expert selection");
    }
  };
  run(std::vector<float>(n, -INFINITY), {});
  std::vector<float> x(n, 0);
  x[18] = x[253] = INFINITY;
  x[4] = NAN;
  run(x, {18, 253});
  x.assign(n, 0);
  std::fill_n(x.begin(), 7, 1.f);
  x[7] = 1.f + 0x1p-22f;
  x[8] = 1.f + 0x1p-23f;
  run(x, {0, 1, 2, 3, 4, 5, 7, 8});
  const auto expected = output.download();
  auto plan = CloverCoreset::Make(configuration<CloverCoreset>(), input.view({1, n}),
                                  size_t{1}, size_t{8}, 1.0, output.view({1, n}));
  try {
    plan->set_config(Config{});
    throw std::logic_error("prepared typed plan accepted a configuration update");
  } catch (const std::invalid_argument &) {}
  output.poison();
  (*plan)(h, input.view({1, n}), size_t{1}, size_t{8}, 1.0, output.view({1, n}));
  require(output.download() == expected, "rejected configuration changed the plan");
}

void check_mask(Stream &s, Handle &h) {
  const Tensor::Shape shape{1, 2, 1, 128};
  std::vector<float> x(256, NAN);
  std::fill_n(x.begin(), 128, 1.f);
  Buffer<__nv_bfloat16> q(s, std::vector<float>(256)), k(s, std::vector<float>(256)),
      v(s, x), out(s, 256);
  Buffer<int32_t> slots(s, std::vector<int32_t>{0});
  Buffer<int8_t> valid(s, std::vector<int8_t>{1, 0});
  Buffer<float> pool(s, std::vector<float>(128 * 128)), scalar(s, std::vector<float>{0});
  CloverLocalMemory::Call(h, configuration<CloverLocalMemory>(), q.view(shape), k.view(shape),
      v.view(shape), pool.view({1, 1, 128, 128}), slots.view({1}), valid.view({2}),
      scalar.view({1}), scalar.view({1}), scalar.view({1}), size_t{2}, out.view(shape));
  auto actual = out.download_floats();
  for (int i = 0; i < 128; ++i) require(actual[i] == .5f, "masked value leaked");
}

#endif
#if defined(TEST_PAGED_WRITE)
void check_prefill(Stream &s, Handle &h) {
  using Op = FlashAttnVarlenFunc;
  Buffer<__half> q(s, std::vector<float>(64)), k(s, std::vector<float>(64)),
      v(s, std::vector<float>(32, 2)), out(s, 32);
  Buffer<int32_t> offsets(s, std::vector<int32_t>{0, 1}), page(s, std::vector<int32_t>{0});
  const std::optional<Tensor> none, table{page.view({1, 1})};
  const auto apply = [&](const Config &config, double scale, bool query) {
    auto values = std::make_tuple(q.view({1, 1, 64}), k.view({1, 1, 1, 64}),
        v.view({1, 1, 1, 32}), offsets.view({2}), offsets.view({2}), none, table,
        int64_t{1}, int64_t{1}, 0.0, std::optional<double>{scale}, true,
        std::vector<int64_t>{-1, -1}, 0.0, false, false, out.view({1, 1, 32}), none, none);
    return std::apply([&](const auto &...args) {
      if (query) return Op::CanMake(config, args...);
      Op::Call(h, config, args...);
      return true;
    }, values);
  };
  Config cfg = Config::Automatic();
  require(apply(cfg, 1., true), "missing paged prefill");
  apply(cfg, 1., false);
  require(out.download_floats() == std::vector<float>(32, 2), "paged prefill");
  require(!apply(cfg, 3e38, true), "overflowing exponent scale");
  struct Mandatory : Config {
    bool requires_config_aware_provider() const override { return true; }
    std::unique_ptr<Config> Clone() const override { return std::make_unique<Mandatory>(*this); }
  } unsupported;
  unsupported.set_implementation_index(cfg.implementation_index());
  require(!apply(unsupported, 1., true), "ignored mandatory config");
  try {
    apply(unsupported, 1., false);
    throw std::logic_error("warm plan ignored mandatory config");
  } catch (const std::invalid_argument &) {}
}

void check_write(Stream &s, Handle &h) {
  Buffer<float> src(s, std::vector<float>(128, 3)), other(s, std::vector<float>(128, 4)),
      scale(s, std::vector<float>{1}), a(s, 128), b(s, 128);
  Buffer<int64_t> ids(s, std::vector<int64_t>{0, 1});
  auto plan = ReshapeAndCacheFlash::Make(configuration<ReshapeAndCacheFlash>(),
      src.view({2, 1, 64}), other.view({2, 1, 64}), ids.view({2}), scale.view({1}),
      scale.view({1}), std::string("auto"), a.view({1, 2, 1, 64}), b.view({1, 2, 1, 64}));
  (*plan)(h, other.view({2, 1, 64}), src.view({2, 1, 64}), ids.view({2}), scale.view({1}),
      scale.view({1}), std::string("auto"), a.view({1, 2, 1, 64}), b.view({1, 2, 1, 64}));
  require(a.download() == std::vector<float>(128, 4), "same layout rebind");
  try {
    (*plan)(h, src.strided({1, 1, 32}, {32, 32, 1}), other.strided({1, 1, 32}, {32, 32, 1}),
        ids.strided({1}, {1}), scale.view({1}), scale.view({1}), std::string("auto"),
        a.strided({1, 2, 1, 32}, {64, 32, 32, 1}), b.strided({1, 2, 1, 32}, {64, 32, 32, 1}));
    throw std::logic_error("prepared cache write accepted a different layout");
  } catch (const std::invalid_argument &) {}
  require(a.download() == std::vector<float>(128, 4), "rejected cache write changed output");

  Buffer<float> value(s, std::vector<float>(64, 2)), cache(s, 64);
  float host = 1;
  const Tensor foreign(&host, {1}, DataType::kFloat32, Device(Device::Type::kCpu));
  using Op = ReshapeAndCacheFlash;
  const auto cfg = configuration<Op>();
  const auto k = src.view({2,1,64}), v = value.view({2,1,32}), slots = ids.view({2});
  const auto kc = a.view({1,2,1,64}), vc = cache.view({1,2,1,32}), local = scale.view({1});
  auto write = Op::Make(cfg, k, v, slots, local, local, std::string("auto"), kc, vc);
  for (bool key : {true, false}) {
    auto ks = key ? foreign : local, vs = key ? local : foreign;
    require(!Op::CanMake(cfg, k, v, slots, ks, vs, std::string("auto"), kc, vc),
            "cache writer accepted foreign scale");
    try {
      (*write)(h, k, v, slots, ks, vs, std::string("auto"), kc, vc);
      throw std::logic_error("cache rebind accepted foreign scale");
    } catch (const std::invalid_argument &) {}
  }
  require(a.download() == std::vector<float>(128, 4), "foreign scale caused a write");
  (*write)(h, k, v, slots, local, local, std::string("auto"), kc, vc);
  require(cache.download() == std::vector<float>(64, 2), "valid cache rebind failed");
}
#endif
} // namespace

int main() {
  Stream s;
  Handle handle;
  handle.set_stream(s.value);
#ifdef TEST_EXTENDED_CUDA
  check_controls(s);
  check_product(s, handle);
#endif
#ifndef TEST_PAGED_ONLY
  check_routing(s, handle);
  check_mask(s, handle);
#endif
#if defined(TEST_PAGED_WRITE)
  check_write(s, handle);
  check_prefill(s, handle);
#endif
}
