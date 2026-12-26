#include <infini/ops/contracts/fused_qk_rms_norm.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::FusedQkRmsNorm;
using Word = std::uint16_t;
using Size = std::size_t;

struct Storage {
  std::vector<Word> host;
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};

  explicit Storage(Size count) : host(count + 16, 0xdead) {
    void *p = nullptr;
    check(mcMalloc(&p, host.size() * sizeof(Word)));
    ptr.reset(p);
  }
  Word *data() const { return static_cast<Word *>(ptr.get()); }
  void upload() const {
    check(mcMemcpy(data(), host.data(), host.size() * sizeof(Word), mcMemcpyHostToDevice));
  }
  void verify() const {
    std::vector<Word> actual(host.size());
    check(mcMemcpy(actual.data(), data(), host.size() * sizeof(Word), mcMemcpyDeviceToHost));
    require(actual == host, "unexpected BF16 value or modified padding");
  }
};

void run(const Context &ctx, Size q, Size k) {
  constexpr Size tokens = 3, width = 128;
  constexpr auto type = DataType::kBFloat16;
  const Size pitch = (q + 2 * k) * width;
  Storage packed(tokens * pitch), weights(2 * width);
  Storage qo(tokens * (q * width + 3)), ko(tokens * (k * width + 5));
  Stream stream;
  Context alternate(ctx.device);
  alternate.stream = stream.value;
  const auto args = [&](Size offset) {
    const auto view = [&](Word *p, Size heads, Size step) {
      return Tensor(p + offset, {tokens, heads, width}, type, ctx.device,
                    {static_cast<Tensor::Stride>(step), 128, 1});
    };
    return Op::Args{view(packed.data(), q, pitch),
                    view(packed.data() + q * width, k, pitch),
                    Tensor(weights.data() + offset, {width}, type, ctx.device),
                    Tensor(weights.data() + offset + width, {width}, type, ctx.device),
                    view(qo.data(), q, q * width + 3), view(ko.data(), k, k * width + 5)};
  };
  const auto &registry = sdk::global_registry();
  auto plan = registry.prepare<Op>(ctx, args(0), {0.f});
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  for (Size off : {0, 1}) {
    const auto a = args(off);
    const auto &live = off ? alternate : ctx;
    const Op::Args alias{a.q, a.kv, a.q_weight, a.kv_weight, a.q, a.kv_output};
    require(!registry.can_prepare<Op>(live, alias, {0.f}), "accepted input alias");
    bool rejected = false;
    try {
      plan.call(live, alias);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "accepted alias on rebind");

    for (auto *out : {&qo, &ko}) {
      std::fill(out->host.begin(), out->host.end(), 0xdead);
      out->upload();
    }
    for (Size j = 0; j < width; ++j) {
      weights.host[off + j] = j % 2 ? 0xbf80 : 0x3f80;
      weights.host[off + width + j] = j % 2 ? 0x4000 : 0xc000;
    }
    // With eps=0 the ordered FP32 sum for [0x3fa4, 127 x 0x3c54]
    // gives 0x3de9 in the small lanes. Pairwise summation can give 0x3de8.
    for (Size t = 0; t < tokens; ++t) {
      for (Size h = 0; h < q + k; ++h) {
        const bool key = h >= q;
        auto &out = key ? ko : qo;
        const Size row = off + t * (key ? k * width + 5 : q * width + 3)
                         + (key ? h - q : h) * width;
        for (Size j = 0; j < width; ++j) {
          const bool neg = (t + 3 * h + j / 3 + off) % 5 < 2;
          packed.host[off + t * pitch + h * width + j] =
              (j ? 0x3c54 : 0x3fa4) | (neg ? 0x8000 : 0);
          const Word magnitude = (j ? 0x3de9 : 0x4134) + (key ? 0x80 : 0);
          const bool negative = neg ^ key ^ bool(j % 2);
          out.host[row + j] = magnitude | (negative ? 0x8000 : 0);
        }
      }
    }
    packed.upload();
    weights.upload();
    plan.call(live, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(live.stream)));
    for (auto *buffer : {&packed, &weights, &qo, &ko})
      buffer->verify();
  }
  std::cout << plan.provider_id() << " Q" << q << " K" << k << " PASS\n";
}
} // namespace

int main() try {
  check(mcSetDevice(0));
  const Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  for (Size q : {8, 16, 40})
    for (Size k : {4, 8})
      run(Context(device), q, k);
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
