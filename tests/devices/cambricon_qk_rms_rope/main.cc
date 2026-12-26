// Run against a Cambricon ATen SDK built with BANG kernels enabled.
#include "device.h"
#include <infini/ops/contracts/qk_rms_rope.h>

#include <cmath>
#include <cstring>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace cambricon_test;
using Op = contracts::QkRmsRope;
using Word = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t tokens = 129, width = 128;
constexpr float eps = 1.e-6f;

Word pack(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
float value(Word x) {
  std::uint32_t u = std::uint32_t(x) << 16;
  float result;
  std::memcpy(&result, &u, sizeof(u));
  return result;
}

struct Data {
  std::vector<Word> host;
  Buffer buffer;
  explicit Data(std::size_t size, int seed = 0)
      : host(size + 4, 0xc110), buffer(host.size() * sizeof(Word)) {
    if (seed)
      for (std::size_t i = 0; i < host.size(); ++i)
        host[i] = pack((int((i * seed + i / 23) % 257) - 128) / 128.f);
    buffer.put(host);
  }
  Word *at(int offset) { return static_cast<Word *>(buffer.data) + offset; }
  void check_data() const { require(buffer.get<Word>() == host, "input, output or guard changed"); }
};

struct Heads {
  std::size_t heads, pitch;
  Data x, w, out;
  Buffer stats;
  Heads(std::size_t h, std::size_t p, int seed)
      : heads(h), pitch(p), x(tokens * h * p, seed), w(width, seed + 3),
        out(tokens * h * width), stats((tokens * h + 2) * sizeof(float)) {
    std::vector<float> init(tokens * h + 2, -7.f);
    stats.put(init);
  }

  Tensor input(Device d, int shift) {
    return Tensor(x.at(shift), {tokens, heads, width}, bf, d,
                  {std::int64_t(heads * pitch), std::int64_t(pitch), 1});
  }
  Tensor inverse(Device d, int shift) {
    return Tensor(static_cast<float *>(stats.data) + shift, {tokens, heads}, DataType::kFloat32, d);
  }

  void verify(const Data &cosine, const Data &sine, int shift, bool offset) {
    x.check_data();
    w.check_data();
    auto inv = stats.get<float>();
    for (std::size_t i = 0; i < inv.size(); ++i)
      if (i < std::size_t(shift) || i >= shift + tokens * heads)
        require(inv[i] == -7.f, "saved scale guard");
    for (std::size_t row = 0; row < tokens * heads; ++row) {
      auto read = [&](int j) { return value(x.host[shift + row * pitch + j]); };
      double sum = 0;
      for (int j = 0; j < 128; ++j) sum += double(read(j)) * read(j);
      const float r = inv[shift + row];
      require(std::abs(r - 1. / std::sqrt(sum / width + eps)) < 1.e-5, "wrong RMS scale");
      // Test the affine and rotation rounding separately from the reduction.
      auto norm = [&](int j) {
        float u = read(j) * r, weight = value(w.host[shift + j]);
        return value(pack(offset ? u * (1.f + weight) : value(pack(u)) * weight));
      };
      for (int j = 0; j < 128; ++j) {
        const auto index = shift + row / heads * width + j;
        const float partner = j < 64 ? -norm(j + 64) : norm(j - 64);
        const float left = value(pack(norm(j) * value(cosine.host[index])));
        const float right = value(pack(partner * value(sine.host[index])));
        out.host[shift + row * width + j] = pack(left + right);
      }
    }
    out.check_data();
  }
};

struct Fixture {
  Heads q{32, 256, 31}, k{8, 128, 53};
  Data cosine{tokens * width, 43}, sine{tokens * width, 59};
  Op::Args args(Device d, int shift, bool alias = false) {
    return {q.input(d, shift), k.input(d, shift),
            Tensor(q.w.at(shift), {width}, bf, d), Tensor(k.w.at(shift), {width}, bf, d),
            Tensor(cosine.at(shift), {tokens, width}, bf, d),
            Tensor(sine.at(shift), {tokens, width}, bf, d),
            Tensor((alias ? q.x : q.out).at(shift), {tokens, q.heads, width}, bf, d),
            Tensor(k.out.at(shift), {tokens, k.heads, width}, bf, d),
            q.inverse(d, shift), k.inverse(d, shift)};
  }
};

void run(const sdk::Registry &registry, Device device, int mode) {
  Fixture first, second;
  Queue a, b;
  Context ctx(device);
  ctx.stream = a.value;
  auto plan = registry.prepare<Op>(ctx, first.args(device, 0), {eps, mode, 0});
  for (int shift : {0, 1}) {
    auto &data = shift ? second : first;
    ctx.stream = shift ? b.value : a.value;
    bool rejected = false;
    try {
      plan.validate_execution(ctx, data.args(device, shift, true));
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "rebound Q/output overlap");
    plan.call(ctx, data.args(device, shift));
    check(cnrtQueueSync(static_cast<cnrtQueue_t>(ctx.stream)));
    data.cosine.check_data();
    data.sine.check_data();
    data.q.verify(data.cosine, data.sine, shift, mode);
    data.k.verify(data.cosine, data.sine, shift, mode);
  }
}
} // namespace

int main() {
  use_isolated_card();
  Device device(Device::Type::kCambricon, 0);
  infini::rt::set_runtime_device_type(device.type());
  for (int mode : {0, 1}) run(sdk::global_registry(), device, mode);
  std::cout << "Cambricon QK RMS RoPE passed\n";
  return 0;
}
