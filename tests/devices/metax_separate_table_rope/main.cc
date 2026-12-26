#include <infini/ops/contracts/copy.h>
#include <infini/ops/contracts/separate_table_rope.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string_view>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Rope = contracts::SeparateTableRope;
using Copy = contracts::Copy;
using Word = std::uint16_t;

Word bf16(float x) {
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

float decode(Word bits) {
  const std::uint32_t u = std::uint32_t(bits) << 16;
  float x;
  std::memcpy(&x, &u, sizeof(x));
  return x;
}

template<class T>
struct Array {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  explicit Array(std::size_t size) : host(size) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    ptr.reset(p);
  }
  std::size_t bytes() const { return host.size() * sizeof(T); }
  T *data() const { return static_cast<T *>(ptr.get()); }
  void upload() { check(mcMemcpy(data(), host.data(), bytes(), mcMemcpyHostToDevice)); }
  void verify(const char *message) const {
    std::vector<T> actual(host.size());
    check(mcMemcpy(actual.data(), data(), bytes(), mcMemcpyDeviceToHost));
    require(std::memcmp(actual.data(), host.data(), bytes()) == 0, message);
  }
};

// Compare the K view of [sequence, 3, heads, width] with a same-stream
// Copy followed by the same operator on contiguous storage.
void run(const Context &prepare, const Context &ctx, std::size_t n, std::size_t width,
         bool neox, bool measure) {
  constexpr std::size_t heads = 16;
  constexpr auto type = DataType::kBFloat16;
  const auto row = heads * width, half = width / 2, count = n * row;
  Array<Word> qkv(3 * count), dense(count), a(count + 16), b(count + 16);
  Array<std::int64_t> ids(n);
  Array<float> sine(n * half), cosine(n * half);
  for (std::size_t i = 0; i < qkv.host.size(); ++i)
    qkv.host[i] = bf16((int((i * 17) % 251) - 125) / 32.f);
  // Exercise signed zero, maximum finite values and both signs of infinity.
  const Word special[] = {0, 0x8000, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x0080, 0x8080};
  for (std::size_t i = 0; i < 8; ++i)
    qkv.host[row + 2 * i] = special[i];
  for (std::size_t t = 0; t < n; ++t) {
    ids.host[t] = n - 1 - t;
    for (std::size_t j = 0; j < half; ++j) {
      sine.host[t * half + j] = (t + j) % 2 ? 0.5f : -0.5f;
      cosine.host[t * half + j] = (t + j) % 3 ? 0.75f : -0.75f;
    }
  }
  qkv.upload();
  ids.upload();
  sine.upload();
  cosine.upload();
  dense.upload();
  for (auto *out : {&a, &b}) {
    std::fill(out->host.begin(), out->host.end(), 0xdead);
    out->upload();
  }

  const auto &d = ctx.device;
  const Tensor::Shape shape{n, heads, width};
  const Tensor x(qkv.data() + row, shape, type, d,
                 {static_cast<Tensor::Stride>(3 * row), static_cast<Tensor::Stride>(width), 1});
  const Tensor tmp(dense.data(), shape, type, d);
  const Tensor index(ids.data(), {n}, DataType::kInt64, d);
  const Tensor s(sine.data(), {n, half}, DataType::kFloat32, d);
  const Tensor c(cosine.data(), {n, half}, DataType::kFloat32, d);
  const Copy::Args copy{x, tmp};
  const Rope::Args strided{x, index, s, c, Tensor(a.data() + 8, shape, type, d)};
  const Rope::Args packed{tmp, index, s, c, Tensor(b.data() + 8, shape, type, d)};
  const auto &registry = sdk::global_registry();
  require(!registry.can_prepare<Rope>(prepare, {x, index, s, c, x}, {neox}), "accepted alias");
  auto convert = registry.prepare<Copy>(prepare, copy, {true});
  auto direct = registry.prepare<Rope>(prepare, strided, {neox});
  auto contiguous = registry.prepare<Rope>(prepare, packed, {neox});
  require(direct.provider_id() == "metax_maca.metax.position.separate_table_rope.native" &&
          contiguous.provider_id() == direct.provider_id(), "unexpected provider");
  std::cout << "CASE " << width << ' ' << n << ' ' << neox << ' ' << direct.provider_id()
            << ' ' << convert.provider_id() << std::endl;
  const auto call = [&](bool materialize) {
    if (materialize) {
      convert.call(ctx, copy);
      contiguous.call(ctx, packed);
    } else {
      direct.call(ctx, strided);
    }
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  };
  call(false);
  call(true);

  // Use dyadic coefficients so both products are exactly representable.
  // Compute one output coordinate at a time, independently of pair traversal.
  for (std::size_t i = 0; i < count; ++i) {
    const auto t = i / row, lane = i % width;
    const bool second = neox ? lane >= half : lane % 2;
    const auto delta = neox ? half : 1;
    const auto k = (3 * t + 1) * row + i % row;
    const auto phase = ids.host[t] * half + (neox ? lane % half : lane / 2);
    dense.host[i] = qkv.host[k];
    const float u = decode(qkv.host[k]) * cosine.host[phase];
    const float v = decode(qkv.host[second ? k - delta : k + delta]) * sine.host[phase];
    a.host[i + 8] = b.host[i + 8] = bf16(second ? u + v : u - v);
  }
  a.verify("strided output or guard");
  b.verify("contiguous output or guard");
  dense.verify("copy");
  qkv.verify("QKV modified");
  ids.verify("positions modified");
  sine.verify("sine modified");
  cosine.verify("cosine modified");
  std::cout << "BITS " << count << " PASS\n";
  if (!measure) return;

  for (int i = -6; i < 15; ++i) {
    double us[2];
    for (int j : {0, 1}) {
      const int arm = (i + 6 + j) % 2;
      const auto start = std::chrono::steady_clock::now();
      call(arm != 0);
      us[arm] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }
    if (i >= 0)
      std::cout << "PAIR direct_" << width << '_' << n << ' ' << i << ' ' << us[0] << ' ' << us[1] << '\n';
  }
}
} // namespace

int main(int argc, char **argv) {
  try {
    const bool measure = argc == 2 && std::string_view(argv[1]) == "--measure";
    require(argc == 1 || measure, "usage: metax_separate_table_rope [--measure]");
    int count = 0;
    check(mcGetDeviceCount(&count));
    require(count == 1, "expose exactly one MACA device");
    infini::rt::set_runtime_device_type(Device::Type::kMetax);
    check(mcSetDevice(0));
    Stream first, second;
    Context a(Device(Device::Type::kMetax, 0)), b(a.device);
    a.stream = first.value;
    b.stream = second.value;
    for (unsigned width : {72, 128}) {
      run(a, b, 17, width, false, false);
      run(a, b, 19, width, true, false);
      if (measure)
        for (unsigned n : {256, 288, 440, 560, 748, 768})
          run(a, b, n, width, true, true);
    }
    std::cout << "PASS MetaX SeparateTableRope\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
