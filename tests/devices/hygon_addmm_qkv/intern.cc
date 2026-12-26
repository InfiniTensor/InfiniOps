// InternVL vision linears. Compare all BF16 words with the plugin's
// materialized Gemm + Add path, including the final one-row BLAS tile.
#include "reference.h"

#include <infini/ops/contracts/add.h>
#include <infini/ops/contracts/addmm.h>
#include <infini/ops/contracts/gemm.h>

namespace {
using namespace infini::ops;
using namespace infini::ops::contracts;
using qkv_test::Word;
using qkv_test::rn;
namespace rt = infini::rt::runtime;
constexpr auto bf = DataType::kBFloat16;
constexpr std::size_t m = 1025, pad = 32;
constexpr Word guard = 0x5a5a;

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}
void check(rt::Error error) { require(error == rt::kSuccess, "InfiniRT operation failed"); }

struct Buffer {
  Word *ptr = nullptr;
  std::vector<Word> host;
  explicit Buffer(std::size_t count) : host(count + 2 * pad, guard) {
    check(rt::Malloc(&ptr, bytes()));
  }
  ~Buffer() { rt::Free(ptr); }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
  std::size_t bytes() const { return host.size() * sizeof(Word); }
  void upload() {
    check(rt::Memcpy(ptr, host.data(), bytes(), rt::kMemcpyHostToDevice));
    // A nonblocking consumer stream need not wait for default-stream staging.
    check(rt::StreamSynchronize(nullptr));
  }
  std::vector<Word> read() const {
    std::vector<Word> actual(host.size());
    check(rt::Memcpy(actual.data(), ptr, bytes(), rt::kMemcpyDeviceToHost));
    return actual;
  }
  void verify() const { require(read() == host, "input or guard modified"); }
};

void exercise(Context first, Context second, std::size_t n, std::size_t k) {
  const auto &reg = sdk::global_registry();
  const auto dev = first.device;
  Buffer x(m * k), w(n * k), b(n), product(m * n), ref(m * n), out(m * n);
  const auto bind = [&](std::size_t offset) -> Addmm::Args {
    return {{b.ptr + offset, {n}, bf, dev}, {x.ptr + offset, {m, k}, bf, dev},
            {w.ptr + offset, {k, n}, bf, dev, {1, Tensor::Stride(k)}},
            {out.ptr + offset, {m, n}, bf, dev}};
  };
  const auto args = bind(pad);
  auto plan = reg.prepare<Addmm>(first, args, {});
  require(plan.provider_id() == "hygon.dtk.addmm.vision.bf16", "wrong vision provider");
  require(!plan.workspace_size_in_bytes(), "unexpected workspace");
  for (auto attr : {Addmm::Attrs{0, 1}, Addmm::Attrs{1, 0}, Addmm::Attrs{2, 1},
                    Addmm::Attrs{1, 1, true}})
    require(!reg.can_prepare<Addmm>(first, args, attr, {"hygon.dtk.addmm.vision.bf16"}) &&
            !plan.run_if_supported(first, args, attr), "accepted changed attributes");
  for (auto p : {x.ptr + pad, w.ptr + pad + 8, b.ptr + pad}) {
    auto alias = args;
    alias.out.data() = p;
    require(!plan.run_if_supported(first, alias, {}), "accepted overlapping output");
  }
  // Both views must fit the same allocation, including the shifted view.
  Buffer shared(std::max(m, n) * k + 8);
  for (std::size_t offset : {0, 8}) {
    auto alias = args;
    alias.input.data() = shared.ptr + pad;
    alias.other.data() = shared.ptr + pad + offset;
    require(!reg.can_prepare<Addmm>(first, alias, {}) &&
            !plan.run_if_supported(first, alias, {}), "accepted shared matrix storage");
    std::swap(alias.input.data(), alias.other.data());
    require(!reg.can_prepare<Addmm>(first, alias, {}) &&
            !plan.run_if_supported(first, alias, {}), "accepted reversed shared storage");
    for (auto *ptr : {x.ptr, w.ptr}) {
      auto shared_bias = args;
      shared_bias.bias.data() = ptr + pad + offset;
      require(!reg.can_prepare<Addmm>(first, shared_bias, {}) &&
              !plan.run_if_supported(first, shared_bias, {}), "accepted shared bias");
    }
  }
  for (int i = 0; i < 4; ++i) {
    auto bad = args;
    Tensor *tensors[] = {&bad.input, &bad.other, &bad.out, &bad.bias};
    auto &ptr = tensors[i]->data();
    ptr = static_cast<char *>(ptr) + (i == 3 ? 1 : 2);
    require(!plan.run_if_supported(first, bad, {}), "accepted misaligned binding");
  }
  const Addmm::Args normal{args.bias, args.input, Tensor(w.ptr + pad, {k, n}, bf, dev), args.out};
  require(!reg.can_prepare<Addmm>(first, normal, {}), "intercepted non-transposed input");

  std::uint32_t state = 7331;
  for (int pass = 0; pass < 6; ++pass) {
    auto ctx = pass % 2 ? second : first;
    if (pass == 5) ctx.stream = nullptr;
    const std::size_t offset = pad - (pass % 3) * 8;
    const auto a = bind(offset);
    const auto fill = [&](Buffer &buf, std::size_t count) {
      std::fill(buf.host.begin(), buf.host.end(), guard);
      for (std::size_t i = offset; i < offset + count; ++i) {
        state = state * 1664525u + 1013904223u;
        buf.host[i] = pass < 2 ? 0 : Word((state & 0x8000) |
            ((116 + (state >> 20) % 23) << 7) | ((state >> 8) & 127));
      }
    };
    fill(x, m * k);
    fill(w, n * k);
    fill(b, n);
    if (pass < 2) {
      // Dot = 1 + 2^-8 rounds to 1 (ties to even). Subtracting 1
      // before materialization would instead yield exactly 2^-8.
      for (std::size_t i = 0; i < m; ++i) {
        x.host[offset + i * k] = rn(1);
        x.host[offset + i * k + k - 1] = rn(1.f / 16);
      }
      for (std::size_t j = 0; j < n; ++j) {
        w.host[offset + j * k] = rn(1);
        w.host[offset + j * k + k - 1] = rn(1.f / 16);
        b.host[offset + j] = rn(-1);
      }
      if (pass == 1) {
        constexpr Word special[] = {0, 0x8000, 1, 0x8001, 0x0080, 0x7f7f,
                                    0x7f80, 0xff80, 0x7fc1, 0xffc2, 0x7f81, 0xff81};
        std::size_t i = 0;
        for (auto value : special) {
          x.host[offset + i * k] = w.host[offset + i * k] = b.host[offset + 16 + i] = value;
          ++i;
        }
      }
    }
    for (auto *buf : {&x, &w, &b, &product, &ref, &out}) buf->upload();
    const Tensor tmp(product.ptr + offset, {m, n}, bf, dev);
    const Gemm::Args g{a.input, a.other, tmp};
    const Add::Args d{tmp, a.bias, Tensor(ref.ptr + offset, {m, n}, bf, dev)};
    auto mul = reg.prepare<Gemm>(ctx, g, {});
    auto plus = reg.prepare<Add>(ctx, d, {});
    require(mul.provider_id() == std::string("pilot.hygon.gemm.0:") + Gemm::hash &&
            plus.provider_id() == std::string("pilot.hygon.add.0:") + Add::hash, "wrong reference");
    mul.run(ctx, g);
    plus.run(ctx, d);
    plan.run(ctx, a);
    check(rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)));
    x.verify();
    w.verify();
    b.verify();
    const auto expected = ref.read(), actual = out.read(), dots = product.read();
    std::size_t wrong = 0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
      if (i < offset || i >= offset + m * n)
        require(expected[i] == guard && actual[i] == guard && dots[i] == guard, "guard overwritten");
      else if (!pass)
        require(dots[i] == rn(1) && expected[i] == 0, "incorrect rounding point");
      if (expected[i] != actual[i] && ++wrong <= 4)
        std::cout << "difference at " << (i - offset) / n << ',' << (i - offset) % n
                  << " expected=" << expected[i] << " actual=" << actual[i] << std::endl;
    }
    std::cout << plan.provider_id() << " M,N,K=" << m << ',' << n << ',' << k
              << " pass=" << pass << " words=" << m * n << " wrong=" << wrong << std::endl;
    require(!wrong, "projection mismatch");
  }
}
} // namespace

int main() try {
  infini::rt::set_runtime_device_type(Device::Type::kHygon);
  int devices = 0;
  check(rt::GetDeviceCount(&devices));
  require(devices == 1, "expected one visible device");
  check(rt::SetDevice(0));
  rt::Stream a{}, b{};
  check(rt::StreamCreate(&a));
  check(rt::StreamCreate(&b));
  Context first(Device(Device::Type::kHygon, 0)), second(first.device);
  first.stream = a;
  second.stream = b;
  exercise(first, second, 1024, 1024);
  exercise(first, second, 4096, 1024);
  exercise(first, second, 1024, 4096);
  check(rt::StreamDestroy(a));
  check(rt::StreamDestroy(b));
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
