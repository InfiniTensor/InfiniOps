#include <infini/ops/contracts/cast.h>
#include <infini/ops/contracts/copy.h>
#include "../ascend_common/device_fixture.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <optional>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Args = contracts::Cast::Args;
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;
const Policy mixed{"ascend_vector.ascend.conversion.cast.mixed"};
const Policy original{std::string("pilot.ascend.cast.0:") + contracts::Cast::hash};
const Policy copy{std::string("pilot.ascend.copy.0:") + contracts::Copy::hash};

struct Storage {
  struct Free { void operator()(void *p) const { rt::Free(p); } };
  std::unique_ptr<void, Free> data;
  explicit Storage(size_t bytes) {
    void *p = nullptr;
    check(rt::Malloc(&p, bytes), "allocate");
    data.reset(p);
  }
  void upload(const std::vector<uint8_t> &v) {
    check(rt::Memcpy(data.get(), v.data(), v.size(), rt::kMemcpyHostToDevice), "upload");
  }
  std::vector<uint8_t> read(size_t bytes) const {
    std::vector<uint8_t> v(bytes);
    check(rt::Memcpy(v.data(), data.get(), bytes, rt::kMemcpyDeviceToHost), "download");
    return v;
  }
};

void sync(const Context &c) {
  check(rt::StreamSynchronize(static_cast<rt::Stream>(c.stream)), "finish Cast");
}

struct Matrix {
  size_t batch, rows, cols;
  size_t count() const { return batch * rows * cols; }
  Tensor view(void *p, DataType t, Device dev, bool transposed) const {
    Tensor::Shape shape{rows, cols};
    Tensor::Strides strides = transposed ? Tensor::Strides{1, ptrdiff_t(rows)}
                                        : Tensor::Strides{ptrdiff_t(cols), 1};
    if (batch > 1) {
      shape = {1, batch, rows, cols};
      strides = {ptrdiff_t(count()), ptrdiff_t(rows * cols), strides[0], strides[1]};
    }
    return Tensor(p, shape, t, dev, strides);
  }
};

// Treat the discarded half-word as a remainder. Round a tie to the even
// neighbour. NaN payloads are unspecified, but NaNs must remain NaNs.
uint32_t reference(uint32_t bits, bool widen) {
  if (widen) return bits << 16;
  if ((bits & 0x7fffffff) > 0x7f800000) return 0x7fc0;
  auto hi = bits >> 16, lo = bits & 65535;
  return hi + (lo > 32768 || (lo == 32768 && hi % 2));
}

struct Sample {
  Matrix m;
  bool widen, tx, ty;
  size_t offset, xs, ys;
  std::vector<uint8_t> host;
  Storage x, y;
  Args args;
  Sample(const Context &c, Matrix dims, bool up, bool src, bool dst, size_t skip = 32)
      : m(dims), widen(up), tx(src), ty(dst), offset(skip), xs(up ? 2 : 4), ys(6 - xs),
        host(skip + m.count() * xs + 64, 0xa5), x(host.size()), y(skip + m.count() * ys + 64),
        args{m.view(static_cast<uint8_t *>(x.data.get()) + skip, up ? bf : fp, c.device, tx),
             m.view(static_cast<uint8_t *>(y.data.get()) + skip, up ? fp : bf, c.device, ty)} {
    constexpr uint32_t edges[] = {0, 0x80000000, 1, 0xffff, 0x8000, 0x18000, 0x7fffff, 0x80800000,
        0x3f807fff, 0x3f808000, 0x3f808001, 0xbf818000, 0x7f7fffff, 0xff7fffff,
        0x7f800000, 0xff800000, 0x7f800001, 0xffc00031};
    for (size_t i = 0; i < m.count(); ++i) {
      uint32_t bits = uint32_t(i + skip) * 2654435769u;
      if (!up && i < std::size(edges)) bits = edges[i];
      if (!up && i >= 65536 && i < 131072) bits = (i << 16) | 0x8000;
      std::memcpy(host.data() + skip + i * xs, &bits, xs);
    }
    x.upload(host);
    reset();
  }
  void reset() { y.upload(std::vector<uint8_t>(offset + m.count() * ys + 64, 0xa5)); }
  void verify(const Context &c) const {
    sync(c);
    require(x.read(host.size()) == host, "input changed");
    const auto v = y.read(offset + m.count() * ys + 64);
    for (size_t i = 0; i < v.size(); ++i)
      if (i < offset || i >= v.size() - 64) require(v[i] == 0xa5, "guard overwritten");
    size_t errors = 0;
    for (size_t b = 0; b < m.batch; ++b)
      for (size_t r = 0; r < m.rows; ++r)
        for (size_t col = 0; col < m.cols; ++col) {
          auto index = [&](bool t) {
            return b * m.rows * m.cols + (t ? col * m.rows + r : r * m.cols + col);
          };
          uint32_t raw = 0, actual = 0;
          std::memcpy(&raw, host.data() + offset + xs * index(tx), xs);
          std::memcpy(&actual, v.data() + offset + ys * index(ty), ys);
          uint32_t expected = reference(raw, widen);
          auto nan = [&](uint32_t u) {
            return widen ? (u & 0x7fffffff) > 0x7f800000 : (u & 0x7fff) > 0x7f80;
          };
          if (expected != actual && !(nan(expected) && nan(actual)) && ++errors <= 5)
            std::cerr << "input=" << std::hex << raw << " expected=" << expected
                      << " got=" << actual << std::dec << '\n';
        }
    if (errors) throw std::runtime_error("mismatched values: " + std::to_string(errors));
  }
};

void protocol(const Context &c) {
  for (Matrix m : {Matrix{1,1,1}, Matrix{1,3,5}, Matrix{2,15,17}, Matrix{3,63,127},
                   Matrix{1,96,128}, Matrix{2,97,129}, Matrix{2,257,49},
                   Matrix{1,8193,1}, Matrix{1,1,8191}, Matrix{1,2,65535}})
    for (bool up : {false, true})
      for (int layout = 0; layout < 4; ++layout) {
        Sample a(c, m, up, layout & 1, layout & 2, 4);
        auto plan = functional::prepare_cast_args(c, a.args);
        plan.run(c, a.args);
        a.verify(c);
      }

  Stream stream;
  Context other(c.device);
  other.stream = stream.value;
  Matrix m{2,67,137};
  Sample a(c, m, false, true, false, 4), b(c, m, false, true, false, 8);
  auto plan = functional::prepare_cast_args(c, a.args, {}, mixed);
  // Order a producer and consumer on the supplied stream, then rebind
  // both pointers before synchronizing the first call.
  Storage producer(a.host.size()), snapshot(a.offset + m.count() * a.ys + 64);
  a.host[a.offset + 3] = 0x40;
  producer.upload(a.host);
  auto queue = static_cast<rt::Stream>(c.stream);
  check(rt::MemcpyAsync(a.x.data.get(), producer.data.get(), a.host.size(),
                        rt::kMemcpyDeviceToDevice, queue), "producer");
  plan.run(c, a.args);
  const size_t bytes = a.offset + m.count() * a.ys + 64;
  check(rt::MemcpyAsync(snapshot.data.get(), a.y.data.get(), bytes,
                        rt::kMemcpyDeviceToDevice, queue), "consumer");
  plan.run(c, b.args);
  a.verify(c);
  b.verify(c);
  require(snapshot.read(bytes) == a.y.read(bytes), "stream ordering");
  a.reset();
  plan.run(other, a.args);
  a.verify(other);

  auto reject = [&](const Context &ctx, Args args) {
    bool failed = false;
    try { plan.run(ctx, args); } catch (const std::invalid_argument &) { failed = true; }
    require(failed, "invalid rebind submitted");
  };
  auto &x = a.args.input;
  auto &y = a.args.out;
  auto bad = a.args;
  bad.out.data() = static_cast<uint8_t *>(bad.input.data()) + 2;
  reject(c, bad);
  reject(Context(c.device), a.args);
  reject(c, {m.view(b.args.input.data(), fp, c.device, false), y});
  auto unsupported = [&](const Args &args) {
    require(!functional::can_prepare_cast(c, args, {}, mixed), "invalid support");
  };
  unsupported(bad);
  Args padded{Tensor(x.data(), {2,3}, fp, c.device, {4,1}),
              Tensor(y.data(), {2,3}, bf, c.device, {4,1})};
  require(!functional::can_prepare_cast(c, padded, {}, original), "padded view flattened");
  require(!functional::can_prepare_cast(c, a.args, {}, original), "wrong physical order");
  unsupported(padded);
  unsupported({x, Tensor(y.data(), {2,2}, bf, c.device)});
  unsupported({x, Tensor(y.data(), {2,67,137}, bf, c.device, {1,1,1})});
  unsupported({x, Tensor(y.data(), y.shape(), DataType::kFloat16, c.device)});
  unsupported({x, Tensor(y.data(), {m.count()}, bf, c.device)});
  unsupported({Tensor(x.data(), {3,5}, fp, c.device, {6,1}),
               Tensor(y.data(), {3,5}, bf, c.device)});
  unsupported({Tensor(x.data(), {3,5}, fp, c.device, {0,1}),
               Tensor(y.data(), {3,5}, bf, c.device)});
  unsupported({Tensor(nullptr, {2,65536}, fp, c.device, {1,2}),
               Tensor(nullptr, {2,65536}, bf, c.device)});
  unsupported({Tensor(nullptr, {size_t(1) << 31}, fp, c.device),
               Tensor(nullptr, {size_t(1) << 31}, bf, c.device)});
  a.verify(other);
  b.verify(c);

  Args empty{Tensor(nullptr, {0}, fp, c.device), Tensor(nullptr, {0,2}, bf, c.device)};
  unsupported(empty);
  auto fallback = functional::prepare_cast_args(c, empty);
  require(fallback.provider_id() == original.provider_id, "empty Cast lost its default");
  fallback.run(c, empty);
  Sample flat(c, {1,17,129}, true, false, false);
  Args reshape{flat.args.input, Tensor(flat.args.out.data(), {17*129}, fp, c.device)};
  functional::prepare_cast_args(c, reshape, {}, original).run(c, reshape);
  flat.verify(c);
  // More than one transposition can still be a common permutation.
  // Nontrivial physical order with natural (but not DMA-block) alignment.
  Sample first(c, {1,3,10}, true, false, false, 4);
  Sample second(c, {1,3,10}, true, false, false, 12);
  auto permute = [&](Sample &s) {
    return Args{Tensor(s.args.input.data(), {2,3,5}, bf, c.device, {1,10,2}),
                Tensor(s.args.out.data(), {2,3,5}, fp, c.device, {1,10,2})};
  };
  auto packed = functional::prepare_cast_args(c, permute(first), {}, original);
  packed.run(c, permute(first));
  packed.run(c, permute(second));
  first.verify(c);
  second.verify(c);
  unsupported(permute(first));
  std::cout << "PASS 80 boundary cases, reshape, rebinding, rejection and empty fallback" << std::endl;
}

// Use the original dense Cast directly when physical order matches. For
// a transpose, place the original Copy on the smaller BF16 side of Cast.
void workload(const Context &c, Matrix m, bool up, bool tx, bool ty, bool baseline) {
  Sample s(c, m, up, tx, ty);
  std::cout << "CASE " << m.batch << 'x' << m.rows << 'x' << m.cols
            << (up ? " up " : " down ") << (tx ? 'T' : 'N') << (ty ? 'T' : 'N') << std::endl;
  const bool transpose = tx != ty;
  Storage temp(transpose ? m.count() * 2 : 32);
  Matrix in = tx ? Matrix{m.batch, m.cols, m.rows} : m;
  Matrix out = ty ? Matrix{m.batch, m.cols, m.rows} : m;
  Args a{transpose && up ? out.view(temp.data.get(), bf, c.device, false) :
             in.view(s.args.input.data(), up ? bf : fp, c.device, false),
         transpose && !up ? in.view(temp.data.get(), bf, c.device, false) :
             out.view(s.args.out.data(), up ? fp : bf, c.device, false)};
  std::optional<functional::CopyPlan> pack;
  std::optional<contracts::Copy::Args> buffers;
  if (transpose) {
    buffers.emplace(contracts::Copy::Args{
        out.view(up ? s.args.input.data() : temp.data.get(), bf, c.device, true),
        out.view(up ? temp.data.get() : s.args.out.data(), bf, c.device, false)});
    pack.emplace(functional::prepare_copy_args(c, *buffers, {true}, copy));
    require(pack->provider_id() == copy.provider_id, "wrong Copy route");
  }
  auto old = functional::prepare_cast_args(c, a, {}, original);
  require(old.provider_id() == original.provider_id, "wrong baseline route");
  auto run_old = [&] {
    if (pack && up) pack->run(c, *buffers);
    old.run(c, a);
    if (pack && !up) pack->run(c, *buffers);
  };
  run_old();
  s.verify(c);
  std::cout << "PASS original " << (transpose ? "Cast+Copy" : "Cast") << std::endl;
  if (baseline) return;
  s.reset();
  const auto &route = transpose ? mixed : original;
  auto plan = functional::prepare_cast_args(c, s.args, {}, route);
  require(plan.provider_id() == route.provider_id && !plan.workspace_size_in_bytes() &&
          !plan.capture_safe(), "wrong candidate plan");
  auto automatic = functional::prepare_cast_args(c, s.args);
  require(automatic.provider_id() == route.provider_id, "wrong default");
  auto run_new = [&] { plan.run(c, s.args); };
  run_new();
  s.verify(c);
  std::cout << "PASS default=" << automatic.provider_id() << " explicit=" << plan.provider_id() << '\n';
  auto measure = [&](auto run) {
    constexpr int repeats = 20;
    auto t = std::chrono::steady_clock::now();
    for (int j = 0; j < repeats; ++j) run();
    sync(c);
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / repeats;
  };
  for (int i = -3; i < 17; ++i) {
    double x, y;
    if (i % 2) { x = measure(run_old); y = measure(run_new); }
    else { y = measure(run_new); x = measure(run_old); }
    if (i >= 0) std::cout << "us " << i << ' ' << x << ' ' << y << '\n';
  }
  s.verify(c);
}
} // namespace

int main(int argc, char **argv) try {
  require(argc == 3, "usage: ascend_cast isolated-index baseline|compare");
  Context c(select_device(std::stoi(argv[1])));
  Stream stream;
  c.stream = stream.value;
  const bool baseline = std::string(argv[2]) == "baseline";
  require(baseline || std::string(argv[2]) == "compare", "unknown mode");
  std::cout << original.provider_id << ' ' << copy.provider_id << std::endl;
  if (!baseline) protocol(c);
  for (Matrix m : {Matrix{1,4096,1152}, Matrix{16,1025,1025}, Matrix{1,1025,1024}})
    for (bool up : {false, true})
      for (int layout : {0,1,2,3})
        workload(c, m, up, layout & 1, layout & 2, baseline);
  std::cout << "PASS " << argv[2] << std::endl;
} catch (const std::exception &e) {
  std::cerr << e.what() << std::endl;
  return 1;
}
