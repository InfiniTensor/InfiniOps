#include "../../../../../tests/devices/metax_device_fixture.h"
#include <infini/ops/contracts/layer_norm_training.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::LayerNormTraining;
constexpr char id[] = "metax.aten.layer_norm_training";

struct Storage {
  std::vector<unsigned char> host;
  std::unique_ptr<void, decltype(&mcFree)> mem{nullptr, mcFree};
  DataType type;
  size_t size, offset;
  Storage(size_t count, DataType t, bool shifted)
      : type(t), size(t == DataType::kFloat32 ? 4 : 2), offset(shifted ? size : 16) {
    host.assign(count * size + offset + 16, 0xab);
    void *p = nullptr;
    check(mcMalloc(&p, host.size()));
    mem.reset(p);
  }
  void *ptr() const { return static_cast<unsigned char *>(mem.get()) + offset; }
  void set(size_t i, float f) {
    auto *p = host.data() + offset + size * i;
    if (type == DataType::kFloat32) std::memcpy(p, &f, 4);
    else if (type == DataType::kFloat16) {
      _Float16 h = f;
      std::memcpy(p, &h, 2);
    } else {
      uint32_t b;
      std::memcpy(&b, &f, 4);
      const uint16_t h = (b + 32767 + ((b >> 16) & 1)) >> 16;
      std::memcpy(p, &h, 2);
    }
  }
  float read(size_t i) const {
    auto *p = host.data() + offset + size * i;
    float f = 0;
    if (type == DataType::kFloat32) std::memcpy(&f, p, 4);
    else if (type == DataType::kFloat16) {
      _Float16 h;
      std::memcpy(&h, p, 2);
      f = h;
    } else std::memcpy(reinterpret_cast<char *>(&f) + 2, p, 2);
    return f;
  }
  void upload() { check(mcMemcpy(mem.get(), host.data(), host.size(), mcMemcpyHostToDevice)); }
  void download(bool input) {
    auto actual = host;
    check(mcMemcpy(actual.data(), mem.get(), host.size(), mcMemcpyDeviceToHost));
    if (input) require(actual == host, "input changed");
    require(std::equal(actual.begin(), actual.begin() + offset, host.begin()) &&
            std::equal(actual.end() - 16, actual.end(), host.end() - 16), "guard changed");
    host.swap(actual);
  }
};

// Deliberately change eps to force a strict-plan miss. No fallback is
// attempted for an exception from a submitted plan.
void check_fallback(Context ctx, mcStream_t second) {
  const auto &reg = sdk::global_registry();
  Buffer x({1,3,1,3}), w({2,2,2,2}), y({-7,-7,-7,-7}), m({-7}), r({-7});
  auto tensor = [&](Buffer &s, std::vector<size_t> shape) {
    return Tensor(s.storage.get(), shape, DataType::kFloat32, ctx.device);
  };
  auto affine = tensor(w, {4});
  Op::Args a{tensor(x,{1,4}), affine, affine, tensor(y,{1,4}), tensor(m,{1,1}), tensor(r,{1,1})};
  auto pinned = reg.prepare<Op>(ctx, a, {0.0}, Policy{id});
  require(!pinned.run_if_supported(ctx, a, {3.0}), "changed epsilon accepted");
  require(y.matches({-7,-7,-7,-7}) && m.matches({-7}) && r.matches({-7}), "write on miss");
  auto fallback = reg.prepare<Op>(ctx, a, {3.0});
  require(fallback.provider_id() == std::string("metax.maca.layer_norm_training:") + Op::hash,
          "wrong fallback");
  fallback.call(ctx, a);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(y.matches({1,3,1,3}) && m.matches({2}) && r.matches({0.5f}), "fallback values");

  // Surround the native call with stream-dependent writes and reads.
  Buffer src({4,2,4,2}), dst({0,0,0,0});
  const auto first = static_cast<mcStream_t>(ctx.stream);
  for (auto stream : {first, second, first}) {
    ctx.stream = stream;
    check(mcMemcpyAsync(x.storage.get(), src.storage.get(), x.bytes, mcMemcpyDeviceToDevice, stream));
    require(pinned.run_if_supported(ctx, a, {0.0}), "rebind rejected");
    check(mcMemcpyAsync(dst.storage.get(), y.storage.get(), y.bytes, mcMemcpyDeviceToDevice, stream));
    check(mcStreamSynchronize(stream));
    const auto values = dst.read();
    const auto mean = m.read().at(0), inv = r.read().at(0);
    std::cout << "stream=" << stream << std::hexfloat << " y=";
    for (auto v : values) std::cout << v << ' ';
    std::cout << " mean=" << mean << " rstd=" << inv << std::defaultfloat << std::endl;
    require(dst.matches({4,0,4,0}) && m.matches({3}) && r.matches({1}), "stream order");
    require(w.matches({2,2,2,2}), "shared read modified");
    check(mcMemsetAsync(y.storage.get(), 0, y.bytes, stream));
    check(mcMemsetAsync(x.storage.get(), 0, x.bytes, stream));
    check(mcStreamSynchronize(stream));
  }
  std::cout << "fallback=" << fallback.provider_id() << " unchanged on miss, shared reads, "
            << "eps=0, ordered A/B/A PASS" << std::endl;
}

void run(Context ctx, mcStream_t second, DataType type, size_t rows, size_t cols, int mask,
         bool rank3, double eps, bool bench = true) {
  const auto &reg = sdk::global_registry();
  const auto f = DataType::kFloat32;
  const auto n = rows * cols;
  const Op::Attrs attrs{eps};
  auto matrix = [&](Storage &s, size_t width) {
    if (rank3) {
      const size_t batches = rows == 8 ? 2 : 1;
      return Tensor(s.ptr(), {batches, rows / batches, width}, s.type, ctx.device);
    }
    return Tensor(s.ptr(), {rows, width}, s.type, ctx.device);
  };
  auto args = [&](Storage &x, Storage &w, Storage &b, Storage &y, Storage &m, Storage &r) {
    Op::Args a{matrix(x, cols), {}, {}, matrix(y, cols), matrix(m, 1), matrix(r, 1)};
    if (mask & 1) a.weight.emplace(w.ptr(), std::vector<size_t>{cols}, type, ctx.device);
    if (mask & 2) a.bias.emplace(b.ptr(), std::vector<size_t>{cols}, type, ctx.device);
    return a;
  };
  Storage x0(n,type,false), w0(cols,type,false), b0(cols,type,false), y0(n,type,false),
          m0(rows,f,false), r0(rows,f,false);
  const auto a0 = args(x0,w0,b0,y0,m0,r0);
  auto plan = reg.prepare<Op>(ctx, a0, attrs, Policy{id});
  auto base = reg.prepare<Op>(ctx, a0, attrs);
  require(plan.provider_id() == id && !plan.capture_safe(), "wrong variant or capture flag");
  require(base.provider_id() == std::string("metax.maca.layer_norm_training:") + Op::hash,
          "default changed");
  Context bad(ctx.device);
  require(!plan.run_if_supported(bad, a0, attrs), "null stream");
  Op::Args overlap{a0.input, a0.weight, a0.bias, a0.input, a0.mean, a0.rstd};
  require(!plan.run_if_supported(ctx, overlap, attrs), "in-place accepted");
  Op::Args stats{a0.input, a0.weight, a0.bias, a0.out, a0.mean, a0.mean};
  require(!plan.run_if_supported(ctx, stats, attrs), "overlapping statistics");
  if (n > 1) {
    const Tensor partial(static_cast<unsigned char *>(x0.ptr()) + x0.size,
                         a0.input.shape(), type, ctx.device);
    require(!plan.run_if_supported(ctx, {a0.input,a0.weight,a0.bias,partial,a0.mean,a0.rstd}, attrs),
            "partial overlap accepted");
  }
  if (!rank3 && rows > 1 && cols > 1) {
    Tensor transposed(x0.ptr(), {rows,cols}, type, ctx.device, {1,ptrdiff_t(rows)});
    require(!reg.can_prepare<Op>(ctx, {transposed,a0.weight,a0.bias,a0.out,a0.mean,a0.rstd},
                                 attrs, Policy{id}), "transpose accepted");
  }
  require(!plan.run_if_supported(ctx, a0, {eps * 2}), "changed epsilon");
  std::cout << "provider=" << plan.provider_id() << " default=" << base.provider_id().substr(0,30)
            << " shape=" << rows << 'x' << cols << " dtype=" << int(type) << " mask=" << mask;
  for (int shift : {0,1}) {
    Storage x(n,type,true), w(cols,type,true), b(cols,type,true), y(n,type,true),
            m(rows,f,true), r(rows,f,true);
    auto &X = shift ? x : x0, &W = shift ? w : w0, &B = shift ? b : b0;
    auto &Y = shift ? y : y0, &M = shift ? m : m0, &R = shift ? r : r0;
    if (shift) ctx.stream = second;
    for (size_t i = 0; i < n; ++i)
      X.set(i, i / cols == 1 ? 2.f : float(int((i * 23 + shift * 9) % 71) - 35) / 16);
    for (size_t i = 0; i < cols; ++i) {
      W.set(i, float(i % 17) / 8);
      B.set(i, float(int(i % 13) - 6 + shift) / 8);
    }
    for (auto *p : {&X,&W,&B,&Y,&M,&R}) p->upload();
    const auto a = args(X,W,B,Y,M,R);
    if (bench && !shift && rows == 4096) {
      auto timed = [&](auto &p) {
        auto start = std::chrono::steady_clock::now();
        p.call(ctx, a);
        check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
        return std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - start).count();
      };
      std::vector<double> native, maca;
      for (int i = 0; i < 8; ++i) { timed(base); timed(plan); }
      for (int i = 0; i < 51; ++i) {
        if (i % 2) native.push_back(timed(plan));
        maca.push_back(timed(base));
        if (!(i % 2)) native.push_back(timed(plan));
      }
      std::sort(native.begin(), native.end());
      std::sort(maca.begin(), maca.end());
      std::cout << " 51 pairs sync us p50/p90 aten=" << native[25] << '/' << native[45]
                << " maca=" << maca[25] << '/' << maca[45];
    }
    plan.call(ctx, a);
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    for (auto *p : {&X,&W,&B}) p->download(true);
    for (auto *p : {&Y,&M,&R}) p->download(false);
    double ey = 0, em = 0, er = 0;
    auto compare = [](double actual, double ref, double tol, double &maximum) {
      const double e = std::abs(actual - ref);
      if (!(e <= tol * (1 + std::abs(ref)))) {
        std::cerr << " actual=" << actual << " ref=" << ref << std::endl;
        throw std::runtime_error("accuracy");
      }
      maximum = std::max(maximum, e);
    };
    for (size_t i = 0; i < rows; ++i) {
      double mean = 0, var = 0;
      for (size_t j = 0; j < cols; ++j) mean += X.read(i * cols + j);
      mean /= cols;
      for (size_t j = 0; j < cols; ++j) {
        double d = X.read(i * cols + j) - mean;
        var += d*d;
      }
      double inv = 1 / std::sqrt(var / cols + eps);
      compare(M.read(i), mean, 2e-5, em);
      compare(R.read(i), inv, 2e-5, er);
      for (size_t j = 0; j < cols; ++j) {
        auto k = i * cols + j;
        double v = (X.read(k) - mean) * inv;
        if (mask & 1) v *= W.read(j);
        if (mask & 2) v += B.read(j);
        compare(Y.read(k), v, type == f ? 2e-5 : type == DataType::kFloat16 ? 6e-4 : 0.004, ey);
      }
    }
    std::cout << " shift=" << shift << " max_abs(y,mean,rstd)=" << ey << ',' << em << ',' << er;
  }
  std::cout << " PASS" << std::endl;
}
} // namespace
int main(int argc, char **argv) {
  std::cout << std::unitbuf;
  int n = 0;
  check(mcGetDeviceCount(&n));
  require(n == 1, "isolate one MetaX card");
  check(mcSetDevice(0));
  infini::rt::set_runtime_device_type(Device::Type::kMetax);
  Stream first, second;
  Context ctx(Device(Device::Type::kMetax, 0));
  ctx.stream = first.value;
  check_fallback(ctx, second.value);
  if (argc == 2 && std::string(argv[1]) == "--trace") {
    run(ctx, second.value, DataType::kBFloat16, 4096, 1152, 3, true, 1e-6, false);
    return 0;
  }
  for (auto t : {DataType::kFloat32, DataType::kBFloat16, DataType::kFloat16}) {
    for (int mask = 0; mask < 4; ++mask) run(ctx, second.value, t, 3, 127, mask, mask % 2, 1e-5);
    run(ctx, second.value, t, 1, 1, 0, false, 1e-5);
    run(ctx, second.value, t, 8, 1024, 3, true, 1e-6);
  }
  run(ctx, second.value, DataType::kBFloat16, 4096, 1152, 3, true, 1e-6);
}
