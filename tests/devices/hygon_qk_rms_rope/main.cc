#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include "../cuda_eager_fixture.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::QkRmsRope;
using B = contracts::QkRmsRopeBackward;
using BF = infini::rt::BFloat16;
constexpr auto dtype = DataType::kBFloat16;
const Policy forward{"hygon.dtk.qk_rms_rope.wave64"};
const Policy backward{"hygon.dtk.qk_rms_rope_backward.wave64"};

float bf(float v) { return BF::FromFloat(v).ToFloat(); }

struct Array {
  size_t offset;
  std::vector<BF> host;
  std::unique_ptr<void, decltype(&cudaFree)> data{nullptr, cudaFree};
  Array(size_t n, size_t off, int seed) : offset(off), host(n + 5, BF::FromFloat(-91.f)) {
    if (seed) {
      for (size_t i = 0; i < n; ++i) {
        const int value = int(((i + seed) * (113 + seed) + (i >> 4)) % 509) - 254;
        host[i + off] = BF::FromFloat(value / 147.f);
      }
    }
    void *p = nullptr;
    checked(cudaMalloc(&p, bytes()));
    data.reset(p);
    checked(cudaMemcpy(p, host.data(), bytes(), cudaMemcpyHostToDevice));
  }
  size_t bytes() const { return host.size() * sizeof(BF); }
  float operator[](size_t i) const { return host[offset + i].ToFloat(); }
  void set(size_t i, float v) { host[offset + i] = BF::FromFloat(v); }
  BF *ptr() const { return static_cast<BF *>(data.get()) + offset; }
  void verify(const char *what) const {
    auto actual = host;
    checked(cudaMemcpy(actual.data(), data.get(), bytes(), cudaMemcpyDeviceToHost));
    require(!std::memcmp(actual.data(), host.data(), bytes()), what);
  }
};

float tree(std::vector<float> &v) {
  for (auto h = v.size() / 2; h; h >>= 1)
    for (size_t i = 0; i < h; ++i) v[i] += v[i + h];
  return v[0];
}

struct Side {
  size_t t, h, d, pitch, rows, token_stride;
  Array x, w, dout, out, dx, dw;
  Buffer stats;
  bool train;
  Side(size_t tokens, size_t heads, size_t width, size_t stride, int off, bool grad, size_t token)
      : t(tokens), h(heads), d(width), pitch(stride), rows(t * h), token_stride(token ? token : h * pitch),
        x(t * token_stride, off, 7 + h + off), w(d, off, 13 + h), dout(rows * d, off, 29 + off),
        out(rows * d, off, 0), dx(rows * d, off, 0), dw(d, off, 0),
        stats(std::vector<float>(rows + 2, -91.f)), train(grad) {}

  Tensor data(const Array &v, Device dev) const { return Tensor(v.ptr(), {t, h, d}, dtype, dev); }
  Tensor input(Device dev) const {
    return Tensor(x.ptr(), {t, h, d}, dtype, dev, {int64_t(token_stride), int64_t(pitch), 1});
  }
  Tensor incoming(Device dev) const {
    if (token_stride == h * pitch) return data(dout, dev);
    return Tensor(dout.ptr(), {t, h, d}, dtype, dev, {int64_t(d), int64_t(t * d), 1});
  }
  Tensor inverse(Device dev) const {
    return Tensor(static_cast<float *>(stats.data.get()) + 1, {t, h}, DataType::kFloat32, dev);
  }
  std::optional<Tensor> gradient(Device dev) const {
    if (train) return Tensor(dw.ptr(), {d}, dtype, dev);
    return {};
  }

  void verify(size_t r, int mode, const Array &cosine, const Array &sine) {
    const auto inv = stats.read();
    require(inv.front() == -91.f && inv.back() == -91.f, "statistics guard");
    std::vector<float> a(d), u(d), dy(d), p(d), tmp(d);
    const size_t parts = rows > 1024 ? (rows + 255) / 256 : 1;
    std::vector<float> sums(parts * d * 32);
    for (size_t row = 0; row < rows; ++row) {
      const auto base = row * d, table = row / h * r;
      const auto src = row / h * token_stride + row % h * pitch;
      const auto grad = token_stride == h * pitch ? base : (row % h * t + row / h) * d;
      for (size_t c = 0; c < d; ++c) {
        const auto value = x[src + c];
        tmp[c] = value * value;
      }
      const float ref = 1.f / std::sqrt(tree(tmp) / d + 1.e-6f);
      const float saved = inv[row + 1];
      require(std::abs(saved - ref) <= std::numeric_limits<float>::epsilon() * ref, "inverse RMS");
      for (size_t c = 0; c < d; ++c) {
        u[c] = x[src + c] * saved;
        a[c] = bf(mode ? u[c] * (1.f + w[c]) : bf(u[c]) * w[c]);
      }
      for (size_t c = 0; c < d; ++c) {
        float y = a[c];
        dy[c] = dout[grad + c];
        if (c < r) {
          const bool left = c < r / 2;
          const size_t j = left ? c + r / 2 : c - r / 2;
          const float sign = left ? -1.f : 1.f;
          y = bf(bf(a[c] * cosine[table + c]) + sign * bf(a[j] * sine[table + c]));
          dy[c] = bf(bf(dy[c] * cosine[table + c]) - sign * bf(dout[grad + j] * sine[table + j]));
        }
        out.set(base + c, y);
        p[c] = mode ? dy[c] * (1.f + w[c]) : bf(dy[c] * w[c]);
        tmp[c] = u[c] * p[c];
        auto &sum = sums[((parts == 1 ? 0 : row / 256) * d + c) * 32 + row % 32];
        sum = std::fma(dy[c], mode ? u[c] : bf(u[c]), sum);
      }
      const float proj = tree(tmp) / d;
      for (size_t c = 0; c < d; ++c)
        dx.set(base + c, saved * std::fma(-proj, u[c], p[c]));
    }
    if (train) {
      for (size_t c = 0; c < d; ++c) {
        std::vector<float> final(32);
        for (size_t part = 0; part < parts; ++part) {
          auto first = sums.begin() + (part * d + c) * 32;
          std::vector<float> lanes(first, first + 32);
          final[part % 32] += tree(lanes);
        }
        dw.set(c, tree(final));
      }
    }
    x.verify("input or projection gap");
    w.verify("weight");
    dout.verify("incoming gradient");
    out.verify("normalized and rotated output");
    dx.verify("input gradient");
    dw.verify("weight gradient or omitted output");
  }
};

void exercise(Context ctx, Context other, size_t t, size_t h, size_t j, size_t d,
              size_t r, size_t pitch, int mode, int mask, size_t token = 0) {
  const auto dev = ctx.device;
  const auto &registry = sdk::global_registry();
  const F::Attrs v{1.e-6f, mode, int64_t(r == d ? 0 : r)};
  const B::Attrs b{v.eps, v.mode, v.rotary_dim};
  Side q(t, h, d, pitch, 1, mask & 1, token), k(t, j, d, d, 1, mask & 2, token);
  Array cosine(t * r, 1, 11), sine(t * r, 1, 19);
  F::Args a{q.input(dev), k.input(dev), Tensor(q.w.ptr(), {d}, dtype, dev),
            Tensor(k.w.ptr(), {d}, dtype, dev), Tensor(cosine.ptr(), {t, r}, dtype, dev),
            Tensor(sine.ptr(), {t, r}, dtype, dev), q.data(q.out, dev), k.data(k.out, dev),
            q.inverse(dev), k.inverse(dev)};
  B::Args g{q.incoming(dev), k.incoming(dev), a.q, a.k, a.wq, a.wk, a.cos, a.sin,
            a.rq, a.rk, q.data(q.dx, dev), k.data(k.dx, dev), q.gradient(dev), k.gradient(dev)};
  Array old(t * h * d, 2, 0);
  F::Args fbind{a.q, a.k, a.wq, a.wk, a.cos, a.sin, q.data(old, dev), a.ko, a.rq, a.rk};
  auto with_dq = [&](const Tensor &dq) {
    return B::Args{g.dqo, g.dko, g.q, g.k, g.wq, g.wk, g.cos, g.sin, g.rq, g.rk, dq, g.dk, g.dwq, g.dwk};
  };
  auto gbind = with_dq(q.data(old, dev));
  auto fp = registry.prepare<F>(ctx, fbind, v, forward);
  auto bp = registry.prepare<B>(ctx, gbind, b, backward);
  require(fp.provider_id() == forward.provider_id && bp.provider_id() == backward.provider_id,
          "unexpected provider");
  require(!fp.workspace_size_in_bytes(), "unexpected forward workspace");
  auto parts = [](const Side &s) { return s.train && s.rows > 1024 ? (s.rows + 255) / 256 : 0; };
  const size_t bytes = (parts(q) + parts(k)) * d * sizeof(float);
  require(bp.workspace_size_in_bytes() == bytes, "weight workspace");
  Buffer tmp(std::vector<float>(bytes / sizeof(float) + 2, -91.f));
  if (bytes) {
    require(!bp.run_if_supported(ctx, g, b), "missing workspace");
    other.workspace = static_cast<float *>(tmp.data.get()) + 1;
    other.workspace_size_in_bytes = bytes;
    auto bad = other;
    bad.workspace_size_in_bytes--;
    require(!bp.run_if_supported(bad, g, b), "short workspace");
    bad = other;
    bad.workspace = q.dx.ptr();
    bool rejected = false;
    try { bp.run(bad, g); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "workspace overlaps dQ");
  }
  auto reject = [&](F::Args args, F::Attrs attrs) {
    require(!registry.can_prepare<F>(ctx, args, attrs, forward), "accepted invalid forward");
    require(!fp.run_if_supported(other, args, attrs), "accepted invalid rebinding");
  };
  reject({a.q, a.k, a.wq, a.wk, a.cos, a.sin, a.q, a.ko, a.rq, a.rk}, v);
  reject({a.q, a.k, a.wq, a.wk, a.cos, a.sin, a.qo, a.ko,
          Tensor(q.out.ptr() + 1, {t, h}, DataType::kFloat32, dev), a.rk}, v);
  reject({a.q, a.k, a.wq, a.wk, Tensor(cosine.ptr(), {t, r}, dtype, dev, {int64_t(2 * r), 2}),
          a.sin, a.qo, a.ko, a.rq, a.rk}, v);
  reject({a.q, Tensor(k.x.ptr(), {t, 0, d}, dtype, dev), a.wq, a.wk, a.cos, a.sin, a.qo, a.ko, a.rq, a.rk}, v);
  F::Args bad{Tensor(nullptr, {t, h, d}, dtype, dev), a.k, a.wq, a.wk, a.cos, a.sin, a.qo, a.ko, a.rq, a.rk};
  require(!fp.run_if_supported(other, bad, v), "null input");
  if (t > 1 && h > 1) {
    Tensor overlapping(q.x.ptr(), {t, h, d}, dtype, dev, {int64_t(d), int64_t(d), 1});
    reject({overlapping, a.k, a.wq, a.wk, a.cos, a.sin, a.qo, a.ko, a.rq, a.rk}, v);
    B::Args overlapping_grad{overlapping, g.dko, g.q, g.k, g.wq, g.wk, g.cos, g.sin,
                             g.rq, g.rk, g.dq, g.dk, g.dwq, g.dwk};
    require(!registry.can_prepare<B>(ctx, overlapping_grad, b, backward), "overlapping gradient rows");
  }
  reject(a, {0.f, mode, v.rotary_dim});
  reject(a, {std::numeric_limits<float>::infinity(), mode, v.rotary_dim});
  reject(a, {std::numeric_limits<float>::quiet_NaN(), mode, v.rotary_dim});
  reject(a, {v.eps, 2, v.rotary_dim});
  reject(a, {v.eps, mode, 63});
  auto alias = with_dq(g.dqo);
  require(!registry.can_prepare<B>(ctx, alias, b, backward) && !bp.run_if_supported(other, alias, b),
          "aliased backward");
  auto wrong = Context(Device(Device::Type::kHygon, 1));
  wrong.stream = other.stream;
  require(!fp.run_if_supported(wrong, a, v) && !bp.run_if_supported(wrong, g, b), "device changed");

  // All uploads above used the default stream. Neither nonblocking stream
  // implicitly waits on it. Rebind both output addresses and the stream.
  checked(cudaDeviceSynchronize());
  fp.run(other, a);
  bp.run(other, g);
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(other.stream)));
  const auto guard = tmp.read();
  require(guard.front() == -91.f && guard.back() == -91.f, "workspace guard");
  old.verify("stale output");
  q.verify(r, mode, cosine, sine);
  k.verify(r, mode, cosine, sine);
  cosine.verify("cosine");
  sine.verify("sine");
  std::cout << "PASS T=" << t << " H=" << h << "/" << j << " D=" << d << " R=" << r
            << " token_stride=" << q.token_stride << " pitch=" << pitch << " mode=" << mode << " mask=" << mask << " bytes=" << bytes << std::endl;
}
} // namespace

int main(int argc, char **argv) {
  try {
    int count = 0;
    checked(cudaGetDeviceCount(&count));
    require(count == 1 && argc == 2, "expose one DCU and pass its PCI bus ID");
    char bus[64]{};
    checked(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0));
    std::string pci(bus);
    std::transform(pci.begin(), pci.end(), pci.begin(), [](unsigned char c) { return std::tolower(c); });
    require(pci == argv[1], "wrong PCI bus ID");
    checked(cudaSetDevice(0));
    Stream a, b;
    Context ctx(Device(Device::Type::kHygon, 0)), other(ctx.device);
    ctx.stream = a.handle;
    other.stream = b.handle;
    exercise(ctx, other, 167, 24, 4, 256, 64, 512, 1, 3);
    exercise(ctx, other, 316, 8, 4, 256, 256, 256, 1, 3);
    exercise(ctx, other, 1, 1, 1, 128, 128, 128, 0, 0);
    exercise(ctx, other, 17, 5, 2, 128, 64, 131, 0, 1);
    exercise(ctx, other, 205, 2, 5, 256, 64, 259, 0, 2);
    exercise(ctx, other, 128, 8, 3, 128, 128, 256, 1, 3);
    // Token pitch includes the other projection slices. Cotangents
    // are independent [H,T,D] storage viewed as [T,H,D].
    exercise(ctx, other, 316, 8, 4, 256, 256, 256, 1, 3, 4096);
    exercise(ctx, other, 167, 24, 4, 256, 64, 512, 1, 3, 14336);
    exercise(ctx, other, 129, 8, 2, 64, 32, 65, 0, 1, 777);
    exercise(ctx, other, 31, 3, 1, 64, 64, 64, 1, 3, 320);
    exercise(ctx, other, 49, 7, 2, 128, 32, 128, 1, 2, 1408);
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
