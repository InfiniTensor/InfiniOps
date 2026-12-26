// Build against an SDK with INFINIOPS_PLATFORM_PACKAGES=nvidia/cuda/qk_rms_rope.
#include <infini/ops/contracts/qk_rms_rope.h>
#include <infini/ops/contracts/qk_rms_rope_backward.h>
#include "../cuda_device_fixture.h"
#include <cuda.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using F = contracts::QkRmsRope;
using B = contracts::QkRmsRopeBackward;
using Word = uint16_t;
constexpr float eps = 1.e-6f;
constexpr auto bf = DataType::kBFloat16;
const Device device(Device::Type::kNvidia, 0);

Word pack(float x) {
  if (std::isnan(x)) return 0x7fc0;
  uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return (u + 0x7fffu + ((u >> 16) & 1)) >> 16;
}

float unpack(Word x) {
  uint32_t u = uint32_t(x) << 16;
  float y;
  std::memcpy(&y, &u, sizeof(y));
  return y;
}

float rounded(float x) { return unpack(pack(x)); }

template<class T> struct Storage {
  std::vector<T> ref;
  T *ptr = nullptr;
  size_t offset;
  explicit Storage(size_t n, size_t shift, int seed = 0)
      : ref(n + 16, T(0x55aa)), offset(8 + shift) {
    checked(cudaMalloc(&ptr, ref.size() * sizeof(T)));
    if (seed) {
      for (size_t i = 0; i < n; ++i)
        ref[offset + i] = pack((int((i * seed + i / 13) % 251) - 125) / 97.f);
    }
    upload();
  }
  Storage(const Storage &) = delete;
  ~Storage() { cudaFree(ptr); }
  T *data() { return ptr + offset; }
  T &operator[](size_t i) { return ref[i + offset]; }
  float get(size_t i) { return unpack((*this)[i]); }
  void upload() {
    checked(cudaMemcpy(ptr, ref.data(), ref.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<T> readback() {
    std::vector<T> actual(ref.size());
    checked(cudaMemcpy(actual.data(), ptr, actual.size() * sizeof(T), cudaMemcpyDeviceToHost));
    return actual;
  }
  void verify(const char *label) {
    auto actual = readback();
    for (size_t i = 0; i < ref.size(); ++i) {
      if (ref[i] == actual[i] ||
          (std::isnan(unpack(ref[i])) && std::isnan(unpack(actual[i])))) continue;
      std::cerr << label << " index=" << i << " expected=" << ref[i] << " got=" << actual[i] << '\n';
      throw std::runtime_error(label);
    }
  }
};

struct Heads {
  size_t t, h, d, pitch;
  Storage<Word> x, w, go, y, dx, dw;
  Storage<float> r;
  Heads(size_t tokens, size_t heads, size_t width, bool gate, size_t shift)
      : t(tokens), h(heads), d(width), pitch(gate ? 2 * d : d),
        x(t * h * pitch, shift, 37), w(d, shift, 29), go(t * h * d, shift, 11),
        y(t * h * d, shift), dx(t * h * d, shift), dw(d, shift), r(t * h, shift) {}

  Tensor input() {
    return Tensor(x.data(), {t, h, d}, bf, device, {ptrdiff_t(pitch * h), ptrdiff_t(pitch), 1});
  }
  Tensor output(Storage<Word> &a) {
    return Tensor(a.data(), {t, h, d}, bf, device, {ptrdiff_t(d), ptrdiff_t(t * d), 1});
  }
  Tensor weight(Storage<Word> &a) { return Tensor(a.data(), {d}, bf, device); }
  Tensor stats() { return Tensor(r.data(), {t, h}, DataType::kFloat32, device); }

  void verify(Storage<Word> &c, Storage<Word> &s, size_t width, bool offset, bool weights) {
    const auto scales = r.readback();
    std::vector<float> total(d);
    for (size_t row = 0; row < t * h; ++row) {
      const size_t src = row * pitch;
      const size_t dst = (row % h * t + row / h) * d;
      const size_t phase = row / h * width;
      double sq = 0;
      for (size_t i = 0; i < d; ++i) sq += double(x.get(src + i)) * x.get(src + i);
      const float inv = scales[r.offset + row];
      const double expected = 1. / std::sqrt(sq / d + eps);
      require((std::isnan(inv) && std::isnan(expected)) ||
              std::abs(inv - expected) <= 1.e-6 * expected, "RMS scale");
      std::vector<float> u(d), a(d), p(d);
      for (size_t i = 0; i < d; ++i) {
        u[i] = x.get(src + i) * inv;
        a[i] = rounded(offset ? u[i] * (1.f + w.get(i)) : rounded(u[i]) * w.get(i));
      }
      double dot = 0;
      for (size_t i = 0; i < d; ++i) {
        float dy = go.get(dst + i), value = a[i];
        if (i < width) {
          const bool left = i < width / 2;
          const size_t j = left ? i + width / 2 : i - width / 2;
          value = rounded(a[i] * c.get(phase + i)) +
                  rounded((left ? -a[j] : a[j]) * s.get(phase + i));
          const float partner = go.get(dst + j);
          dy = rounded(rounded(dy * c.get(phase + i)) +
                       rounded((left ? partner : -partner) * s.get(phase + j)));
        }
        y[dst + i] = pack(value);
        p[i] = offset ? dy * (1.f + w.get(i)) : rounded(dy * w.get(i));
        dot += double(u[i]) * p[i];
        total[i] += dy * (offset ? u[i] : rounded(u[i]));
      }
      for (size_t i = 0; i < d; ++i)
        dx[dst + i] = pack(inv * (p[i] - u[i] * float(dot / d)));
    }
    for (size_t i = 0; i < scales.size(); ++i)
      if (i < r.offset || i >= r.offset + t * h) require(scales[i] == r.ref[i], "scale guard");
    if (weights)
      for (size_t i = 0; i < d; ++i) dw[i] = pack(total[i]);
    x.verify("x"); w.verify("w"); go.verify("go");
    y.verify("y"); dx.verify("dx"); dw.verify("dw");
  }
};

struct Case {
  size_t t, d, width;
  Heads q, k;
  Storage<Word> c, s;
  Case(size_t tokens, size_t dim, size_t rotary, size_t shift, bool special)
      : t(tokens), d(dim), width(rotary ? rotary : dim),
        q(t, 3, d, true, shift), k(t, 2, d, false, shift),
        c(t * width, shift, 71), s(t * width, shift, 17) {
    if (special) {
      q.x[0] = 0x7fc0; k.x[1] = 0xff80; q.go[2 * d] = 0x7f80;
      q.x.upload(); k.x.upload(); q.go.upload();
    }
  }
  F::Args forward() {
    return {q.input(), k.input(), q.weight(q.w), k.weight(k.w),
            Tensor(c.data(), {t, width}, bf, device), Tensor(s.data(), {t, width}, bf, device),
            q.output(q.y), k.output(k.y), q.stats(), k.stats()};
  }
  B::Args backward(int mask) {
    const auto a = forward();
    return {q.output(q.go), k.output(k.go), a.q, a.k, a.wq, a.wk, a.cos, a.sin,
            a.rq, a.rk, q.output(q.dx), k.output(k.dx),
            mask & 1 ? std::optional<Tensor>(q.weight(q.dw)) : std::nullopt,
            mask & 2 ? std::optional<Tensor>(k.weight(k.dw)) : std::nullopt};
  }
};

void foreign_stream(Context ctx, sdk::Plan<F> &f, sdk::Plan<B> &b, Case &data) {
  CUcontext other{}, popped{};
  CUstream stream{};
#if CUDA_VERSION >= 13000
  require(cuCtxCreate(&other, nullptr, 0, 0) == CUDA_SUCCESS, "second CUDA context");
#else
  require(cuCtxCreate(&other, 0, 0) == CUDA_SUCCESS, "second CUDA context");
#endif
  require(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING) == CUDA_SUCCESS &&
          cuCtxPopCurrent(&popped) == CUDA_SUCCESS && popped == other, "foreign stream");
  ctx.stream = stream;
  require(!f.run_if_supported(ctx, data.forward(), {eps, 1, 0}) &&
          !b.run_if_supported(ctx, data.backward(3), {eps, 1, 0}), "foreign stream accepted");
  require(cuCtxDestroy(other) == CUDA_SUCCESS, "destroy context");
}

// Use powers of two so even the large reduction has an exact oracle.
// Rebind both the argument addresses and the scratch on the second stream.
void test_workspace(int mask) {
  Case a(531, 256, 64, 0, false), other(531, 256, 64, 1, false);
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  const auto &reg = sdk::global_registry();
  const F::Attrs fa{3.f, 1, 64};
  const B::Attrs ba{3.f, 1, 64};
  auto f = reg.prepare<F>(ctx, a.forward(), fa, Policy{"nvidia.cuda.qk_rms_rope"});
  auto b = reg.prepare<B>(ctx, a.backward(mask), ba, Policy{"nvidia.cuda.qk_rms_rope_backward"});
  const size_t bytes = b.workspace_size_in_bytes();
  require(bytes && bytes % sizeof(float) == 0, "missing partial reduction");
  Buffer buf1(std::vector<float>(bytes / sizeof(float) + 2, -11.f));
  Buffer buf2(std::vector<float>(bytes / sizeof(float) + 2, -11.f));
  for (Case *item : {&a, &other}) {
    ctx.stream = item == &a ? first.handle : second.handle;
    auto &scratch = item == &a ? buf1 : buf2;
    auto fill = [](Storage<Word> &v, float x) {
      std::fill(v.ref.begin() + v.offset, v.ref.end() - (16 - v.offset), pack(x));
      v.upload();
    };
    const float sign = item == &a ? 1.f : -1.f;
    for (auto *h : {&item->q, &item->k}) {
      fill(h->x, sign); fill(h->go, 1.f); fill(h->w, 1.f);
    }
    fill(item->c, 1.f); fill(item->s, 0.f);
    // Pageable uploads on the default stream must finish before either nonblocking stream.
    checked(cudaStreamSynchronize(nullptr));
    const auto x = item->forward();
    const auto g = item->backward(mask);
    auto *ws = static_cast<float *>(scratch.data.get()) + 1;
    ctx.workspace_size_in_bytes = bytes;
    auto reject = [&](void *ptr, size_t n) {
      Context bad = ctx;
      bad.workspace = ptr;
      bad.workspace_size_in_bytes = n;
      try {
        b.run(bad, g);
      } catch (const std::invalid_argument &) {
        return;
      }
      throw std::runtime_error("unsafe workspace accepted");
    };
    reject(nullptr, bytes);
    reject(ws, bytes - 1);
    reject(reinterpret_cast<char *>(ws) + 1, bytes);
    reject(reinterpret_cast<void *>(~uintptr_t(3)), bytes);
    const Tensor *operands[] = {&g.dqo, &g.dko, &g.q, &g.k, &g.wq, &g.wk,
        &g.cos, &g.sin, &g.rq, &g.rk, &g.dq, &g.dk,
        g.dwq ? &*g.dwq : nullptr, g.dwk ? &*g.dwk : nullptr};
    for (const Tensor *op : operands) {
      if (!op) continue;
      const auto address = reinterpret_cast<uintptr_t>(op->data());
      reject(reinterpret_cast<void *>((address + 3) & ~uintptr_t(3)), bytes);
      reject(reinterpret_cast<void *>((address & ~uintptr_t(3)) + 4 - bytes), bytes);
    }
    item->q.dx.verify("early write to dq"); item->k.dx.verify("early write to dk");
    item->q.dw.verify("early write to dwq"); item->k.dw.verify("early write to dwk");
    ctx.workspace = ws;
    f.run(ctx, x);
    b.run(ctx, g);
    checked(cudaStreamSynchronize(static_cast<cudaStream_t>(ctx.stream)));
    auto verify = [](Storage<Word> &v, float expected) {
      std::fill(v.ref.begin() + v.offset, v.ref.end() - (16 - v.offset), pack(expected));
      v.verify("explicit plan output");
    };
    for (auto *h : {&item->q, &item->k}) {
      verify(h->y, sign);
      verify(h->dx, .75f);
      if (mask & (h == &item->q ? 1 : 2)) verify(h->dw, .5f * sign * h->t * h->h);
      else h->dw.verify("unrequested dw");
      h->x.verify("projection"); h->w.verify("weights"); h->go.verify("cotangent");
    }
    const auto tmp = scratch.read();
    require(tmp.front() == -11.f && tmp.back() == -11.f, "large workspace guard");
  }
  std::cout << "explicit " << f.provider_id() << " / " << b.provider_id()
            << " mask=" << mask << " workspace=" << bytes << " rebound PASS\n";
}

// Keep the host oracle dense. Poison the padding in the device views so
// neither a flattened token index nor using the other table's pitch can pass.
struct Phase {
  Storage<Word> data;
  size_t rows, width;
  ptrdiff_t pitch;

  Phase(Storage<Word> &source, size_t t, size_t r, ptrdiff_t stride)
      : data((t - 1) * stride + r, source.offset - 8),
        rows(t), width(r), pitch(stride) {
    if (!pitch) {
      for (size_t i = r; i < t * r; ++i) source[i] = source[i % r];
      source.upload();
    }
    for (size_t i = 0; i < t; ++i)
      for (size_t j = 0; j < r; ++j)
        data[i * pitch + j] = source[i * r + j];
    data.upload();
  }
  Tensor view() { return Tensor(data.data(), {rows, width}, bf, device, {pitch, 1}); }
};

void test_phases(int dim, int rotary, ptrdiff_t cs, ptrdiff_t ss, int mode) {
  Case a(5, dim, rotary, 0, false), b(5, dim, rotary, 1, false);
  Phase c(a.c, a.t, rotary, cs), s(a.s, a.t, rotary, ss);
  Phase c2(b.c, b.t, rotary, cs), s2(b.s, b.t, rotary, ss);
  Stream first, second;
  checked(cudaStreamSynchronize(nullptr));
  Context ctx(device);
  ctx.stream = first.handle;
  const auto &reg = sdk::global_registry();
  auto forward = [](Case &item, Tensor cosine, Tensor sine) {
    auto a = item.forward();
    return F::Args{a.q, a.k, a.wq, a.wk, cosine, sine, a.qo, a.ko, a.rq, a.rk};
  };
  auto backward = [](Case &item, Tensor cosine, Tensor sine) {
    auto g = item.backward(3);
    return B::Args{g.dqo, g.dko, g.q, g.k, g.wq, g.wk, cosine, sine,
                   g.rq, g.rk, g.dq, g.dk, g.dwq, g.dwk};
  };
  F::Attrs fa{eps, mode, rotary};
  B::Attrs ba{eps, mode, rotary};
  auto fwd = reg.prepare<F>(ctx, forward(a, c.view(), s.view()), fa);
  auto bwd = reg.prepare<B>(ctx, backward(a, c.view(), s.view()), ba);
  require(fwd.provider_id() == "nvidia.cuda.qk_rms_rope" &&
          bwd.provider_id() == "nvidia.cuda.qk_rms_rope_backward", "pitched pair");
  const Tensor columns(a.c.data(), {a.t, a.width}, bf, device, {1, ptrdiff_t(a.t)});
  auto bad = forward(a, columns, s.view());
  auto bad_grad = backward(a, c.view(), columns);
  require(!reg.can_prepare<F>(ctx, bad, fa) && !reg.can_prepare<B>(ctx, bad_grad, ba),
          "nonunit phase columns");
  require(!fwd.run_if_supported(ctx, a.forward(), fa) &&
          !bwd.run_if_supported(ctx, a.backward(3), ba), "changed phase pitches");
  for (Case *item : {&a, &b}) {
    auto &cos = item == &a ? c : c2;
    auto &sin = item == &a ? s : s2;
    auto stream = item == &a ? first.handle : second.handle;
    ctx.stream = stream;
    auto x = forward(*item, cos.view(), sin.view());
    auto g = backward(*item, cos.view(), sin.view());
    Graph graph;
    capture_kernel_graph(graph, stream, 3, [&] { fwd.run(ctx, x); bwd.run(ctx, g); });
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    cos.data.verify("pitched cosine");
    sin.data.verify("pitched sine");
    item->q.verify(item->c, item->s, rotary, mode, true);
    item->k.verify(item->c, item->s, rotary, mode, true);
  }
  std::cout << "phase pitches " << cs << "/" << ss << " mode=" << mode << " PASS\n";
}

void test(size_t dim, int rotary, int mode, int mask, bool special) {
  Case a(5, dim, rotary, 0, special), rebound(5, dim, rotary, 1, special);
  Stream first, second;
  Context ctx(device);
  ctx.stream = first.handle;
  const auto &reg = sdk::global_registry();
  F::Attrs fa{eps, mode, rotary};
  B::Attrs ba{eps, mode, rotary};
  auto f = reg.prepare<F>(ctx, a.forward(), fa);
  auto b = reg.prepare<B>(ctx, a.backward(mask), ba);
  require(f.provider_id() == "nvidia.cuda.qk_rms_rope" &&
          b.provider_id() == "nvidia.cuda.qk_rms_rope_backward", "provider selection");
  require(!f.workspace_size_in_bytes() && !b.workspace_size_in_bytes(), "workspace");
  Buffer scratch(std::vector<float>(b.workspace_size_in_bytes() / sizeof(float) + 2, -11.f));
  ctx.workspace = static_cast<float *>(scratch.data.get()) + 1;
  ctx.workspace_size_in_bytes = b.workspace_size_in_bytes();
  checked(cudaStreamSynchronize(nullptr));
  if (dim == 256 && !rotary && mode && mask == 3 && !special)
    foreign_stream(ctx, f, b, a);
  for (Case *item : {&a, &rebound}) {
    ctx.stream = item == &a ? first.handle : second.handle;
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    auto x = item->forward();
    auto g = item->backward(mask);
    F::Args alias{x.q, x.k, x.wq, x.wk, x.cos, x.sin,
                  item->q.output(item->q.x), x.ko, x.rq, x.rk};
    require(!f.run_if_supported(ctx, alias, fa), "output alias");
    B::Args missing{g.dqo, g.dko, g.q, g.k, g.wq, g.wk, g.cos, g.sin, g.rq,
                    Tensor(nullptr, {item->t, item->k.h}, DataType::kFloat32, device),
                    g.dq, g.dk, g.dwq, g.dwk};
    require(!b.run_if_supported(ctx, missing, ba), "null storage");
    require(!reg.can_prepare<F>(ctx, x, {0.f, mode, rotary}) &&
            !reg.can_prepare<F>(ctx, x, {eps, 2, rotary}) &&
            !reg.can_prepare<B>(ctx, g, {eps, mode, 3}), "invalid attributes");
    Graph graph;
    capture_kernel_graph(graph, stream, mask ? 3 : 2, [&] { f.run(ctx, x); b.run(ctx, g); });
    checked(cudaGraphLaunch(graph.executable, stream));
    checked(cudaStreamSynchronize(stream));
    item->c.verify("cos"); item->s.verify("sin");
    item->q.verify(item->c, item->s, item->width, mode, mask & 1);
    item->k.verify(item->c, item->s, item->width, mode, mask & 2);
    const auto tmp = scratch.read();
    require(tmp.front() == -11.f && tmp.back() == -11.f, "workspace guard");
  }
}

} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    Case empty(0, 256, 64, 0, false);
    const auto &reg = sdk::global_registry();
    Context ctx(device);
    require(!reg.can_prepare<F>(ctx, empty.forward(), {eps, 1, 64}) &&
            !reg.can_prepare<B>(ctx, empty.backward(3), {eps, 1, 64}), "empty sequence");
    for (int mask : {1, 2, 3}) test_workspace(mask);
    for (int mode : {0, 1}) {
      test_phases(256, 256, 512, 512, mode);
      test_phases(256, 64, 67, 129, mode);
      test_phases(131, 66, 70, 66, mode);
      test_phases(4, 2, 0, 5, mode);
      for (int mask : {0, 1, 2, 3}) {
        test(256, 64, mode, mask, false);
        test(256, 0, mode, mask, false);
        test(131, 66, mode, mask, false);
        test(4, 2, mode, mask, false);
      }
      test(256, 64, mode, 3, true);
      test(131, 66, mode, 3, true);
    }
    std::cout << "PASS CUDA QkRmsRope forward/backward, GQA, rounding, tails, "
                 "NaN/Inf, guards, graph capture, rebinding and foreign stream rejection\n";
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
