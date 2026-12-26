// Compare the split provider with the existing Addmm or DTK Gemm, followed
// by the actual strided Q and K casts. The baseline leaves V as a view.
#include "../cuda_eager_fixture.h"
#include "reference.h"
#include <infini/ops/contracts/addmm.h>
#include <infini/ops/contracts/addmm_qkv.h>
#include <infini/ops/contracts/cast.h>
#include <infini/ops/contracts/gemm.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <array>
#include <chrono>
#include <fstream>
#include <optional>
#include <string>

namespace {
using namespace infini::ops;
using namespace infini::ops::contracts;
using verification::cuda_fixture::checked;
using verification::cuda_fixture::require;
using verification::cuda_fixture::Stream;
using qkv_test::Word;
using qkv_test::rn;
constexpr auto bf = DataType::kBFloat16;
constexpr auto fp = DataType::kFloat32;
constexpr int pad = 32;
using Words = std::vector<Word>;

struct Storage {
  Words host;
  Word *base = nullptr;
  explicit Storage(std::size_t count) : host(count + 3 * pad, 0x55aa) {
    checked(cudaMalloc(reinterpret_cast<void **>(&base), bytes()));
  }
  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;
  ~Storage() { cudaFree(base); }
  std::size_t bytes() const { return host.size() * sizeof(Word); }
  void load(const std::string &path, int off, int n) {
    std::ifstream in(path, std::ios::binary);
    require(bool(in.read(reinterpret_cast<char *>(host.data() + off), n * 2)), "short BF16 file");
  }
  void put(cudaStream_t stream) {
    checked(cudaMemcpyAsync(base, host.data(), bytes(), cudaMemcpyHostToDevice, stream));
  }
  Words get(int off, int count) const {
    Words data(host.size());
    checked(cudaMemcpy(data.data(), base, bytes(), cudaMemcpyDeviceToHost));
    require(std::equal(data.begin(), data.begin() + off, host.begin()) &&
            std::equal(data.begin() + off + count, data.end(), host.begin() + off + count),
            "guard or input overwritten");
    return Words(data.begin() + off, data.begin() + off + count);
  }
};

__global__ void bias_kernel(__nv_bfloat16 *dots, const __nv_bfloat16 *bias, int n, int total) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < total)
    dots[i] = __float2bfloat16_rn(__bfloat162float(dots[i]) + __bfloat162float(bias[i % n]));
}

// Strong two-stage control even outside the original Addmm domain.
__global__ void bias_pack_kernel(const __nv_bfloat16 *src, const __nv_bfloat16 *bias,
                                 float *q, float *k, __nv_bfloat16 *v, int width) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width) return;
  const int i = blockIdx.y * width + c, j = blockIdx.y * (3 * width) + c;
  const auto a = __float2bfloat16_rn(__bfloat162float(src[j]) + __bfloat162float(bias[c]));
  const auto b = __float2bfloat16_rn(__bfloat162float(src[j + width]) + __bfloat162float(bias[c + width]));
  q[i] = __bfloat162float(a);
  k[i] = __bfloat162float(b);
  v[i] = __float2bfloat16_rn(__bfloat162float(src[j + 2 * width]) + __bfloat162float(bias[c + 2 * width]));
}

// Extra control: a single vectorized conversion/pack after existing Addmm.
__global__ void pack_kernel(const ushort4 *src, uint4 *q, uint4 *k, ushort4 *v, int width) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width) return;
  const int i = blockIdx.y * width + c, j = blockIdx.y * (3 * width) + c;
  const auto a = src[j], b = src[j + width];
  q[i] = make_uint4(unsigned(a.x) << 16, unsigned(a.y) << 16, unsigned(a.z) << 16, unsigned(a.w) << 16);
  k[i] = make_uint4(unsigned(b.x) << 16, unsigned(b.y) << 16, unsigned(b.z) << 16, unsigned(b.w) << 16);
  v[i] = src[j + 2 * width];
}

void exercise(std::size_t m, std::size_t width, std::size_t d, const std::string &dir, bool trace) {
  const auto &reg = sdk::global_registry();
  Stream s1, s2;
  const Device dev(Device::Type::kHygon, 0);
  Context ctx(dev);
  ctx.stream = s1.handle;
  const auto n = width * 3, h = width / d, size = m * width;
  Storage x(size), w(n * width), b(n), out(3 * size), q(2 * size), k(2 * size), v(size), work(3 * size);
  const auto bind = [&](int off) -> AddmmQkv::Args {
    return {{b.base + off, {n}, bf, dev}, {x.base + off, {m, width}, bf, dev},
            {w.base + off, {width, n}, bf, dev, {1, Tensor::Stride(width)}},
            {q.base + off, {m, h, d}, fp, dev}, {k.base + off, {m, h, d}, fp, dev},
            {v.base + off, {m, h, d}, bf, dev}};
  };
  const auto init = bind(pad);
  auto split = reg.prepare<AddmmQkv>(ctx, init, {});
  require(split.provider_id() == "hygon.dtk.addmm_qkv.planes", "wrong QKV plan");
  const auto bytes = split.workspace_size_in_bytes();
  const auto tail = (m == 280 || m == 288 || m == 468 || m == 616) ? m % 64 : 0;
  require(bytes == (width == 512 ? 6 * size : 6 * tail * width), "workspace size");
  if (bytes) require(!split.run_if_supported(ctx, init, {}), "accepted missing work");
  ctx.workspace = work.base + pad;
  ctx.workspace_size_in_bytes = bytes;
  if (bytes) {
    auto short_work = ctx;
    --short_work.workspace_size_in_bytes;
    require(!split.run_if_supported(short_work, init, {}), "accepted short workspace");
    for (auto *ptr : {work.base + pad + 1, w.base + pad, q.base + pad}) {
      auto invalid = ctx;
      invalid.workspace = ptr;
      bool rejected = false;
      try {
        rejected = !split.run_if_supported(invalid, init, {});
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "accepted misaligned or overlapping workspace");
    }
  }
  const auto reject = [&](const AddmmQkv::Args &bad) {
    require(!reg.can_prepare<AddmmQkv>(ctx, bad, {}) &&
            !split.run_if_supported(ctx, bad, {}), "unsafe plan accepted");
  };
  for (int i = 0; i < 6; ++i) {
    auto bad = init;
    Tensor *t[] = {&bad.input, &bad.other, &bad.bias, &bad.q, &bad.k, &bad.v};
    auto &ptr = t[i]->data();
    ptr = static_cast<char *>(ptr) + (i < 2 ? 2 : 1);
    reject(bad);
  }
  for (int delta : {0, 8}) {
    auto bad = init;
    bad.input.data() = w.base + pad + delta;
    reject(bad);
    auto bias_alias = init;
    bias_alias.bias.data() = x.base + pad + delta;
    reject(bias_alias);
    auto q_alias = init;
    q_alias.q.data() = k.base + pad + delta;
    reject(q_alias);
    auto v_alias = init;
    v_alias.v.data() = x.base + pad + delta;
    reject(v_alias);
  }
  reject({init.bias, init.input, {w.base + pad, {width, n}, bf, dev}, init.q, init.k, init.v});
  reject({init.bias, init.input, init.other, init.q, init.k, {v.base + pad, {m, h, d - 1}, bf, dev}});
  reject({init.bias, init.input, init.other, init.q, {k.base + pad, {m, h, d}, bf, dev}, init.v});
  reject({init.bias, init.input, init.other,
          {q.base + pad, {m, h, d}, fp, dev, {Tensor::Stride(width), 1, Tensor::Stride(h)}}, init.k, init.v});
  reject({init.bias, {x.base + pad, {m - 1, width}, bf, dev}, init.other,
          {q.base + pad, {m - 1, h, d}, fp, dev}, {k.base + pad, {m - 1, h, d}, fp, dev},
          {v.base + pad, {m - 1, h, d}, bf, dev}});

  unsigned seed = 20261227;
  for (int pass = trace ? 3 : 0; pass < 4; ++pass) {
    const int off = pad + (pass % 2) * 16;
    const auto stream = pass == 2 ? nullptr : (pass % 2 ? s2.handle : s1.handle);
    ctx.stream = stream;
    const auto a = bind(off);
    for (auto *buf : {&x, &w, &b, &out, &q, &k, &v, &work})
      std::fill(buf->host.begin(), buf->host.end(), 0x55aa);
    const auto fill = [&](Storage &buf, std::size_t count) {
      for (std::size_t i = 0; i < count; ++i) {
        seed = seed * 1664525u + 1013904223u;
        buf.host[off + i] = pass < 2 ? 0 : rn((int(seed >> 16) - 32768) / 32768.f);
      }
    };
    fill(x, size);
    fill(w, n * width);
    fill(b, n);
    if (pass == 0) {
      x.host[off] = rn(1);
      for (int p = 0; p < 3; ++p) w.host[off + p * width * width] = rn(p + 1);
      std::fill_n(b.host.begin() + off, n, rn(-1));
    } else if (pass == 1) {
      for (std::size_t r = 0; r < m; ++r) {
        x.host[off + r * width] = rn(1);
        x.host[off + r * width + 1] = rn(1.f / 256);
      }
      for (std::size_t c = 0; c < n; ++c) {
        w.host[off + c * width] = w.host[off + c * width + 1] = rn(1);
        b.host[off + c] = rn(c % 2 ? -1.f : 1.f / 256);
      }
      constexpr Word special[] = {0, 0x8000, 1, 0x8001, 0x7f80, 0xff80, 0x7fc1, 0x7f81, 0x7f7f};
      for (std::size_t i = 0; i < std::size(special); ++i) {
        x.host[off + i * width] = w.host[off + i * width] = b.host[off + width + i] = special[i];
      }
    } else if (pass == 3 && width == 1152 && !dir.empty()) {
      w.load(dir + "/weight.bin", off, n * width);
      b.load(dir + "/bias.bin", off, n);
    }
    for (auto *buf : {&x, &w, &b, &out, &q, &k, &v, &work}) buf->put(stream);
    const auto sync = [&] { checked(cudaStreamSynchronize(stream)); };
    sync();
    const Tensor tmp(out.base + off, {m, n}, bf, dev);
    Addmm::Args mm{a.bias, a.input, a.other, tmp};
    Gemm::Args g{a.input, a.other, tmp};
    auto gemm = reg.prepare<Gemm>(ctx, g, {});
    const bool fast = width == 1152 && (m == 256 || m == 748);
    require(bool(reg.can_prepare<Addmm>(ctx, mm, {})) == fast, "Addmm route changed");
    std::optional<decltype(reg.prepare<Addmm>(ctx, mm, {}))> old;
    if (fast) old.emplace(reg.prepare<Addmm>(ctx, mm, {}));
    if (old) require(old->provider_id() == "hygon.dtk.addmm.qkv.bf16", "wrong old projection");
    const auto cast = [&](int plane, const Tensor &dst) -> Cast::Args {
      return {{out.base + off + plane * width, {m, h, d}, bf, dev,
               {Tensor::Stride(n), Tensor::Stride(d), 1}}, dst};
    };
    const auto cq = cast(0, a.q), ck = cast(1, a.k);
    auto first = reg.prepare<Cast>(ctx, cq, {}, {"hygon_dtk.hygon.conversion.cast.strided"});
    auto second = reg.prepare<Cast>(ctx, ck, {}, {"hygon_dtk.hygon.conversion.cast.strided"});
    const auto library = [&] {
      gemm.run(ctx, g);
      bias_kernel<<<(size * 3 + 255) / 256, 256, 0, stream>>>(
          reinterpret_cast<__nv_bfloat16 *>(out.base + off),
          reinterpret_cast<const __nv_bfloat16 *>(b.base + off), n, size * 3);
      checked(cudaGetLastError());
    };
    const auto project = [&] { if (old) old->run(ctx, mm); else library(); };
    const auto baseline = [&] { project(); first.run(ctx, cq); second.run(ctx, ck); };
    const auto pack = [&] {
      project();
      pack_kernel<<<dim3((width + 1023) / 1024, m), 256, 0, stream>>>(
          reinterpret_cast<const ushort4 *>(out.base + off), reinterpret_cast<uint4 *>(q.base + off),
          reinterpret_cast<uint4 *>(k.base + off), reinterpret_cast<ushort4 *>(v.base + off), width / 4);
      checked(cudaGetLastError());
    };
    const auto vendor_pack = [&] {
      gemm.run(ctx, g);
      bias_pack_kernel<<<dim3((width + 255) / 256, m), 256, 0, stream>>>(
          reinterpret_cast<const __nv_bfloat16 *>(out.base + off),
          reinterpret_cast<const __nv_bfloat16 *>(b.base + off),
          reinterpret_cast<float *>(q.base + off), reinterpret_cast<float *>(k.base + off),
          reinterpret_cast<__nv_bfloat16 *>(v.base + off), width);
      checked(cudaGetLastError());
    };
    const auto candidate = [&] { split.run(ctx, a); };
    std::cout << "ROUTE," << m << ',' << h << ',' << d << ',' << pass << ','
              << (old ? old->provider_id() : gemm.provider_id()) << ',' << first.provider_id()
              << ',' << split.provider_id() << ",bytes=" << bytes << std::endl;
    if (trace) {
      baseline();
      candidate();
      vendor_pack();
      sync();
      ctx.stream = nullptr;
      gemm.run(ctx, g);
      checked(cudaStreamSynchronize(nullptr));
      return;
    }
    baseline();
    sync();
    const auto ref = out.get(off, 3 * size), rq = q.get(off, 2 * size), rk = k.get(off, 2 * size);
    Words rv;
    for (std::size_t i = 0; i < size; ++i) {
      const auto j = i / width * n + i % width;
      rv.push_back(ref[j + width * 2]);
      if (!pass) {
        for (int p = 0; p < 3; ++p)
          require(ref[j + p * width] == rn(i ? -1.f : float(p)), "wrong split columns");
      }
    }
    if (pass == 1) require(ref.back() == 0 && ref[ref.size() - 2] == rn(1), "BF16 rounding changed");
    if (old && pass >= 2) {
      library();
      sync();
      require(out.get(off, 3 * size) == ref, "old projection differs from GEMM plus bias");
    }
    const auto verify = [&] {
      sync();
      require(q.get(off, 2 * size) == rq, "Q mismatch");
      require(k.get(off, 2 * size) == rk, "K mismatch");
      require(v.get(off, size) == rv, "V mismatch");
    };
    if (pass != 1) { pack(); verify(); }
    if (pass >= 2) { vendor_pack(); verify(); }
    q.put(stream);
    k.put(stream);
    v.put(stream);
    candidate();
    verify();
    x.get(0, 0);
    w.get(0, 0);
    b.get(0, 0);
    work.get(pad, bytes / 2);
    std::cout << "EXACT," << m << ',' << h << ',' << d << ',' << pass << ',' << 5 * size << std::endl;
    if (pass != 3) continue;
    for (int i = 0; i < 8; ++i) { baseline(); pack(); candidate(); project(); vendor_pack(); gemm.run(ctx, g); sync(); }
    for (int i = 0; i < 96; ++i) {
      std::array<double, 6> us{};
      for (int j = 0; j < 6; ++j) {
        const int slot = (i + ((i / 6) % 2 ? 5 - j : j)) % 6;
        const auto start = std::chrono::steady_clock::now();
        switch (slot) {
        case 0: baseline(); break;
        case 1: pack(); break;
        case 2: candidate(); break;
        case 3: project(); break;
        case 4: vendor_pack(); break;
        case 5: gemm.run(ctx, g); break;
        }
        sync();
        us[slot] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
      }
      std::cout << "PAIR," << m << ',' << h << ',' << d << ',' << i;
      for (double value : us) std::cout << ',' << value;
      std::cout << '\n';
    }
    verify();
    // Release the reference BLAS handle's last borrowed stream before destruction.
    ctx.stream = nullptr;
    gemm.run(ctx, g);
    checked(cudaStreamSynchronize(nullptr));
  }
}
} // namespace

int main(int argc, char **argv) try {
  infini::rt::set_runtime_device_type(Device::Type::kHygon);
  int count = 0;
  checked(cudaGetDeviceCount(&count));
  require(count == 1, "one visible device required");
  checked(cudaSetDevice(0));
  const std::string dir = argc > 1 ? argv[1] : "";
  const bool trace = argc > 2;
  exercise(256, 1152, 72, dir, trace);
  exercise(256, 512, 64, dir, trace);
  if (trace) {
    exercise(288, 1152, 72, dir, true);
  } else {
    exercise(256, 1152, 64, dir, false);
    exercise(576, 1152, 72, dir, false);
    exercise(748, 1152, 72, dir, false);
    exercise(748, 1152, 128, dir, false);
    for (auto t : {288, 616, 280, 468}) exercise(t, 1152, 72, dir, false);
  }
  return 0;
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
