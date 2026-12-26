#include <infini/ops/contracts/attention_paged_decode_cpu_control.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>
#ifdef KV_COMPARE_HEADS
#include <infini/ops/contracts/paged_causal_decode.h>
#endif
#include <acl/acl.h>
#include <aclnnop/aclnn_incre_flash_attention_v4.h>
#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using namespace infini::ops;
using D = contracts::FlashAttnWithKvcache;
using H = contracts::FlashPagedDecodeCpuControl;
constexpr auto bf = DataType::kBFloat16;
constexpr auto i32 = DataType::kInt32;
const Device npu(Device::Type::kAscend, 0), cpu(Device::Type::kCpu, 0);
const Policy gpu_indices{"ascend.aclnn.kv_decode"}, cpu_indices{"ascend.aclnn.kv_decode_host"};
unsigned hits;
aclrtStream expected;

void require(bool ok, const char *what) {
  if (!ok) throw std::runtime_error(what);
}
void check(int rc) {
  if (rc) throw std::runtime_error("ACL status " + std::to_string(rc));
}

std::shared_ptr<void> allocate(size_t n) {
  void *ptr = nullptr;
  check(aclrtMalloc(&ptr, n, ACL_MEM_MALLOC_NORMAL_ONLY));
  return {ptr, [](void *p) { aclrtFree(p); }};
}

template<class T>
struct Buffer {
  std::vector<T> host;
  std::shared_ptr<void> mem;

  explicit Buffer(size_t count) : host(count + 512, T(0x5555)), mem(allocate(host.size() * sizeof(T))) {}
  size_t bytes() const { return host.size() * sizeof(T); }
  void upload() {
    check(aclrtMemcpy(mem.get(), bytes(), host.data(), bytes(), ACL_MEMCPY_HOST_TO_DEVICE));
  }
  std::vector<T> read() const {
    std::vector<T> copy(host.size());
    check(aclrtMemcpy(copy.data(), bytes(), mem.get(), bytes(), ACL_MEMCPY_DEVICE_TO_HOST));
    return copy;
  }
  void verify() const { require(read() == host, "input or guard changed"); }
  Tensor view(Tensor::Shape shape, size_t offset = 0) const {
    return Tensor(static_cast<T *>(mem.get()) + offset, shape, sizeof(T) == 2 ? bf : i32, npu);
  }
};

double unpack(uint16_t x) {
  uint32_t bits = uint32_t(x) << 16;
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

#ifdef KV_COMPARE_HEADS
// Direct CANN control: identical BSH views, no registry or public rules.
// Include descriptor construction, workspace query and teardown in timing.
struct Direct {
  int64_t n, page_id;
  double scale;

  void run(Context &c, const H::Args &a) const {
    auto desc = [](const Tensor &t, int64_t seq, int64_t first) {
      const int64_t width = t.size(2) * t.size(3);
      const int64_t shape[] = {1, seq, width}, strides[] = {seq * width, width, 1};
      auto ptr = static_cast<uint16_t *>(const_cast<void *>(t.data())) + first * width;
      auto tensor = aclCreateTensor(shape, 3, ACL_BF16, strides, 0, ACL_FORMAT_ND, shape, 3, ptr);
      require(tensor, "direct tensor");
      return tensor;
    };
    const auto first = page_id * a.k_cache.size(1);
    auto q = desc(a.q, 1, 0), out = desc(a.out, 1, 0);
    const aclTensor *keys[] = {desc(a.k_cache, n, first)}, *values[] = {desc(a.v_cache, n, first)};
    auto k = aclCreateTensorList(keys, 1), v = aclCreateTensorList(values, 1);
    auto len = aclCreateIntArray(&n, 1);
    require(k && v && len, "direct descriptors");
    uint64_t bytes = 0;
    aclOpExecutor *executor = nullptr;
    char layout[] = "BSH";
    check(aclnnIncreFlashAttentionV4GetWorkspaceSize(q, k, v, nullptr, nullptr, len,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
        a.q.size(2), scale, layout, a.k_cache.size(2), 0, 0, out, &bytes, &executor));
    require(bytes <= c.workspace_size_in_bytes && executor, "direct workspace");
    check(aclnnIncreFlashAttentionV4(c.workspace, bytes, executor, c.stream));
    aclDestroyTensor(q);
    aclDestroyTensor(out);
    aclDestroyTensorList(k);
    aclDestroyTensorList(v);
    aclDestroyIntArray(len);
  }
};
#endif

void exercise(Context c, aclrtStream other, aclrtStream foreign, size_t heads, int32_t n,
              size_t offset = 0, bool padded = false) {
  const size_t page = 256, rows = heads * 128, cache = 4 * page * 1024;
  const size_t columns = n > 256 || padded ? 2 : 1;
  Buffer<uint16_t> q(rows), k(cache), v(cache), a(rows), b(rows), z(rows);
  Buffer<int32_t> lens(1), ids(columns);
  uint32_t seed = 71238;
  for (auto *buf : {&q, &k, &v}) {
    for (size_t i = 0; i < buf->host.size() - 512; ++i) {
      seed = seed * 1664525u + 1013904223u;
      float f = (int(seed >> 16) - 32768) / (buf == &v ? 65536.f : 32768.f);
      uint32_t bits;
      std::memcpy(&bits, &f, 4);
      buf->host[i + offset] = bits >> 16;
    }
    buf->upload();
  }
  lens.host[0] = n;
  ids.host[0] = 2;
  ids.host[1] = padded ? -1 : 0;
  lens.upload();
  ids.upload();
  a.upload();
  b.upload();
  z.upload();
  Tensor::Shape shape{1, 1, heads, 128};
  auto x = q.view(shape, offset), key = k.view({4, page, 8, 128}, offset);
  auto val = v.view({4, page, 8, 128}, offset), y = a.view(shape), out = b.view(shape, offset);
  auto dl = lens.view({1}), dt = ids.view({1, columns});
  auto hl = Tensor(lens.host.data(), {1}, i32, cpu);
  auto ht = Tensor(ids.host.data(), {1, columns}, i32, cpu);
  const auto &reg = sdk::global_registry();
  D::Args da{x, key, val, out};
  da.cache_seqlens.emplace(dl);
  da.block_table.emplace(dt);
  H::Args ha{x, key, val, y, hl, ht};
  const double scale = offset ? 0.125 : 1. / std::sqrt(128.);
  D::Attrs attr{};
  attr.softmax_scale = scale;
  attr.logical_kv_upper_bound = page * columns;
  H::Attrs hattr{0, scale};
  auto d = reg.prepare<D>(c, da, attr, gpu_indices);
  require(d.provider_id() == gpu_indices.provider_id, "device provider");
  std::cout << "CASE " << heads << ' ' << n << ' ' << offset << ' ' << columns << ' '
            << d.provider_id() << '\n';

  auto measure = [&](auto &plan, const auto &args, Context &ctx, unsigned count) {
    expected = ctx.stream;
    const auto before = hits;
    const auto start = std::chrono::steady_clock::now();
    plan.run(ctx, args);
    check(aclrtSynchronizeStream(ctx.stream));
    const auto end = std::chrono::steady_clock::now();
    require(hits == before + count, "wrong ACLNN submission count");
    return std::chrono::duration<double, std::micro>(end - start).count();
  };
  auto reject = [&](Context ctx, const D::Args &args) {
    const auto before = hits;
    require(!d.run_if_supported(ctx, args, attr) && hits == before, "invalid binding ran");
  };
  Context bad = c;
  bad.stream = nullptr;
  reject(bad, da);
  bad.stream = foreign;
  reject(bad, da);
  bad = c;
  bad.workspace_size_in_bytes = 1;
  reject(bad, da);
  bad = c;
  bad.workspace = key.data();
  reject(bad, da);
  bad.workspace = static_cast<char *>(c.workspace) + 1;
  reject(bad, da);
  auto bind = [&](const Tensor &dst) {
    D::Args args{x, key, val, dst};
    args.cache_seqlens.emplace(dl);
    args.block_table.emplace(dt);
    return args;
  };
  reject(c, bind(x));
  reject(c, bind(q.view(shape, 64)));
  auto alias = bind(Tensor(out.data(), shape, bf, npu, {1, 1, 0, 1}));
  require(!reg.can_prepare<D>(c, alias, attr, gpu_indices), "overlapping output accepted");
  auto partial = attr;
  partial.window_size = {1, 0};
  require(!reg.can_prepare<D>(c, da, partial, gpu_indices), "local window accepted");
  b.verify();

  // Independent double-precision softmax on the exact BF16 inputs.
  std::vector<double> ref(rows);
  for (size_t h = 0; h < heads && n; ++h) {
    std::vector<double> scores(n);
    auto src = [&](int i) {
      return offset + ((size_t(ids.host[i / page]) * page + i % page) * 8 + h / (heads / 8)) * 128;
    };
    for (int i = 0; i < n; ++i) {
      for (int j = 0; j < 128; ++j)
        scores[i] += unpack(q.host[offset + 128 * h + j]) * unpack(k.host[src(i) + j]);
      scores[i] *= scale;
    }
    const auto peak = *std::max_element(scores.begin(), scores.end());
    double sum = 0;
    for (auto &score : scores) sum += score = std::exp(score - peak);
    for (int j = 0; j < 128; ++j)
      for (int i = 0; i < n; ++i) ref[h * 128 + j] += scores[i] / sum * unpack(v.host[src(i) + j]);
  }
  auto verify = [&](const auto &buf, size_t off) {
    const auto data = buf.read();
    double max_abs = 0;
    for (size_t i = 0; i < data.size(); ++i) {
      if (i < off || i >= off + rows) {
        require(data[i] == buf.host[i], "guard overwritten");
        continue;
      }
      const auto err = std::abs(unpack(data[i]) - ref[i - off]);
      require(std::isfinite(err), "nonfinite output");
      max_abs = std::max(max_abs, err);
      if (!n) require(data[i] == 0, "empty row not zero");
    }
    std::cout << "max_abs=" << max_abs << '\n';
    require(max_abs <= 0.002, "attention reference mismatch");
    return data;
  };
  measure(d, da, c, n != 0);
  const auto answer = verify(b, offset);
  Context rebound = c;
  rebound.stream = other;
  auto moved = bind(z.view(shape));
  measure(d, moved, rebound, n != 0);
  verify(z, 0);
  if (n && n <= 256) {
    auto h = reg.prepare<H>(c, ha, hattr, cpu_indices);
    require(h.provider_id() == cpu_indices.provider_id, "host provider");
    measure(h, ha, c, 1);
    const auto result = verify(a, 0);
    require(std::equal(result.begin(), result.begin() + rows, answer.begin() + offset),
            "host and device controls disagree");
    int32_t invalid = -1;
    H::Args changed{x, key, val, y, hl, Tensor(&invalid, {1, 1}, i32, cpu)};
    require(!h.run_if_supported(c, changed, hattr), "bad host page accepted");
    std::cout << "HOST " << h.provider_id() << '\n';
#ifdef KV_COMPARE_HEADS
    if (!offset && !padded) {
      using V = contracts::PagedCausalDecode;
      V::Args va{x, key, val, dl, dt, z.view(shape)};
      auto fast = reg.prepare<V>(c, va, {0, scale},
          Policy{"ascend_vector.ascend.attention.paged_causal_decode.heads"});
      auto base = reg.prepare<H>(c, ha, hattr);
      require(base.provider_id() == "ascend_vector.ascend.attention.attention_paged_decode_cpu_control.native",
              "default changed");
      std::cout << "BASE " << base.provider_id() << " FAST " << fast.provider_id() << '\n';
      measure(base, ha, c, 0);
      const auto old = verify(a, 0);
      measure(fast, va, c, 0);
      const auto heads_result = verify(z, 0);
      require(old == heads_result, "scalar baselines differ");
      size_t diffs = 0;
      for (size_t i = 0; i < rows; ++i) diffs += old[i] != result[i];
      std::cout << "BF16_DIFF " << diffs << '/' << rows << '\n';
      Direct direct{n, ids.host[0], scale};
      measure(direct, ha, c, 1);
      require(verify(a, 0) == result, "direct V4 mismatch");
      for (int i = -6; i < 24; ++i) {
        double t[5]{};
        for (int j = 0; j < 5; ++j) {
          const int slot = (i % 2) ? 4 - j : j;
          if (slot == 0) t[0] = measure(base, ha, c, 0);
          if (slot == 1) t[1] = measure(fast, va, c, 0);
          if (slot == 2) t[2] = measure(h, ha, c, 1);
          if (slot == 3) t[3] = measure(d, da, c, 1);
          if (slot == 4) t[4] = measure(direct, ha, c, 1);
        }
        if (i >= 0) std::cout << "US " << i << ' ' << t[0] << ' ' << t[1] << ' ' << t[2] << ' ' << t[3] << ' ' << t[4] << '\n';
      }
      verify(a, 0);
      verify(z, 0);
      verify(b, 0);
    }
#endif
  } else {
    require(!reg.can_prepare<H>(c, ha, hattr, cpu_indices), "unqualified host controls");
  }
  q.verify();
  k.verify();
  v.verify();
  lens.verify();
  ids.verify();
  std::cout << "PASS hits=" << hits << '\n';
}
} // namespace

extern "C" aclnnStatus aclnnIncreFlashAttentionV4(void *p, uint64_t n, aclOpExecutor *e,
                                                  const aclrtStream s) {
  static auto real = reinterpret_cast<decltype(&aclnnIncreFlashAttentionV4)>(
      dlsym(RTLD_NEXT, "aclnnIncreFlashAttentionV4"));
  Dl_info info{};
  if (!real || !dladdr(reinterpret_cast<void *>(real), &info) ||
      !std::strstr(info.dli_fname, "/libopapi.so") || expected != s) return -1;
  if (!hits) std::cout << "ACLNN " << info.dli_fname << ' ' << n << '\n';
  ++hits;
  return real(p, n, e, s);
}

int main() try {
  std::cout << std::unitbuf;
  check(aclInit(nullptr));
  uint32_t count = 0;
  check(aclrtGetDeviceCount(&count));
  require(count == 1, "single-device isolation required");
  aclrtContext owner{}, foreign{};
  aclrtStream first{}, other{}, wrong{};
  check(aclrtCreateContext(&owner, 0));
  check(aclrtCreateStream(&first));
  check(aclrtCreateStream(&other));
  check(aclrtCreateContext(&foreign, 0));
  check(aclrtCreateStream(&wrong));
  check(aclrtSetCurrentContext(owner));
  {
    Context c(npu);
    c.stream = first;
    c.workspace_size_in_bytes = 20u << 20;
    auto ws = allocate(c.workspace_size_in_bytes);
    c.workspace = ws.get();
    for (int n : {23, 55, 87, 1, 256, 257, 0}) exercise(c, other, wrong, 40, n);
    exercise(c, other, wrong, 16, 23);
    exercise(c, other, wrong, 32, 87);
    exercise(c, other, wrong, 40, 55, 1);
    exercise(c, other, wrong, 40, 2, 0, true);
  }
  check(aclrtDestroyStream(first));
  check(aclrtDestroyStream(other));
  check(aclrtSetCurrentContext(foreign));
  check(aclrtDestroyStream(wrong));
  check(aclrtDestroyContext(foreign));
  check(aclrtSetCurrentContext(owner));
  check(aclrtDestroyContext(owner));
  check(aclFinalize());
  std::cout << "DONE " << hits << '\n';
} catch (const std::exception &e) {
  std::cerr << e.what() << '\n';
  return 1;
}
