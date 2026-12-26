#include <infini/ops/contracts/layer_norm_backward.h>
#include <acl/acl.h>
#include <aclnnop/aclnn_layer_norm_backward.h>
#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace infini::ops;
using Op = contracts::LayerNormBackward;
using BF = infini::rt::BFloat16;
using FP = infini::rt::Float16;
const Device device(Device::Type::kAscend, 0);
const Policy direct{"ascend.aclnn.layer_norm_backward.direct"};
unsigned submissions = 0;
aclrtStream expected_stream{};

void require(bool ok, const char *message) {
  if (!ok) throw std::runtime_error(message);
}

void check(aclError rc) {
  if (rc) throw std::runtime_error("ACL status " + std::to_string(rc));
}
} // namespace

extern "C" aclnnStatus aclnnLayerNormBackward(void *scratch, uint64_t bytes,
                                              aclOpExecutor *executor, aclrtStream stream) {
  static auto run = [] {
    auto *p = dlsym(RTLD_NEXT, "aclnnLayerNormBackward");
    Dl_info info{};
    require(p && dladdr(p, &info) && std::strstr(info.dli_fname, "/libopapi.so"),
            "unexpected ACLNN symbol owner");
    std::cout << "aclnnLayerNormBackward from " << info.dli_fname << '\n';
    return reinterpret_cast<decltype(&aclnnLayerNormBackward)>(p);
  }();
  require(stream == expected_stream && scratch && bytes <= (32u << 20), "bad ACLNN binding");
  ++submissions;
  return run(scratch, bytes, executor, stream);
}

namespace {
std::shared_ptr<void> allocate(std::size_t bytes) {
  void *p = nullptr;
  check(aclrtMalloc(&p, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
  return {p, [](void *q) { aclrtFree(q); }};
}

template<class T> T encode(double x) {
  if constexpr (std::is_same_v<T, float>) return static_cast<float>(x);
  else return T::FromFloat(static_cast<float>(x));
}

template<class T> struct Buffer {
  std::vector<T> host;
  std::shared_ptr<void> mem;
  std::size_t offset;

  Buffer(std::size_t n, std::size_t shift)
      : host(n + 32, encode<T>(-97)), mem(allocate(host.size() * sizeof(T))), offset(shift) {}

  T &operator[](std::size_t i) { return host[offset + i]; }

  void upload() const {
    auto bytes = host.size() * sizeof(T);
    check(aclrtMemcpy(mem.get(), bytes, host.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }

  Tensor view(const Tensor::Shape &shape) const {
    auto type = std::is_same_v<T, float> ? DataType::kFloat32 :
                std::is_same_v<T, BF> ? DataType::kBFloat16 : DataType::kFloat16;
    return Tensor(static_cast<T *>(mem.get()) + offset, shape, type, device);
  }

  void verify(const char *name) const {
    auto out = host;
    auto bytes = host.size() * sizeof(T);
    check(aclrtMemcpy(out.data(), bytes, mem.get(), bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    for (std::size_t i = 0; i < out.size(); ++i)
      if (std::memcmp(&out[i], &host[i], sizeof(T)))
        throw std::runtime_error(std::string(name) + " mismatch at " + std::to_string(i));
  }
};

template<class T> struct Sample {
  std::size_t rows, cols;
  Buffer<T> x, dy, w, dx, dw, db;
  Buffer<float> mu, inv;
  Tensor::Shape shape, stats;

  Sample(std::size_t r, std::size_t n, std::size_t shift, int mask, bool affine, bool rank3)
      : rows(r), cols(n), x(r*n, shift), dy(r*n, shift), w(n, shift),
        dx(r*n, shift), dw(n, shift), db(n, shift), mu(r, shift), inv(r, shift),
        shape{r, n}, stats{r, 1} {
    if (rank3) {
      const auto batch = r % 2 ? 1u : 2u;
      shape = {batch, r / batch, n};
      stats = {batch, r / batch, 1};
    }
    // Binary fractions make both row sums and column sums exactly representable
    // in FP32. The late small contributions expose premature storage rounding.
    std::vector<double> sum_w(n), sum_b(n);
    for (std::size_t j = 0; j < n; ++j) w[j] = encode<T>(1 + j % 4);
    for (std::size_t i = 0; i < r; ++i) {
      mu[i] = shift ? 0.25f : 0;
      inv[i] = shift ? 0.5f : 1;
      const double scale = (i == 0 ? 1.0 : 1.0 / 1024);
      double sum = 0, dot = 0;
      for (std::size_t j = 0; j < n; ++j) {
        const double a = j % 2 ? 1 : -1;
        const double b = (j % 4 < 2 ? scale : -scale);
        const double z = (a - mu[i]) * inv[i];
        const double g = b * (affine ? 1 + j % 4 : 1);
        x[i*n+j] = encode<T>(a);
        dy[i*n+j] = encode<T>(b);
        sum += g;
        dot += g * z;
        sum_w[j] += b * z;
        sum_b[j] += b;
      }
      if (mask & 1) {
        for (std::size_t j = 0; j < n; ++j) {
          const double z = ((j % 2 ? 1 : -1) - mu[i]) * inv[i];
          const double g = (j % 4 < 2 ? scale : -scale) * (affine ? 1 + j % 4 : 1);
          dx[i*n+j] = encode<T>((g - sum/n - z*dot/n) * inv[i]);
        }
      }
    }
    for (std::size_t j = 0; j < n; ++j) {
      if (mask & 2) dw[j] = encode<T>(sum_w[j]);
      if (mask & 4) db[j] = encode<T>(sum_b[j]);
    }
    x.upload(); dy.upload(); w.upload(); mu.upload(); inv.upload();
  }

  void poison() {
    for (auto *dst : {&dx, &dw, &db}) {
      auto saved = dst->host;
      std::fill(dst->host.begin(), dst->host.end(), encode<T>(-97));
      dst->upload();
      dst->host.swap(saved);
    }
  }

  Op::Args args(int mask, bool affine) const {
    Op::Args a{dy.view(shape), x.view(shape), mu.view(stats), inv.view(stats), {}, {}, {}, {}};
    if (affine) a.weight.emplace(w.view({cols}));
    if (mask & 1) a.grad_input.emplace(dx.view(shape));
    if (mask & 2) a.grad_weight.emplace(dw.view({cols}));
    if (mask & 4) a.grad_bias.emplace(db.view({cols}));
    return a;
  }

  void verify() const {
    x.verify("x"); dy.verify("dy"); w.verify("weight"); mu.verify("mean");
    inv.verify("rstd"); dx.verify("dx"); dw.verify("dw"); db.verify("db");
  }
};

// Each perturbation disappears if its statistic is converted to the
// storage dtype before subtraction or multiplication. Even columns probe
// the mean alone, odd columns require both low bits to survive cancellation.
template<class T>
void saved_bits(const Context &c) {
  constexpr std::size_t width = 1024;
  constexpr float delta = 1.f / 4096;
  Buffer<T> x(2 * width, 1), dy(2 * width, 1), dw(width, 1);
  Buffer<float> mean(2, 1), inv(2, 1);
  mean[0] = 1 - delta;
  mean[1] = 1;
  inv[0] = 1;
  inv[1] = 1 + delta;
  dw.upload();
  for (std::size_t j = 0; j < width; ++j) {
    x[j] = x[width + j] = encode<T>(j % 2 ? 0 : 1);
    dy[j] = encode<T>(1);
    dy[width + j] = encode<T>(-1);
    dw[j] = encode<T>(j % 2 ? 2 * delta : delta);
  }
  x.upload(); dy.upload(); mean.upload(); inv.upload();
  Op::Args args{dy.view({2, width}), x.view({2, width}), mean.view({2, 1}),
                inv.view({2, 1}), {}, {}, dw.view({width}), {}};
  auto plan = sdk::global_registry().prepare<Op>(c, args, {false, true, false}, direct);
  expected_stream = c.stream;
  auto before = submissions;
  plan.run(c, args);
  check(aclrtSynchronizeStream(c.stream));
  require(submissions == before + 1, "missing saved-statistics submission");
  x.verify("x"); dy.verify("dy"); mean.verify("mean"); inv.verify("rstd");
  dw.verify("saved statistics low bits");
  std::cout << "FP32 saved statistics low bits PASS type=" << int(args.input.dtype()) << '\n';
}

template<class T>
void exercise(Context c, aclrtStream other, aclrtStream foreign, std::size_t r, std::size_t n,
              int mask, bool affine, bool rank3) {
  const auto &reg = sdk::global_registry();
  Op::Attrs attrs{bool(mask & 1), bool(mask & 2), bool(mask & 4)};
  Sample<T> first(r, n, 0, mask, affine, rank3), second(r, n, 1, mask, affine, rank3);
  auto a = first.args(mask, affine);
  auto plan = reg.prepare<Op>(c, a, attrs, direct);
  require(plan.provider_id() == direct.provider_id, "provider miss");
  std::cout << direct.provider_id << " type=" << int(a.input.dtype()) << " rows=" << r
            << " width=" << n << " mask=" << mask << " affine=" << affine << '\n';
  auto before = submissions;
  if (mask == 7) {
    auto miss = [&](Context ctx, const Op::Args &bad) {
      require(!plan.run_if_supported(ctx, bad, attrs), "invalid binding submitted");
    };
    auto ctx = c;
    ctx.stream = nullptr;
    miss(ctx, a);
    ctx.stream = foreign;
    miss(ctx, a);
    ctx = c;
    ctx.workspace_size_in_bytes = plan.workspace_size_in_bytes() - 1;
    miss(ctx, a);
    ctx = c;
    ctx.workspace = static_cast<char *>(c.workspace) + 1;
    miss(ctx, a);
    ctx = c;
    ctx.workspace = a.input.data();
    miss(ctx, a);
    auto bad = a;
    bad.grad_bias->data() = bad.grad_weight->data();
    miss(c, bad);
    auto overlap = a;
    overlap.grad_input->data() = static_cast<T *>(overlap.input.data()) + 1;
    miss(c, overlap);
    auto missing = a;
    missing.grad_weight.reset();
    miss(c, missing);
    Tensor reduced(a.mean.data(), first.stats, DataType::kFloat16, device);
    miss(c, {a.grad_out, a.input, reduced, a.rstd, a.weight, a.grad_input,
             a.grad_weight, a.grad_bias});
    Tensor padded(a.input.data(), {r,n}, a.input.dtype(), device, {std::ptrdiff_t(n+1),1});
    Tensor stats(a.mean.data(), {r,1}, DataType::kFloat32, device);
    auto gradient = first.dy.view({r,n});
    auto output = first.dx.view({r,n});
    require(!reg.can_prepare<Op>(c, {gradient, padded, stats, first.inv.view({r,1}),
                                     a.weight, output, a.grad_weight, a.grad_bias},
                                 attrs, direct), "padded layout accepted");
    auto shape_miss = [&](std::size_t rows, std::size_t width) {
      Tensor x(nullptr, {rows, width}, a.input.dtype(), device);
      Tensor stat(nullptr, {rows, 1}, DataType::kFloat32, device);
      Tensor vec(nullptr, {width}, a.input.dtype(), device);
      Op::Args big{x, x, stat, stat, vec, x, vec, vec};
      require(bool(Op::validate(c, big, {}, false)), "bad metadata test");
      require(!reg.can_prepare<Op>(c, big, {}, direct), "oversized binding accepted");
    };
    shape_miss(8193, 1);
    shape_miss(1, 4097);
    shape_miss(4096, 2049);
    require(submissions == before, "rejected call reached ACLNN");
  }
  auto run = [&](Context ctx, Sample<T> &s) {
    s.poison();
    expected_stream = ctx.stream;
    plan.run(ctx, s.args(mask, affine));
    check(aclrtSynchronizeStream(ctx.stream));
    s.verify();
  };
  run(c, first);
  Context rebound = c;
  auto scratch = allocate(c.workspace_size_in_bytes);
  rebound.stream = other;
  rebound.workspace = scratch.get();
  run(rebound, second);
  run(c, first);
  require(submissions == before + (mask ? 3 : 0), "unexpected submission count");
}
} // namespace

int main(int argc, char **argv) try {
  std::cout << std::unitbuf;
  check(aclInit(nullptr));
  std::uint32_t count = 0;
  check(aclrtGetDeviceCount(&count));
  require(count == 1, "isolate one device");
  aclrtContext owner{}, foreign{};
  aclrtStream first{}, second{}, wrong{};
  check(aclrtCreateContext(&owner, 0));
  check(aclrtCreateStream(&first));
  check(aclrtCreateStream(&second));
  check(aclrtCreateContext(&foreign, 0));
  check(aclrtCreateStream(&wrong));
  check(aclrtSetCurrentContext(owner));
  {
    const bool variant = argc == 2 && std::string(argv[1]) == "--variant-only";
    require(sdk::global_registry().has_default(Op::key, device.type()) != variant, "bad default");
    Context c(device);
    c.stream = first;
    c.workspace_size_in_bytes = 32u << 20;
    auto storage = allocate(c.workspace_size_in_bytes);
    c.workspace = storage.get();
    saved_bits<BF>(c);
    saved_bits<FP>(c);
    for (int mask = 0; mask < 8; ++mask) {
      exercise<BF>(c, second, wrong, 17, 64, mask, true, false);
      exercise<FP>(c, second, wrong, 18, 128, mask, false, true);
    }
    exercise<float>(c, second, wrong, 32, 256, 7, true, false);
    exercise<BF>(c, second, wrong, 1025, 1024, 7, true, true);
    exercise<FP>(c, second, wrong, 1025, 1024, 7, true, true);
    exercise<BF>(c, second, wrong, 4096, 1152, 7, true, true);
    exercise<FP>(c, second, wrong, 4096, 1152, 7, true, true);
  }
  check(aclrtDestroyStream(first));
  check(aclrtDestroyStream(second));
  check(aclrtSetCurrentContext(foreign));
  check(aclrtDestroyStream(wrong));
  check(aclrtDestroyContext(foreign));
  check(aclrtSetCurrentContext(owner));
  check(aclrtDestroyContext(owner));
  check(aclFinalize());
  std::cout << "PASS actual aclnnLayerNormBackward submissions=" << submissions << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << '\n';
  return 1;
}
