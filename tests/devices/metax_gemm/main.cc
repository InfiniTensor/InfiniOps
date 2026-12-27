#include <infini/ops/contracts/gemm.h>
#include <infini/ops/local_providers.h>
#include <mcblas/mcblas.h>

#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <type_traits>

// Test-only linker wrapper. Make the runtime reject exactly one launch,
// leaving the provider and its last-error check unchanged.
namespace {
thread_local bool fail_launch = false;
thread_local mcError_t launch_status = mcSuccess;
}
extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **,
                                           std::size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block,
                                           void **args, std::size_t shared, mcStream_t stream) {
  if (!fail_launch) return __real_mcLaunchKernel(fn, grid, block, args, shared, stream);
  fail_launch = false;
  launch_status = __real_mcLaunchKernel(fn, grid, dim3(0), args, shared, stream);
  return launch_status;
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Gemm = contracts::Gemm;
using Bits = std::uint16_t;
constexpr auto bf16 = DataType::kBFloat16;
const Policy blas{std::string("pilot.metax.gemm.0:") + Gemm::hash};

const Policy parallel{"metax_maca.metax.linear_algebra.gemm.parallel"};

#include "vision_pv.h"

Bits encode(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  return Bits((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float decode(Bits x) {
  const auto bits = std::uint32_t(x) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

struct Storage {
  std::vector<Bits> host;
  std::unique_ptr<void, decltype(&mcFree)> device{nullptr, mcFree};
  explicit Storage(std::size_t count) : host(count + 16, 0x7fc1) {
    void *ptr = nullptr;
    check(mcMalloc(&ptr, host.size() * sizeof(Bits)));
    device.reset(ptr);
  }
  void upload() const {
    check(mcMemcpy(device.get(), host.data(), host.size() * sizeof(Bits), mcMemcpyHostToDevice));
  }
  void verify(bool nan_payload = false) const {
    std::vector<Bits> got(host.size());
    check(mcMemcpy(got.data(), device.get(), got.size() * sizeof(Bits), mcMemcpyDeviceToHost));
    for (std::size_t i = 0; i < got.size(); ++i) {
      if (nan_payload && std::isnan(decode(got[i])) && std::isnan(decode(host[i])))
        continue;
      if (got[i] != host[i] && !(decode(got[i]) == 0 && decode(host[i]) == 0))
        throw std::runtime_error("BF16 mismatch at " + std::to_string(i) + " got " +
                                 std::to_string(decode(got[i])) + " expected " +
                                 std::to_string(decode(host[i])));
    }
  }
};

// Logical strides are independent of whether the transpose is expressed by
// metadata or by a GEMM attribute. Include guards on both ends of every view.
struct Matrix {
  Storage data;
  std::size_t rows, cols, offset;
  Tensor::Stride rs, cs;
  Matrix(std::size_t m, std::size_t n, bool column, std::size_t start, int padding = 0)
      : data(m * n + padding * (column ? n : m)), rows(m), cols(n), offset(start),
        rs(column ? 1 : n + padding), cs(column ? m + padding : 1) {}
  Bits &at(std::size_t i, std::size_t j) { return data.host[offset + i * rs + j * cs]; }
  Tensor view(Device d, bool transpose = false) const {
    auto *ptr = static_cast<Bits *>(data.device.get()) + offset;
    if (transpose) return Tensor(ptr, {cols, rows}, bf16, d, {cs, rs});
    return Tensor(ptr, {rows, cols}, bf16, d, {rs, cs});
  }
  void fill(unsigned seed) {
    for (std::size_t i = 0; i < rows; ++i)
      for (std::size_t j = 0; j < cols; ++j) {
        seed = seed * 1664525u + 1013904223u;
        at(i, j) = encode(float(int(seed >> 29) - 4) / 4);
      }
  }
};

#include "vision_down.h"
#include "ordered.h"

// A pure address change must not alter the order of FP32 additions. The
// nonzero entries are exactly representable, including the expected sums.
void check_rebind(const sdk::Registry &registry, const Context &ctx, std::size_t width,
                  bool column, bool opt_in = false) {
  Matrix a(3, width, false, 8), a2(3, width, false, 1);
  Matrix b(width, 8, column, 8), b2(width, 8, column, 1);
  const float large = 0x1p127f;
  for (std::size_t k = 0; k < width; ++k) {
    const float sign = k == 0 ? 1.f : k == 1 ? -1.f : 0.f;
    a.at(0, k) = a2.at(0, k) = encode(k == 2 ? 1.f : sign * 0x1p25f);
    a.at(1, k) = a2.at(1, k) = encode(k == 2 ? large : sign * large);
    // The third row forces overflow within one lane even for grouped loads.
    a.at(2, k) = a2.at(2, k) = encode(k == 512 ? large : sign * large);
    for (int j = 0; j < 8; ++j) b.at(k, j) = b2.at(k, j) = encode(1.f);
  }
  for (auto *matrix : {&a, &a2, &b, &b2}) matrix->data.upload();
  Matrix y(3, 8, false, 8);
  Gemm::Attrs attrs;
  attrs.allow_reduced_precision_reduction = true;
  auto plan = registry.prepare<Gemm>(ctx, {a.view(ctx.device), b.view(ctx.device), y.view(ctx.device)}, attrs,
                                     opt_in ? parallel : Policy{});
  require(plan.provider_id() == (opt_in ? parallel.provider_id : "metax_maca.metax.linear_algebra.gemm.strided"),
          "wrong provider");
  for (int mask : {0, 2, 1, 3, 0}) {
    y.data.upload();
    plan.call(ctx, {(mask & 1 ? a2 : a).view(ctx.device), (mask & 2 ? b2 : b).view(ctx.device),
                    y.view(ctx.device)});
    check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
    Bits got[24];
    check(mcMemcpy(got, static_cast<Bits *>(y.data.device.get()) + y.offset, sizeof(got),
                   mcMemcpyDeviceToHost));
    std::cout << "rebind width=" << width << " column=" << column << " offset_mask=" << mask
              << " cancellation=" << decode(got[0]) << " overflow=" << decode(got[8]) << std::endl;
    for (int j = 0; j < 8; ++j)
      require(got[j] == encode(1.f) && got[8 + j] == encode(large) &&
              got[16 + j] == encode(large), "rebind reduction changed");
  }
}

// Each query selects one feature, including the last 8 of the 72-wide row.
// The keys encode the head, token and feature independently of device math.
template<class T, std::size_t h = 8>
void check_interleaved_qk(const sdk::Registry &registry, const Context &ctx) {
  constexpr bool fp32 = std::is_same_v<T, float>;
  constexpr auto dtype = fp32 ? DataType::kFloat32 : bf16;
  constexpr std::size_t n = 4096, k = 72;
  const auto value = [](std::size_t head, std::size_t token, std::size_t feature) -> T {
    const float x = float(1 + (head * 23 + token * 17 + feature) % 251);
    if constexpr (fp32) return x + 0.125f;
    else return encode(x);
  };
  std::vector<T> q(n * h * k), key(q.size());
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < h; ++j) {
      const auto base = (i * h + j) * k;
      q[base + i % k] = fp32 ? T(1) : T(encode(1.f));
      for (std::size_t p = 0; p < k; ++p) key[base + p] = value(j, i, p);
    }
  const auto allocate = [](std::size_t count) {
    void *ptr{};
    check(mcMalloc(&ptr, count * sizeof(T)));
    return std::unique_ptr<void, decltype(&mcFree)>(ptr, mcFree);
  };
  auto a = allocate(q.size()), b = allocate(key.size()), y = allocate(h * n * n);
  check(mcMemcpy(a.get(), q.data(), q.size() * sizeof(T), mcMemcpyHostToDevice));
  check(mcMemcpy(b.get(), key.data(), key.size() * sizeof(T), mcMemcpyHostToDevice));
  const auto d = ctx.device;
  const Tensor left(a.get(), {h, n, k}, dtype, d, {k, h * k, 1});
  const Tensor right(b.get(), {h, k, n}, dtype, d, {k, 1, h * k});
  const Tensor out(y.get(), {h, n, n}, dtype, d);
  Gemm::Attrs attrs;
  attrs.full_fp32 = fp32;
  attrs.alpha = 1.f;
  const Tensor overlap(a.get(), {h, n, k}, dtype, d, {k - 1, h * k, 1});
  const Tensor short_k(a.get(), {h, n, k - 1}, dtype, d, {k, h * k, 1});
  const Tensor short_b(b.get(), {h, k - 1, n}, dtype, d, {k, 1, h * k});
  const Tensor alias(a.get(), {h, n, n}, dtype, d);
  require(!registry.can_prepare<Gemm>(ctx, {overlap, right, out}, attrs), "overlapping heads");
  require(!registry.can_prepare<Gemm>(ctx, {short_k, short_b, out}, attrs), "unexpected K");
  require(!registry.can_prepare<Gemm>(ctx, {left, right, alias}, attrs), "QK output alias");
  auto other = attrs;
  other.alpha = 0.5f;
  require(!registry.can_prepare<Gemm>(ctx, {left, right, out}, other), "unexpected QK scale");
  other = attrs;
  other.allow_split_k = false;
  require(!registry.can_prepare<Gemm>(ctx, {left, right, out}, other), "unexpected QK policy");

  if constexpr (h == 16) {
    const Tensor dk(a.get(), {h, k, n}, dtype, d);
    require(!registry.can_prepare<Gemm>(ctx, {right, out, dk}, attrs), "direct dKt accepted");
    const Tensor padded(b.get(), {h, k, n}, dtype, d, {k, 1, h * k + 1});
    require(!registry.can_prepare<Gemm>(ctx, {left, padded, out}, attrs), "padded B accepted");
    other = attrs;
    other.full_fp32 = false;
    require(!registry.can_prepare<Gemm>(ctx, {left, right, out}, other), "TF32 scores accepted");
    other = attrs;
    other.trans_a = 1;
    require(!registry.can_prepare<Gemm>(ctx, {right, right, out}, other), "trans_a accepted");
    mcDeviceProp_t props{};
    int version = 0;
    check(mcRuntimeGetVersion(&version));
    check(mcGetDeviceProperties(&props, ctx.device.index()));
    if (version != 3050 || std::string(props.name) != "MetaX C500") {
      require(!registry.can_prepare<Gemm>(ctx, {left, right, out}, attrs), "unguarded scores");
      return;
    }
  }

  std::vector<T> plane(n * n);
  for (bool transposed : {false, true}) {
    const Tensor bt(b.get(), {h, n, k}, dtype, d, {k, h * k, 1});
    const Gemm::Args args{left, transposed ? bt : right, out};
    attrs.trans_b = transposed;
    attrs.allow_reduced_precision_reduction = !fp32 && !transposed;
    if (h == 16 && transposed) {
      require(!registry.can_prepare<Gemm>(ctx, args, attrs), "trans_b accepted");
      continue;
    }
    auto plan = registry.prepare<Gemm>(ctx, args, attrs);
    require(plan.provider_id() == blas.provider_id && !plan.workspace_size_in_bytes(),
            "expected direct strided mcBLAS QK");
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    check(mcMemsetAsync(y.get(), h == 16 ? 0xff : 0, h * n * n * sizeof(T), stream));
    plan.call(ctx, args);
    check(mcStreamSynchronize(stream));
    for (std::size_t j = 0; j < h; ++j) {
      check(mcMemcpy(plane.data(), static_cast<T *>(y.get()) + j * n * n,
                     plane.size() * sizeof(T), mcMemcpyDeviceToHost));
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t col = 0; col < n; ++col)
          require(plane[i * n + col] == value(j, col, i % k), "wrong interleaved QK");
    }
    std::cout << "PASS interleaved QK heads=" << h << " fp32=" << fp32
              << " trans_b=" << transposed << std::endl;
  }
}

// SDPA backward promotes the probabilities and output gradient to FP32.
// A permutation checks every head, token and feature without another GEMM.
void check_transposed_fp32(const sdk::Registry &registry, Context ctx) {
  constexpr std::size_t h = 8, n = 4096, w = 72, count = h * n * w;
  constexpr auto dtype = DataType::kFloat32;
  const auto source = [](std::size_t head, std::size_t row) {
    return (row * 37 + head * 19 + 1) % n;
  };
  std::vector<float> prob(h * n * n), grad(count + 2), expected(count + 2, -1.f);
  for (std::size_t i = 0; i < h; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      prob[(i * n + source(i, j)) * n + j] = 1.f;
      for (std::size_t k = 0; k < w; ++k)
        grad[(i * n + j) * w + k] = float((i * n + j) * w + k + 1) * 0x1p-18f;
    }
  Buffer a(prob), b(grad), y(expected), scratch(std::vector<float>(count + h * w + 1));
  const auto ptr = [](Buffer &v) { return static_cast<float *>(v.storage.get()); };
  const auto d = ctx.device;
  const Tensor left(ptr(a), {h, n, n}, dtype, d, {n * n, 1, n});
  const Tensor raw(ptr(a), {h, n, n}, dtype, d);
  Stream other;
  const auto original = ctx.stream;
  for (bool attr : {false, true}) {
    Gemm::Attrs attrs;
    attrs.full_fp32 = true;
    attrs.trans_a = attr;
    const auto args = [&](int offset) {
      return Gemm::Args{attr ? raw : left, Tensor(ptr(b) + offset, {h, n, w}, dtype, d),
                        Tensor(ptr(y) + offset, {h, n, w}, dtype, d)};
    };
    auto plan = registry.prepare<Gemm>(ctx, args(0), attrs);
    require(plan.provider_id() == blas.provider_id, "unexpected dV provider");
    const auto bytes = plan.workspace_size_in_bytes();
    if (bytes) {
      require(bytes == (count + h * w) * sizeof(float), "unexpected dV workspace");
      ctx.workspace = ptr(scratch);
      ctx.workspace_size_in_bytes = bytes - 1;
      require(!plan.run_if_supported(ctx, args(0), attrs), "short dV workspace");
      ctx.workspace_size_in_bytes = bytes;
      for (auto *alias : {ptr(a) + 4, ptr(b), ptr(y)}) {
        ctx.workspace = alias;
        bool rejected = false;
        try {
          plan.run(ctx, args(0));
        } catch (const std::invalid_argument &) {
          rejected = true;
        }
        require(rejected, "dV workspace overlap accepted");
      }
      ctx.workspace = ptr(scratch);
    }
    const Gemm::Args overlap{args(0).a, args(0).b, Tensor(ptr(b) + 1, {h, n, w}, dtype, d)};
    require(!plan.run_if_supported(ctx, overlap, attrs), "dV output alias accepted");
    for (int offset : {0, 1, 0}) {
      ctx.stream = offset ? other.value : original;
      plan.run(ctx, args(offset));
      check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
      for (std::size_t i = 0; i < h; ++i)
        for (std::size_t j = 0; j < n; ++j)
          for (std::size_t k = 0; k < w; ++k)
            expected[offset + (i * n + j) * w + k] =
                grad[offset + (i * n + source(i, j)) * w + k];
      require(y.matches(expected), "incorrect transposed FP32 dV");
    }
    std::cout << "PASS FP32 dV trans_a=" << attr << " workspace=" << bytes << std::endl;
  }
  require(a.matches(prob) && b.matches(grad), "modified dV inputs");

  // A and B supply different NaN payloads at the same reduction index.
  // A later NaN breaks the tie in the second row or the last feature.
  if (!ctx.workspace_size_in_bytes) return;
  const auto nan = [](std::uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
  };
  prob[7 * n] = prob[7 * n + 1] = nan(0x7fc00123u);
  prob[19 * n + 1] = nan(0x7fc00456u);
  grad[7 * w] = grad[7 * w + w - 1] = nan(0xffc00789u);
  grad[23 * w + w - 1] = nan(0xffc00abcu);
  check(mcMemcpy(ptr(a), prob.data(), 20 * n * sizeof(float), mcMemcpyHostToDevice));
  check(mcMemcpy(ptr(b), grad.data(), 24 * w * sizeof(float), mcMemcpyHostToDevice));
  Gemm::Attrs attrs;
  attrs.full_fp32 = true;
  const Gemm::Args args{left, Tensor(ptr(b), {h, n, w}, dtype, d),
                        Tensor(ptr(y), {h, n, w}, dtype, d)};
  auto plan = registry.prepare<Gemm>(ctx, args, attrs);
  ctx.workspace = ptr(scratch) + 1; // original row-major mcBLAS path
  plan.run(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  const auto reference = y.read();
  check(mcMemset(ptr(y), 0, count * sizeof(float)));
  ctx.workspace = ptr(scratch);
  plan.run(ctx, args);
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  require(y.matches(reference), "dV NaN payload mismatch");
}

void check_failures(const sdk::Registry &registry, const Context &ctx) {
  Matrix a(1, 17408, false, 8), b(17408, 8, false, 8), y(1, 8, false, 8);
  for (int k = 0; k < 17408; ++k) {
    a.at(0, k) = encode(k == 0 ? 1.f : 0.f);
    for (int j = 0; j < 8; ++j) b.at(k, j) = encode(float(j));
  }
  for (auto *matrix : {&a, &b, &y}) matrix->data.upload();
  Gemm::Attrs attrs;
  attrs.allow_reduced_precision_reduction = true;
  const Gemm::Args args{a.view(ctx.device), b.view(ctx.device), y.view(ctx.device)};
  auto plan = registry.prepare<Gemm>(ctx, args, attrs);
  {
    mcCtx_t primary{}, alternate{};
    check(mcCtxGetCurrent(&primary));
    check(mcCtxCreate(&alternate, 0, ctx.device.index()));
    const auto cleanup = [primary](auto c) {
      mcCtxDestroy(c);
      mcCtxSetCurrent(primary);
    };
    const std::unique_ptr<std::remove_pointer_t<mcCtx_t>, decltype(cleanup)> owner(alternate, cleanup);
    Stream other;
    check(mcCtxSetCurrent(primary));
    auto foreign = ctx;
    foreign.stream = other.value;
    require(!registry.can_prepare<Gemm>(foreign, args, attrs), "foreign stream prepared");
    require(!plan.run_if_supported(foreign, args, attrs), "foreign stream rebound");
    bool rejected = false;
    try {
      plan.call(foreign, args);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    require(rejected, "foreign stream submission not rejected");
    check(mcCtxSetCurrent(alternate));
    // Both the active context and its stream changed together. A stream
    // ownership check alone does not identify the preparing context.
    for (int use_default : {0, 1}) {
      foreign.stream = use_default ? nullptr : other.value;
      rejected = false;
      try {
        plan.validate_execution(foreign, args);
      } catch (const std::invalid_argument &) {
        rejected = true;
      }
      require(rejected, "plan accepted another context on the same device");
    }
  }
  y.data.verify();
  std::cout << "PASS foreign context rejected at prepare and rebind" << std::endl;

  check(mcGetLastError());
  fail_launch = true;
  bool threw = false;
  try {
    plan.run_if_supported(ctx, args, attrs);
  } catch (const std::runtime_error &error) {
    threw = true;
    std::cout << "launch exception: " << error.what() << std::endl;
  }
  const auto last = mcGetLastError();
  std::cout << "launch status=" << launch_status << " last=" << last << std::endl;
  require(!fail_launch && launch_status != mcSuccess && threw, "launch failure not propagated");
  check(mcStreamSynchronize(static_cast<mcStream_t>(ctx.stream)));
  y.data.verify();
  auto default_stream = ctx;
  default_stream.stream = nullptr;
  require(plan.run_if_supported(default_stream, args, attrs), "default stream retry failed");
  check(mcStreamSynchronize(nullptr));
  for (int j = 0; j < 8; ++j) y.at(0, j) = encode(float(j));
  y.data.verify();
  std::cout << "PASS failed launch, untouched output and default stream recovery" << std::endl;
}

enum class Mode { DX, BT, BView, AT, AView, Forward, Padded, Extreme };

void exercise(const sdk::Registry &registry, Context ctx, std::size_t t, std::size_t width,
              Mode mode) {
  const bool left = mode == Mode::AT || mode == Mode::AView;
  const bool forward = mode == Mode::Forward;
  const bool right = mode == Mode::BT || mode == Mode::BView || forward;
  const auto m = left ? width : t;
  const auto n = forward ? width : 8;
  const auto k = left ? t : forward ? 8 : width;
  const int pad = mode == Mode::Padded ? 3 : 0;
  Gemm::Attrs attrs;
  attrs.allow_reduced_precision_reduction = true;
  attrs.trans_a = mode == Mode::AT;
  attrs.trans_b = mode == Mode::BT;
  if (right) attrs.alpha = -0.5f;
  if (t == 257) {
    attrs.allow_reduced_precision_reduction = false;
    attrs.allow_split_k = false;
  }
  const bool aligned = t == 262 || t == 316 || mode == Mode::BT || mode == Mode::AT ||
                       (mode == Mode::Forward && width == 2560);
  const auto offset = aligned ? 8 : 1;
  Matrix a(m, k, left, offset, pad), b(k, n, right, offset, pad), y(m, n, false, offset, pad);
  Matrix first_a(m, k, left, 8, pad), first_b(k, n, right, 8, pad), first_y(m, n, false, 8, pad);
  a.fill(17);
  b.fill(53);
  if (left) {
    // The first two positive contributions at k=0,16 share a partial sum.
    for (std::size_t p = 0; p < k; ++p) {
      a.at(0, p) = encode(p == 0 || p == 16 ? 0x1p127f : p == 1 ? -0x1p127f : 0.f);
      b.at(p, 0) = encode(1.f);
    }
  }
  // Sparse first call has an exact independent result. Both allocations
  // stay live while the plan is rebound to a second stream and address set.
  first_b.fill(71);
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t p = 0; p < k; ++p)
      first_a.at(i, p) = encode(p == i % k ? 1.f : 0.f);
  if (t == 410 || (width == 17408 && t > 120))
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t p = 0; p < k; ++p)
        a.at(i, p) = encode(p == 0 ? 1.f : 0.f);
  if (mode == Mode::Extreme) {
    a.at(0, 0) = 0x7f7f; // maximum finite BF16
    b.at(0, 0) = encode(0.5f);
    a.at(1, 0) = 0xff80;
    a.at(2, 0) = 0x7fc1;
  }
  for (auto *matrix : {&a, &b, &y, &first_a, &first_b, &first_y}) matrix->data.upload();
  const Gemm::Args first{first_a.view(ctx.device, *attrs.trans_a),
                         first_b.view(ctx.device, *attrs.trans_b), first_y.view(ctx.device)};
  const Gemm::Args rebound{a.view(ctx.device, *attrs.trans_a),
                           b.view(ctx.device, *attrs.trans_b), y.view(ctx.device)};
  if ((width == 5120 && t == 410) || (width == 17408 && t > 120)) {
    require(!registry.can_prepare<Gemm>(ctx, first, attrs), "unexpected scope expansion");
    attrs.allow_reduced_precision_reduction = false;
  }
  const bool specialized = width != 17408 && t != 410 && mode != Mode::Padded && !forward;
  require(bool(registry.can_prepare<Gemm>(ctx, first, attrs, parallel)) == specialized,
          "parallel provider scope");
  auto plan = registry.prepare<Gemm>(ctx, first, attrs, specialized ? parallel : Policy{});
  const auto expected = specialized ? parallel.provider_id :
      (t == 410 || (width == 17408 && t > 120)) ? blas.provider_id : "metax_maca.metax.linear_algebra.gemm.strided";
  require(plan.provider_id() == expected && !plan.workspace_size_in_bytes(),
          "narrow projection missed expected zero-workspace plan");
  const Tensor alias(static_cast<Bits *>(first_a.data.device.get()) + 8, {m, n}, bf16, ctx.device);
  const Tensor overlap(static_cast<Bits *>(first_b.data.device.get()) + 9, {m, n}, bf16,
                       ctx.device, {first_y.rs, first_y.cs});
  require(!plan.run_if_supported(ctx, {first.a, first.b, overlap}, attrs),
          "partial overlap accepted during rebind");
  auto changed = attrs;
  changed.alpha = 2.f;
  require(!plan.run_if_supported(ctx, first, changed), "changed alpha accepted");
  require(!registry.can_prepare<Gemm>(ctx, {first.a, first.b, alias}, attrs), "overlap accepted");
  auto strict = attrs;
  strict.allow_split_k = false;
  require(!registry.can_prepare<Gemm>(ctx, first, strict, blas), "unsupported split policy");
  strict = attrs;
  strict.full_fp32 = true;
  require(!registry.can_prepare<Gemm>(ctx, first, strict), "BF16 accepted as full FP32");
  Stream other;
  const auto original = static_cast<mcStream_t>(ctx.stream);
  plan.call(ctx, first);
  mcEvent_t ready{};
  check(mcEventCreateWithFlags(&ready, mcEventDisableTiming));
  check(mcEventRecord(ready, original));
  check(mcStreamWaitEvent(other.value, ready, 0));
  check(mcEventDestroy(ready));
  ctx.stream = other.value;
  plan.call(ctx, rebound);
  check(mcStreamSynchronize(other.value));
  check(mcStreamSynchronize(original));
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j)
      first_y.at(i, j) = encode(decode(first_b.at(i % k, j)) * attrs.alpha.value_or(1.f));
  // Small dyadic inputs keep every partial sum exact in FP32. Round only
  // once at the output, independently of the device implementation.
  for (std::size_t i = 0; i < m; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      float sum = 0;
      for (std::size_t p = 0; p < k; ++p)
        sum += decode(a.at(i, p)) * decode(b.at(p, j));
      y.at(i, j) = encode(sum * attrs.alpha.value_or(1.f));
    }
  for (auto *matrix : {&a, &b, &first_a, &first_b, &first_y}) matrix->data.verify();
  y.data.verify(mode == Mode::Extreme);
  std::cout << "PASS t=" << t << " width=" << width << " mode=" << int(mode) << std::endl;
}
} // namespace

#ifdef INFINIOPS_METAX_RETIRE_GEMM_WORKERS
#include "retirement.h"
int main(int argc, char **argv) try {
  if (argc == 2 && std::string(argv[1]) == "--retirement") return check_retirement();
#else
int main() try {
#endif
  int count = 0;
  check(mcGetDeviceCount(&count));
  std::cout << "visible=" << count << std::endl;
  require(count == 1, "isolate one MetaX device before testing");
  check(mcSetDevice(0));
  Device d(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(d.type());
  Stream stream;
  Context ctx(d);
  ctx.stream = stream.value;
  sdk::Registry registry;
  sdk::register_local_providers(registry);
  registry.freeze();
  check_failures(registry, ctx);
  check_ordered(registry, ctx);
  check_vision_down(registry, ctx, 4096, false);
  check_vision_down(registry, ctx, 4095, true);
  check_interleaved_qk<Bits>(registry, ctx);
  check_interleaved_qk<float>(registry, ctx);
  check_interleaved_qk<float, 16>(registry, ctx);
  check_vision_pv(registry, ctx);
#ifdef INFINIOPS_METAX_INTERLEAVED_DV
  check_vision_pv(registry, ctx, true);
#endif
  check_transposed_fp32(registry, ctx);
  for (auto width : {5120, 2560, 17408})
    for (bool column : {true, false})
      check_rebind(registry, ctx, width, column);
  for (auto width : {5120, 2560})
    for (bool column : {true, false})
      check_rebind(registry, ctx, width, column, true);
  for (auto t : {1, 109, 257, 262, 408, 409, 410})
    exercise(registry, ctx, t, 5120, Mode::DX);
  for (auto t : {316, 330, 360, 362, 324, 327})
    exercise(registry, ctx, t, 2560, Mode::DX);
  for (auto mode : {Mode::BT, Mode::BView, Mode::AT, Mode::AView, Mode::Forward, Mode::Padded}) {
    exercise(registry, ctx, 409, 5120, mode);
    exercise(registry, ctx, 327, 2560, mode);
  }
  // floor(2^24 / (17408 * 8)) == 120. Larger T stays on the BLAS provider.
  for (auto t : {1, 100, 119, 120, 121, 122, 123, 124, 128})
    exercise(registry, ctx, t, 17408, Mode::DX);
  for (auto mode : {Mode::BT, Mode::BView, Mode::Padded})
    exercise(registry, ctx, 119, 17408, mode);
  exercise(registry, ctx, 3, 17408, Mode::Extreme);
  exercise(registry, ctx, 3, 5120, Mode::Extreme);
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
