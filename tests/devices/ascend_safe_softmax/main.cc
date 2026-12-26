#include "../ascend_common/device_fixture.h"
#include <infini/ops/contracts/bool_and.h>
#include <infini/ops/contracts/clamp_scalar.h>
#include <infini/ops/contracts/copy.h>
#include <infini/ops/contracts/is_inf.h>
#include <infini/ops/contracts/masked_fill_scalar.h>
#include <infini/ops/contracts/max_dim.h>
#include <infini/ops/contracts/safe_softmax.h>
#include <infini/ops/contracts/softmax.h>
#include <infini/ops/contracts/where_tensor.h>
#include <acl/acl.h>

#include <algorithm>
#include <array>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Safe = contracts::SafeSoftmax;
using Soft = contracts::Softmax;
using And = contracts::BoolAnd;
constexpr unsigned rows = 65536, width = 4096, n = rows * width, batch = 512;
constexpr auto fp = DataType::kFloat32, boolean = DataType::kBool;
enum Arm { Composite, MaxDim, Candidate, Raw, Arms };

struct Storage {
  struct Release {
    void operator()(void *p) const { rt::Free(p); }
  };
  std::unique_ptr<void, Release> data;
  explicit Storage(std::size_t bytes) {
    void *p = nullptr;
    check(rt::Malloc(&p, bytes), "allocate");
    data.reset(p);
    require(aclrtMemset(p, bytes, 0x5a, bytes) == ACL_SUCCESS, "initialize");
  }
  float *ptr() const { return static_cast<float *>(data.get()); }
};

float score(unsigned r, unsigned c, unsigned special) {
  // Rotate row types within each 16-row tile so every lane sees masked
  // and unmasked inputs. Case 2 forces every first-word test to fall back.
  const unsigned lane = r + r / 16;
  if (special == 2) {
    if (c != width - 1) return -INFINITY;
    switch (lane % 4) {
    case 0: return -INFINITY;
    case 1: return -FLT_MAX;
    case 2: return __builtin_bit_cast(float, 0xff800001U);
    default: return INFINITY;
    }
  }
  if (special) {
    switch (lane % 16) {
    case 0: return -INFINITY;
    case 1: return c == 0 ? NAN : -INFINITY;
    case 2: return c == width - 1 ? INFINITY : -INFINITY;
    case 3: return c == 255 ? -FLT_MAX : -INFINITY;
    case 4: return -FLT_MAX;
    case 5: return c == width - 1 ? -0.f : -INFINITY;
    case 6: return c == 256 ? INFINITY : 2.f;
    case 7: return c == width - 1 ? -NAN : 0.f;
    case 8: return c == 0 ? 0.f : -18.f;
    case 9: return c % 2 ? 0.f : -0.f;
    case 10: return c == 2048 ? FLT_MAX : -FLT_MAX;
    case 11: return c == 2047 ? NAN : (c ? -INFINITY : INFINITY);
    case 12:
      if (c % 3) return -INFINITY;
      break;
    case 13: return c == 63 ? __builtin_bit_cast(float, 0x7fc12345U) : -INFINITY;
    case 14: return c == 64 ? __builtin_bit_cast(float, 0xffc23456U) : 1.f;
    case 15: return c == 127 ? __builtin_bit_cast(float, 0x7f800123U) : -INFINITY;
    }
  }
  unsigned x = r * width + c + 17;
  x = (x ^ (x >> 16)) * 0x7feb352dU;
  x = (x ^ (x >> 15)) * 0x846ca68bU;
  return float(int(x >> 8) - (1 << 23)) * 0x1p-20f;
}

bool same(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

void read(void *dst, const void *src, std::size_t bytes) {
  require(aclrtMemcpy(dst, bytes, src, bytes, ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "download");
}

void verify(float *x, const std::array<float *, Arms> &out, unsigned special) {
  std::array<std::vector<float>, Arms + 1> host;
  for (auto &h : host) h.resize(batch * width);
  unsigned empty_rows = 0, nan_rows = 0, bad = 0, input_bad = 0;
  std::array<unsigned, Arms> mismatches{};
  double max_abs = 0;
  for (unsigned start = 0; start < rows; start += batch) {
    for (unsigned a = 0; a <= Arms; ++a)
      read(host[a].data(), (a < Arms ? out[a] : x) + start * width, batch * width * sizeof(float));
    for (unsigned i = 0; i < batch; ++i) {
      const auto base = i * width;
      const auto *row = host[Arms].data() + base;
      bool empty = true, invalid = false;
      double peak = -INFINITY, sum = 0, e[width];
      for (unsigned j = 0; j < width; ++j) {
        input_bad += !same(row[j], score(start + i, j, special));
        empty &= row[j] == -INFINITY;
        invalid |= std::isnan(row[j]) || row[j] == INFINITY;
        peak = std::max(peak, double(row[j]));
      }
      empty_rows += empty;
      nan_rows += invalid;
      if (!empty && !invalid)
        for (unsigned j = 0; j < width; ++j)
          sum += (e[j] = std::exp(double(row[j]) - peak));
      for (unsigned j = 0; j < width; ++j) {
        const float raw = host[Raw][base + j];
        for (auto a : {Composite, MaxDim, Candidate}) {
          const float expected = empty ? 0.f : raw;
          if (!same(host[a][base + j], expected) && !mismatches[a]++)
            std::cerr << "first mismatch arm=" << a << " row=" << start + i << " col=" << j
                      << " expected=" << expected << " actual=" << host[a][base + j] << std::endl;
        }
        if (empty || invalid) {
          bad += !std::isnan(raw);
        } else {
          const double ref = e[j] / sum, err = std::abs(raw - ref);
          max_abs = std::max(max_abs, err);
          bad += !(err <= 2e-6 + 2e-5 * ref);
        }
      }
    }
  }
  for (auto p : {x, out[Composite], out[MaxDim], out[Candidate], out[Raw]}) {
    unsigned guard[16];
    read(guard, p - 8, 32);
    read(guard + 8, p + n, 32);
    for (auto word : guard) require(word == 0x5a5a5a5a, "guard overwrite");
  }
  std::cout << "CHECK elements=" << n << " empty_rows=" << empty_rows << " nan_rows=" << nan_rows
            << " bad_input=" << input_bad << " bad_math=" << bad << " max_abs=" << max_abs
            << " guards=OK bad_bits=" << mismatches[0] << ',' << mismatches[1] << ',' << mismatches[2]
            << std::endl;
  require(!(bad || input_bad || mismatches[0] || mismatches[1] || mismatches[2]), "comparison failed");
}

// Both contexts are created on the single visible device. No operation
// is ever submitted through a stream owned by the other context.
void check_stream_context(Device device) {
  Stream stream;
  Context a(device), b(device);
  a.stream = stream.value;
  aclrtContext primary = nullptr, other = nullptr;
  require(aclrtGetCurrentContext(&primary) == ACL_SUCCESS && primary, "primary context");
  const auto &reg = sdk::global_registry();
  Tensor meta(nullptr, {rows, width}, fp, device);
  auto admits = [&](const Context &ctx) {
    return bool(reg.can_prepare<Safe>(ctx, {meta, meta}, {}));
  };
  const bool own_a = admits(a);
  require(aclrtCreateContext(&other, 0) == ACL_SUCCESS && other != primary, "secondary context");
  require(aclrtCreateStream(&b.stream) == ACL_SUCCESS, "secondary context stream");
  const bool own_b = admits(b), foreign_a = admits(a);
  require(aclrtSetCurrentContext(primary) == ACL_SUCCESS, "restore primary context");
  const bool foreign_b = admits(b);
  require(aclrtSetCurrentContext(other) == ACL_SUCCESS, "switch context");
  require(aclrtDestroyStream(b.stream) == ACL_SUCCESS, "destroy secondary stream");
  require(aclrtDestroyContext(other) == ACL_SUCCESS, "destroy secondary context");
  require(aclrtSetCurrentContext(primary) == ACL_SUCCESS, "return to primary");
  std::cout << "CONTEXT same=" << own_a << ',' << own_b << " foreign=" << foreign_a << ','
            << foreign_b << std::endl;
  require(own_a && own_b && !foreign_a && !foreign_b && admits(a), "wrong stream context admitted");
}

void exercise(Device device, unsigned special) {
  Stream first, second;
  Context c(device), other(device);
  c.stream = first.value;
  other.stream = second.value;
  const auto &reg = sdk::global_registry();
  constexpr auto bytes = n * sizeof(float);
  Storage input(bytes + 64), composite(bytes + 64), tuned(bytes + 64), candidate(bytes + 64), raw(bytes + 64);
  auto *x = input.ptr() + 8;
  std::array<float *, Arms> out{composite.ptr() + 8, tuned.ptr() + 8, candidate.ptr() + 8, raw.ptr() + 8};
  std::vector<float> data(batch * width);
  for (unsigned r = 0; r < rows; r += batch) {
    for (unsigned j = 0; j < batch * width; ++j)
      data[j] = score(r + j / width, j % width, special);
    const auto len = data.size() * sizeof(float);
    require(aclrtMemcpy(x + r * width, len, data.data(), len, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS,
            "input upload");
  }
  const Tensor::Shape shape{1, 16, width, width};
  auto flat = [&](float *p) { return Tensor(p, {rows, width}, fp, device); };
  auto full = [&](float *p) { return Tensor(p, shape, fp, device); };
  Safe::Args a{flat(x), flat(out[Candidate])};
  const Safe::Attrs attrs{special ? 1 : -1};
  auto plan = reg.prepare<Safe>(c, {flat(out[Raw]), flat(out[MaxDim])}, attrs);
  require(plan.provider_id() == std::string("ascend.ascendc.safe_softmax:") + Safe::hash, "unexpected provider");
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(), "plan traits");
  Context missing(device);
  require(!reg.can_prepare<Safe>(missing, a, attrs), "null stream");
  require(!plan.run_if_supported(other, a, attrs), "cross-stream rebind");
  require(!plan.run_if_supported(c, {flat(x + 1), a.out}, attrs), "unaligned rebind");
  require(!plan.run_if_supported(c, {a.input, a.input}, attrs), "aliased rebind");
  require(!plan.run_if_supported(c, a, {0}), "changed axis");
  auto rejects = [&](const Safe::Args &args) {
    require(!reg.can_prepare<Safe>(c, args, attrs), "unsupported geometry or layout");
  };
  rejects({full(x), full(out[Candidate])});
  rejects({flat(x), flat(x + 8)});
  rejects({a.input, flat(out[Candidate] + 1)});
  rejects({Tensor(x, {rows, width}, fp, device, {1, rows}), a.out});
  for (auto count : {0u, rows - 1, rows + 1})
    rejects({Tensor(x, {count, width}, fp, device), Tensor(out[Candidate], {count, width}, fp, device)});
  rejects({Tensor(x, {rows, width - 1}, fp, device), Tensor(out[Candidate], {rows, width - 1}, fp, device)});
  rejects({Tensor(x, {rows, width}, DataType::kBFloat16, device),
           Tensor(out[Candidate], {rows, width}, DataType::kBFloat16, device)});
  require(!reg.can_prepare<Safe>(c, a, {0}), "bad axis");
  auto secondary = reg.prepare<Safe>(other, a, attrs);
  secondary.run(other, a);
  check(rt::StreamSynchronize(second.value), "secondary stream");
  // Start with a real submission on the original pointers. Poison the
  // second plan's output before rebinding this plan to the measured inputs.
  plan.run(c, {flat(out[Raw]), flat(out[MaxDim])});
  check(rt::StreamSynchronize(first.value), "first binding");
  require(aclrtMemset(out[Candidate], bytes, 0x5a, bytes) == ACL_SUCCESS, "poison output");
  std::cout << "REJECT stream axis alias shape dtype layout rebind OK" << std::endl;

  // Historical composite: clamp + isinf, fold the two halves twelve times,
  // where into a fresh tensor, then copy to the original probabilities.
  Storage clip(bytes), bits(n), selected(bytes), zero(32);
  require(aclrtMemset(zero.ptr(), 32, 0, 32) == ACL_SUCCESS, "positive zero");
  auto sm = reg.prepare<Soft>(c, {full(x), full(out[Raw])}, {-1});
  using Clamp = contracts::ClampScalar;
  using Inf = contracts::IsInf;
  Clamp::Args clamp_all{full(x), full(clip.ptr())};
  Inf::Args isinf_all{clamp_all.out, Tensor(bits.ptr(), shape, boolean, device)};
  auto clamp = reg.prepare<Clamp>(c, clamp_all, {-INFINITY, 0.});
  auto isinf = reg.prepare<Inf>(c, isinf_all, {});
  std::vector<std::unique_ptr<Storage>> scratch;
  std::vector<And::Args> halves;
  std::vector<sdk::Plan<And>> folds;
  auto *mask = static_cast<unsigned char *>(bits.data.get());
  for (unsigned w = width; w > 1; w /= 2) {
    const Tensor::Shape half{1, 16, width, w / 2};
    const Tensor::Strides strides{rows * w, width * w, w, 1};
    scratch.emplace_back(std::make_unique<Storage>(rows * (w / 2)));
    auto *dest = static_cast<unsigned char *>(scratch.back()->data.get());
    halves.push_back({Tensor(mask, half, boolean, device, strides),
                      Tensor(mask + w / 2, half, boolean, device, strides),
                      Tensor(dest, half, boolean, device)});
    folds.emplace_back(reg.prepare<And>(c, halves.back(), {}));
    mask = dest;
  }
  using Where = contracts::WhereTensor;
  Where::Args wa{Tensor(zero.ptr(), shape, fp, device, {0, 0, 0, 0}), full(out[Composite]),
                 Tensor(mask, shape, boolean, device, {rows, width, 1, 0}), full(selected.ptr())};
  auto where = reg.prepare<Where>(c, wa, {});
  auto copy = reg.prepare<contracts::Copy>(c, {wa.out, wa.other}, {false});

  // op20 MaxDim route. Only this plan receives its large explicit workspace.
  Storage maximum(rows * 4), indices(rows * 8), clipped(rows * 4), flags(rows);
  contracts::MaxDim::Args ma{flat(x), Tensor(maximum.ptr(), {rows, 1}, fp, device),
      Tensor(indices.ptr(), {rows, 1}, DataType::kInt64, device)};
  Clamp::Args ca{ma.values, Tensor(clipped.ptr(), {rows, 1}, fp, device)};
  Inf::Args ia{ca.out, Tensor(flags.ptr(), {rows, 1}, boolean, device)};
  contracts::MaskedFillScalar::Args fa{flat(out[MaxDim]), ia.out, flat(out[MaxDim])};
  auto maximum_plan = reg.prepare<contracts::MaxDim>(c, ma, {1, true});
  auto clamp_row = reg.prepare<Clamp>(c, ca, {-INFINITY, 0.});
  auto isinf_row = reg.prepare<Inf>(c, ia, {});
  auto fill = reg.prepare<contracts::MaskedFillScalar>(c, fa, {0.});
  Storage workspace(maximum_plan.workspace_size_in_bytes());
  auto temp = c;
  temp.workspace = workspace.ptr();
  temp.workspace_size_in_bytes = maximum_plan.workspace_size_in_bytes();
  std::cout << "CASE special=" << special << " maxdim_bytes=" << temp.workspace_size_in_bytes
            << " candidate_bytes=" << plan.workspace_size_in_bytes() << " folds=" << folds.size() << std::endl;
  std::cout << "PROVIDERS " << plan.provider_id() << ' ' << sm.provider_id() << ' ' << maximum_plan.provider_id()
            << ' ' << clamp.provider_id() << ' ' << isinf.provider_id() << ' ' << folds[0].provider_id()
            << ' ' << where.provider_id() << ' ' << copy.provider_id() << ' ' << fill.provider_id() << std::endl;
  auto submit = [&](unsigned arm) {
    if (arm == Candidate) {
      plan.run(c, a);
    } else {
      sm.run(c, {full(x), full(out[arm])});
      if (arm == Composite) {
        clamp.run(c, clamp_all);
        isinf.run(c, isinf_all);
        for (unsigned j = 0; j < folds.size(); ++j) folds[j].run(c, halves[j]);
        where.run(c, wa);
        copy.run(c, {wa.out, wa.other});
      } else if (arm == MaxDim) {
        maximum_plan.run(temp, ma);
        clamp_row.run(c, ca);
        isinf_row.run(c, ia);
        fill.run(c, fa);
      }
    }
    check(rt::StreamSynchronize(first.value), "complete arm");
  };
  for (unsigned i = 0; i < 4; ++i)
    for (unsigned arm = 0; arm < Arms; ++arm) submit(arm);
  verify(x, out, special);
  using Clock = std::chrono::steady_clock;
  for (unsigned i = 0; i < 20; ++i) {
    std::array<double, Arms> us{};
    for (unsigned j = 0; j < Arms; ++j) {
      const unsigned arm = (i + (i / Arms % 2 ? Arms - j : j)) % Arms;
      const auto start = Clock::now();
      submit(arm);
      us[arm] = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    }
    std::cout << "US " << i << ' ' << us[Composite] << ' ' << us[MaxDim] << ' ' << us[Candidate]
              << ' ' << us[Raw] << std::endl;
  }
  verify(x, out, special);
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 2, "pass expected physical device");
    const auto device = select_device(0);
    uint32_t count = 0;
    int32_t id = -1;
    require(aclrtGetDeviceCount(&count) == ACL_SUCCESS && count == 1 &&
            aclrtGetPhyDevIdByUserDevId(0, &id) == ACL_SUCCESS && id == std::stoi(argv[1]), "device map");
    std::cout << "VISIBLE " << count << " logical=0 physical=" << id << std::endl;
    check_stream_context(device);
    for (unsigned i = 0; i < 3; ++i) exercise(device, i);
  } catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
  }
}
