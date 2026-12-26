#include <infini/ops/contracts/addmm.h>
#include <acl/acl.h>
#include <aclnnop/aclnn_addmm.h>
#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace infini::ops;
using Op = contracts::Addmm;
using BF = infini::rt::BFloat16;
constexpr auto dtype = DataType::kBFloat16;
const Device device(Device::Type::kAscend, 0);
const Policy policy{"ascend.aclnn.addmm.projection.bf16"};
aclrtStream expected_stream{};
int launches = 0;

void require(bool ok, const char *reason) {
  if (!ok) throw std::runtime_error(reason);
}
void check(aclError code) {
  if (code) throw std::runtime_error("ACL status " + std::to_string(code));
}
} // namespace

// Observe calls from the installed DSO without replacing vendor computation.
extern "C" aclnnStatus aclnnAddmm(void *ws, uint64_t bytes, aclOpExecutor *exec, aclrtStream stream) {
  static auto real = reinterpret_cast<decltype(&aclnnAddmm)>(dlsym(RTLD_NEXT, "aclnnAddmm"));
  require(real && stream == expected_stream, "wrong library or stream");
  ++launches;
  return real(ws, bytes, exec, stream);
}

namespace {
std::shared_ptr<void> allocate(size_t bytes) {
  void *ptr = nullptr;
  if (bytes) check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
  return {ptr, [](void *p) { if (p) aclrtFree(p); }};
}

struct Buffer {
  std::vector<BF> host;
  std::shared_ptr<void> data;
  explicit Buffer(size_t count) : host(count + 2, BF::FromFloat(-97)), data(allocate(host.size()*2)) {}
  BF *at(size_t offset) { return static_cast<BF *>(data.get()) + offset; }
  void upload() {
    check(aclrtMemcpy(data.get(), host.size()*2, host.data(), host.size()*2, ACL_MEMCPY_HOST_TO_DEVICE));
  }
  void compare() {
    std::vector<BF> got(host.size());
    check(aclrtMemcpy(got.data(), got.size()*2, data.get(), got.size()*2, ACL_MEMCPY_DEVICE_TO_HOST));
    require(!std::memcmp(host.data(), got.data(), host.size()*2), "input, output or guard mismatch");
  }
};

void run(aclrtStream stream, aclrtStream other, aclrtStream foreign, size_t m, size_t k, size_t n,
         bool standalone, bool domain) {
  Context ctx(device);
  ctx.stream = stream;
  Buffer x(m*k), w(n*k), b(n), y(m*n);
  const auto &registry = sdk::global_registry();
  auto bind = [&](size_t p) {
    return Op::Args{{b.at(p), {n}, dtype, device}, {x.at(p), {m,k}, dtype, device},
                    {w.at(p), {k,n}, dtype, device, {1, static_cast<std::ptrdiff_t>(k)}},
                    {y.at(p), {m,n}, dtype, device}};
  };
  const auto a = bind(0);
  const Policy large{policy.provider_id + ".large"};
  const bool use_large = domain && m == 4096;
  require(bool(registry.can_prepare<Op>(ctx, a, {}, large)) == use_large,
          "unexpected domain eligibility");
  const auto &requested = use_large ? large : policy;
  auto plan = registry.prepare<Op>(ctx, a, {}, standalone ? Policy{} : requested);
  require(plan.provider_id() == requested.provider_id, "unexpected Addmm plan");
  auto bytes = plan.workspace_size_in_bytes();
  auto workspace = allocate(bytes);
  ctx.workspace = workspace.get();
  ctx.workspace_size_in_bytes = bytes;
  std::cout << plan.provider_id() << " MKN=" << m << "," << k << "," << n
            << " workspace=" << bytes << std::endl;
  int before = launches;
  const auto large_k = size_t{4304};
  const Op::Args down{{nullptr, {1152}, dtype, device}, {nullptr, {4096,large_k}, dtype, device},
                      {nullptr, {large_k,1152}, dtype, device, {1,4304}},
                      {nullptr, {4096,1152}, dtype, device}};
  require(!registry.can_prepare<Op>(ctx, down, {}, policy), "large K should use the fallback");
  const Op::Args long_dot{{nullptr, {1152}, dtype, device}, {nullptr, {4096,4096}, dtype, device},
                          {nullptr, {4096,1152}, dtype, device, {1,4096}},
                          {nullptr, {4096,1152}, dtype, device}};
  require(!registry.can_prepare<Op>(ctx, long_dot, {}, policy), "unqualified long projection");
  const Tensor row_major(w.at(0), {k,n}, dtype, device);
  const auto unsupported = [&](const Op::Args &args, Op::Attrs attrs = {}) {
    return !registry.can_prepare<Op>(ctx, args, attrs, policy);
  };
  require(unsupported({a.bias, a.input, row_major, a.out}) &&
          unsupported(a, {0,1}) && unsupported(a, {1,0}) && unsupported(a, {1,1,true}),
          "accepted non-projection parameters");
  for (auto s : {other, foreign, static_cast<aclrtStream>(nullptr)}) {
    ctx.stream = s;
    require(!plan.run_if_supported(ctx, a, {}), "accepted a different stream");
    if (s != other) require(unsupported(a), "accepted a nonlocal or null stream");
  }
  ctx.stream = stream;
  for (auto input : {&a.bias, &a.input, &a.other}) {
    auto alias = a;
    alias.out.data() = static_cast<BF *>(const_cast<void *>(input->data())) + 1;
    require(!plan.run_if_supported(ctx, alias, {}), "accepted overlapping output");
  }
  auto unaligned = a;
  unaligned.input.data() = static_cast<char *>(unaligned.input.data()) + 1;
  require(!plan.run_if_supported(ctx, unaligned, {}), "accepted byte-misaligned input");
  if (bytes) {
    ctx.workspace_size_in_bytes--;
    require(!plan.run_if_supported(ctx, a, {}), "accepted short workspace");
    ctx.workspace_size_in_bytes++;
    ctx.workspace = x.at(0);
    bool rejected = false;
    try { plan.run(ctx, a); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "accepted aliasing workspace");
    ctx.workspace = static_cast<char *>(workspace.get()) + 1;
    rejected = false;
    try { plan.run(ctx, a); } catch (const std::invalid_argument &) { rejected = true; }
    require(rejected, "accepted misaligned workspace");
    ctx.workspace = workspace.get();
  }
  require(before == launches, "a rejected binding reached ACLNN");
  for (size_t off : {0, 1}) {
    for (auto buf : {&x, &w, &b, &y})
      std::fill(buf->host.begin(), buf->host.end(), BF::FromFloat(-97));
    // Exact cancellation with increments below BF16 precision at 8192.
    for (size_t i = 0; i < m; ++i)
      for (size_t r = 0; r < k; ++r)
        x.host[off+i*k+r] = BF::FromFloat(r == 0 ? 8192 : r+1 == k ? -8192 : (1+int(i%3))/128.f);
    for (size_t j = 0; j < n; ++j) {
      b.host[off+j] = BF::FromFloat(float(int((j+off)%9)-4));
      for (size_t r = 0; r < k; ++r)
        w.host[off+j*k+r] = BF::FromFloat((j+off)%2 ? 1.f : -1.f);
    }
    for (auto buf : {&x, &w, &b, &y}) buf->upload();
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < n; ++j) {
        float sum = (k-2)*(1+i%3)/128.f * w.host[off+j*k].ToFloat();
        y.host[off+i*n+j] = BF::FromFloat(sum + b.host[off+j].ToFloat());
      }
    expected_stream = stream;
    plan.run(ctx, bind(off));
    check(aclrtSynchronizeStream(stream));
    for (auto buf : {&x, &w, &b, &y}) buf->compare();
  }
  // An exact 1 + 2^-8 dot plus a 2^-8 bias must round to 1 + 2^-7.
  // Rounding the product before adding the bias gives 1 instead.
  std::fill_n(x.host.begin(), m*k, BF::FromFloat(0));
  std::fill_n(w.host.begin(), n*k, BF::FromFloat(1));
  std::fill_n(b.host.begin(), n, BF::FromFloat(1.f/256));
  for (size_t i = 0; i < m; ++i) {
    x.host[i*k] = BF::FromFloat(1);
    x.host[i*k+1] = BF::FromFloat(1.f/256);
  }
  for (auto buf : {&x, &w, &b, &y}) buf->upload();
  std::fill_n(y.host.begin(), m*n, BF::FromFloat(1+1.f/128));
  plan.call(ctx, a);
  check(aclrtSynchronizeStream(stream));
  for (auto buf : {&x, &w, &b, &y}) buf->compare();
  // A nonfinite bias must affect its own column only.
  b.host[0] = BF::FromFloat(std::numeric_limits<float>::quiet_NaN());
  b.host[1] = BF::FromFloat(std::numeric_limits<float>::infinity());
  b.host[2] = BF::FromFloat(-std::numeric_limits<float>::infinity());
  b.upload();
  plan.run(ctx, a);
  check(aclrtSynchronizeStream(stream));
  std::vector<BF> got(y.host.size());
  check(aclrtMemcpy(got.data(), got.size()*2, y.at(0), got.size()*2, ACL_MEMCPY_DEVICE_TO_HOST));
  for (size_t i = 0; i < got.size(); ++i) {
    const float value = got[i].ToFloat();
    if (i >= m*n || i%n >= 3) require(value == y.host[i].ToFloat(), "neighbor or guard changed");
    else if (i%n == 0) require(std::isnan(value), "lost NaN bias");
    else require(std::isinf(value) && (value > 0) == (i%n == 1), "lost signed infinite bias");
  }
  for (auto buf : {&x, &w, &b}) buf->compare();
  require(launches == before+4, "wrong aclnnAddmm hit count");
}

} // namespace

int main(int argc, char **argv) try {
  check(aclInit(nullptr));
  uint32_t count = 0;
  check(aclrtGetDeviceCount(&count));
  require(count == 1, "isolate one device");
  aclrtContext owner{}, foreign{};
  aclrtStream s{}, t{}, wrong{};
  check(aclrtCreateContext(&owner, 0));
  check(aclrtCreateStream(&s));
  check(aclrtCreateStream(&t));
  check(aclrtCreateContext(&foreign, 0));
  check(aclrtCreateStream(&wrong));
  check(aclrtSetCurrentContext(owner));
  const std::string mode = argc == 2 ? argv[1] : "variant";
  const bool standalone = mode == "standalone", domain = mode == "domain";
  require(standalone || domain || mode == "variant" || mode == "coexist", "invalid test mode");
  require(sdk::global_registry().has_default(Op::key, device.type()) == (mode != "variant"),
          "unexpected default selection");
  run(s, t, wrong, 1025, 1024, 1024, standalone, domain);
  run(t, s, wrong, 4096, 1152, 1152, standalone, domain);
  run(s, t, wrong, 33, 256, 128, standalone, domain);
  check(aclrtDestroyStream(t));
  check(aclrtDestroyStream(s));
  check(aclrtSetCurrentContext(foreign));
  check(aclrtDestroyStream(wrong));
  check(aclrtDestroyContext(foreign));
  check(aclrtSetCurrentContext(owner));
  check(aclrtDestroyContext(owner));
  check(aclFinalize());
  std::cout << "PASS aclnnAddmm launches=" << launches << std::endl;
  return 0;
} catch (const std::exception &e) {
  std::cerr << "FAIL " << e.what() << std::endl;
  return 1;
}
