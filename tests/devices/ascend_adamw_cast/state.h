#pragma once
#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include "../ascend_common/device_fixture.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <numeric>

#include <acl/acl.h>
#include <cstring>

namespace adam_test {
using namespace infini::ops;
using namespace infini::ops::testing::ascend_fixture;
using Adam = contracts::MultiTensorAdamwCast;
using Bits = std::uint16_t;

inline Bits bf16(float x) {
  if (std::isnan(x)) return 0x7fc0;
  std::uint32_t u;
  std::memcpy(&u, &x, sizeof(u));
  return Bits((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

template<class T>
struct Array {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&aclrtFree)> ptr{nullptr, aclrtFree};
  explicit Array(size_t n) : host(n + 16, T(37)) {
    void *p = nullptr;
    require(aclrtMalloc(&p, bytes(), ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS, "allocate");
    ptr.reset(p);
  }
  T *at(size_t i) { return static_cast<T *>(ptr.get()) + i; }
  size_t bytes() const { return host.size() * sizeof(T); }
  void upload() { require(aclrtMemcpy(at(0), bytes(), host.data(), bytes(), ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS, "upload"); }
  void download(T *dst) {
    require(aclrtMemcpy(dst, bytes(), at(0), bytes(), ACL_MEMCPY_DEVICE_TO_HOST) == ACL_SUCCESS, "download");
  }
  void read() { download(host.data()); }
  void verify(const char *label) {
    std::vector<T> result(host.size());
    download(result.data());
    for (size_t j = 0; j < host.size(); ++j) {
      if (std::memcmp(&result[j], &host[j], sizeof(T))) {
        std::fprintf(stderr, "%s[%zu] expected %a got %a\n", label, j, double(host[j]), double(result[j]));
        throw std::runtime_error(label);
      }
    }
  }
};

struct State {
  const std::vector<size_t> sizes;
  const size_t n;
  Array<Bits> g, p;
  Array<float> w, m, v;
  Array<std::int64_t> t;

  explicit State(const std::vector<size_t> &lengths)
      : sizes(lengths), n(std::accumulate(sizes.begin(), sizes.end(), size_t(0))),
        g(n), p(n), w(n), m(n), v(n), t(sizes.size()) {}

  Adam::Args bind(const Context &ctx, size_t offset, int alias = 0) {
    Adam::Args a;
    size_t i = offset;
    for (size_t j = 0; j < sizes.size(); ++j) {
      const auto len = sizes[j];
      const bool last = j + 1 == sizes.size();
      a.grad.push_back(Tensor(g.at(last && alias == 3 ? offset : i), {len}, DataType::kBFloat16, ctx.device));
      a.master.push_back(Tensor(w.at(i), {1, len}, DataType::kFloat32, ctx.device));
      a.m.push_back(Tensor(m.at(i), {len}, DataType::kFloat32, ctx.device));
      a.v.push_back(Tensor(last && alias == 4 ? m.at(i) : v.at(i), {len}, DataType::kFloat32, ctx.device));
      a.step.push_back(Tensor(t.at(last && alias == 1 ? 0 : j), {}, DataType::kInt64, ctx.device));
      a.param.push_back(Tensor(last && alias == 2 ? g.at(i + (len > 1)) : p.at(i), {len}, DataType::kBFloat16, ctx.device));
      i += len;
    }
    return a;
  }

  void upload() {
    g.upload(); p.upload(); w.upload(); m.upload(); v.upload(); t.upload();
  }
  void verify() {
    g.verify("gradient"); p.verify("BF16 writeback"); w.verify("master");
    m.verify("first moment"); v.verify("second moment"); t.verify("step");
  }
};

inline void sync(const Context &ctx) {
  require(aclrtSynchronizeStream(ctx.stream) == ACL_SUCCESS, "synchronize");
}

inline Device isolate() {
  auto device = select_device(0);
  uint32_t count = 0;
  require(aclrtGetDeviceCount(&count) == ACL_SUCCESS && count == 1, "isolate one Ascend device");
  return device;
}
} // namespace adam_test
