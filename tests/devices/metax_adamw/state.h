#pragma once
#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include "../metax_device_fixture.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <numeric>

namespace adam_test {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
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
  std::unique_ptr<void, decltype(&mcFree)> ptr{nullptr, mcFree};
  explicit Array(size_t n) : host(n + 16, T(37)) {
    void *p = nullptr;
    check(mcMalloc(&p, bytes()));
    ptr.reset(p);
  }
  T *at(size_t i) { return static_cast<T *>(ptr.get()) + i; }
  size_t bytes() const { return host.size() * sizeof(T); }
  void upload() { check(mcMemcpy(at(0), host.data(), bytes(), mcMemcpyHostToDevice)); }
  void read() { check(mcMemcpy(host.data(), at(0), bytes(), mcMemcpyDeviceToHost)); }
  void verify(const char *label) {
    std::vector<T> result(host.size());
    check(mcMemcpy(result.data(), at(0), bytes(), mcMemcpyDeviceToHost));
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
      a.param.push_back(Tensor(last && alias == 2 ? g.at(i + 1) : p.at(i), {len}, DataType::kBFloat16, ctx.device));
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

inline Device isolate(int argc, char **argv) {
  int count = 0;
  char bus[64]{};
  check(mcGetDeviceCount(&count));
  require(count == 1, "isolate one device");
  check(mcDeviceGetPCIBusId(bus, sizeof(bus), 0));
  require(argc >= 2 && !std::strcmp(bus, argv[1]), "PCI mismatch");
  check(mcSetDevice(0));
  Device device(Device::Type::kMetax, 0);
  infini::rt::set_runtime_device_type(device.type());
  return device;
}
} // namespace adam_test
