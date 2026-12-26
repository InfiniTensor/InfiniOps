#pragma once
#include <infini/rt/generated.h>
#include <infini/ops/contracts/multi_tensor_adamw_cast.h>
#include "device.h"
#include <cstring>

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <numeric>

namespace adam_test {
using namespace infini::ops;
using namespace cambricon_test;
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
  Buffer buffer;
  explicit Array(size_t n) : host(n + 16, T(37)), buffer(host.size() * sizeof(T)) {}
  T *at(size_t i) { return static_cast<T *>(buffer.data) + i; }
  void upload() { buffer.put(host); }
  void read() { host = buffer.get<T>(); }
  void verify(const char *label) {
    const auto result = buffer.get<T>();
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
    g.verify("gradient"); w.verify("master"); p.verify("BF16 writeback");
    m.verify("first moment"); v.verify("second moment"); t.verify("step");
  }
};

} // namespace adam_test
