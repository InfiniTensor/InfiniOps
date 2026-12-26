#include <infini/ops/contracts/gemm_accumulate.h>
#include <acl/acl.h>

#include <cmath>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using namespace infini::ops;
using G = contracts::GemmAccumulate;
using Host = std::vector<float>;

void check(int status) {
  if (status) throw std::runtime_error("ACL status " + std::to_string(status));
}

void require(bool condition, const char *message) {
  if (!condition) throw std::runtime_error(message);
}

struct Storage {
  void *ptr = nullptr;
  explicit Storage(size_t bytes) {
    check(aclrtMalloc(&ptr, bytes, ACL_MEM_MALLOC_NORMAL_ONLY));
  }
  Storage(const Storage &) = delete;
  ~Storage() { aclrtFree(ptr); }

  void upload(const Host &v) const {
    auto bytes = v.size() * sizeof(float);
    check(aclrtMemcpy(ptr, bytes, v.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE));
  }
  void compare(const Host &v) const {
    Host got(v.size());
    auto bytes = v.size() * sizeof(float);
    check(aclrtMemcpy(got.data(), bytes, ptr, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    require(!std::memcmp(got.data(), v.data(), bytes), "FP32 storage mismatch");
  }
  Tensor view(Device d, size_t rows, size_t cols, size_t offset) const {
    return Tensor(static_cast<float *>(ptr) + offset, {rows, cols}, DataType::kFloat32, d);
  }
};

template<class F> void reject(F f) {
  try {
    f();
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::runtime_error("accepted invalid binding");
}

void exercise(size_t m, size_t k, size_t n, bool transpose, float alpha, float beta) {
  Context c(Device(Device::Type::kAscend, 0));
  aclrtStream first{}, second{};
  check(aclrtCreateStream(&first));
  check(aclrtCreateStream(&second));
  c.stream = first;
  // Each lease survives until the stream drains, including packed transposes.
  std::vector<std::shared_ptr<Storage>> scratch;
  c.acquire_workspace = [&](size_t bytes) {
    auto s = std::make_shared<Storage>(bytes);
    scratch.push_back(s);
    return WorkspaceLease{std::shared_ptr<void>(s, s->ptr), bytes};
  };
  auto bind = [&](Storage &a, Storage &b, Storage &y, size_t offset) {
    return G::Args{a.view(c.device, transpose ? k : m, transpose ? m : k, offset),
                   b.view(c.device, k, n, offset), y.view(c.device, m, n, offset)};
  };
  G::Attrs attrs{alpha, beta, transpose, false};
  Storage a0((m*k+2)*4), b0((k*n+2)*4), y0((m*n+2)*4);
  Storage a1((m*k+2)*4), b1((k*n+2)*4), y1((m*n+2)*4);
  auto args = bind(a0, b0, y0, 0);
  auto plan = functional::prepare_gemm_accumulate_args(c, args, attrs);
  std::cout << plan.provider_id() << " MKN " << m << " " << k << " " << n
            << " transA " << transpose << " alpha " << alpha << " beta " << beta << std::endl;
  for (size_t offset : {0, 1}) {
    auto &a = offset ? a1 : a0;
    auto &b = offset ? b1 : b0;
    auto &y = offset ? y1 : y0;
    auto args = bind(a, b, y, offset);
    c.stream = offset ? second : first;
    Host x(m*k+2, -37), w(k*n+2, -41), old(m*n+2, -43);
    // The 2^-15 contribution and low bits of the prior must survive.
    // Exact binary fractions keep the reference independent of reduction order.
    for (size_t i = 0; i < m; ++i)
      for (size_t t = 0; t < k; ++t)
        x[offset + (transpose ? t*m+i : i*k+t)] =
            !alpha ? NAN : t == 0 ? 1.f + float(i+offset)/32768 : 1.f/32768;
    for (size_t t = 0; t < k; ++t)
      for (size_t j = 0; j < n; ++j)
        w[offset+t*n+j] = !alpha ? INFINITY : float(1+(j+t)%3);
    for (size_t i = 0; i < m*n; ++i)
      old[offset+i] = !beta ? NAN : -1.f + float(i%7)/65536;
    Host expected = old;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = 0; j < n; ++j) {
        float sum = 0;
        if (alpha)
          for (size_t t = 0; t < k; ++t)
            sum += x[offset+(transpose ? t*m+i : i*k+t)] * w[offset+t*n+j];
        auto index = offset+i*n+j;
        expected[index] = alpha*sum + (beta ? beta*old[index] : 0.f);
      }
    a.upload(x);
    b.upload(w);
    y.upload(old);
    for (auto *p : {&args.a, &args.b, &args.y}) {
      auto saved = p->data();
      p->data() = static_cast<char *>(saved) + 1;
      reject([&] { plan.call(c, args); });
      p->data() = saved;
    }
    for (auto *p : {&args.a, &args.b})
      for (int delta : {0, 1}) {
        auto bad = args;
        bad.y.data() = static_cast<float *>(p->data()) + delta;
        reject([&] { plan.call(c, bad); });
      }
    auto changed = attrs;
    changed.beta += 1;
    reject([&] { plan.run(c, args, changed); });
    plan.call(c, args);
    check(aclrtSynchronizeStream(c.stream));
    a.compare(x);
    b.compare(w);
    y.compare(expected);
    scratch.clear();
  }
  check(aclrtDestroyStream(second));
  check(aclrtDestroyStream(first));
}
} // namespace

int main() try {
  check(aclInit(nullptr));
  check(aclrtSetDevice(0));
  for (size_t rank : {8, 16}) {
    exercise(rank, 16, 4096, true, 1, 1);
    exercise(rank, 16, 2560, false, -0.5f, 1);
    exercise(rank, 64, 1024, true, 1, 1);
  }
  exercise(8, 7, 13, false, 0, 0);
  exercise(8, 7, 13, false, 0, -1);
  exercise(8, 7, 13, false, 1, 0);
  check(aclrtResetDevice(0));
  check(aclFinalize());
  std::cout << "PASS" << std::endl;
  return 0;
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  if (auto detail = aclGetRecentErrMsg()) std::cerr << detail << '\n';
  return 1;
}
