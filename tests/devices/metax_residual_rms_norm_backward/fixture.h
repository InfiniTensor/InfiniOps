#pragma once
#include <infini/ops/contracts/residual_rms_norm_backward.h>
#include <infini/ops/local_providers.h>
#include "../metax_device_fixture.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>

namespace {
unsigned launches, fail_at;
bool stale;
mcStream_t last_stream;
} // namespace

// Inject a recycled context handle and a real invalid launch only in this test.
extern "C" mcError_t __real_mcCtxGetId(mcCtx_t, unsigned long long *);
extern "C" mcError_t __wrap_mcCtxGetId(mcCtx_t ctx, unsigned long long *id) {
  auto status = __real_mcCtxGetId(ctx, id);
  if (stale && status == mcSuccess) *id ^= 1;
  return status;
}

extern "C" mcError_t __real_mcLaunchKernel(const void *, dim3, dim3, void **, size_t, mcStream_t);
extern "C" mcError_t __wrap_mcLaunchKernel(const void *fn, dim3 grid, dim3 block,
                                          void **args, size_t bytes, mcStream_t stream) {
  if (++launches == fail_at) block = dim3(0);
  last_stream = stream;
  return __real_mcLaunchKernel(fn, grid, block, args, bytes, stream);
}

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::metax_fixture;
using Op = contracts::ResidualRmsNormBackward;
using Bits = std::uint16_t;
constexpr auto bf = DataType::kBFloat16;
const std::string original_id = "metax_maca.metax.normalization.residual_rms_norm_backward.rows";

const std::string id = "metax_maca.metax.normalization.residual_rms_norm_backward.paired";

float fp(Bits x) {
  std::uint32_t bits = std::uint32_t(x) << 16;
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

Bits round_bf(float x) {
  std::uint32_t bits;
  std::memcpy(&bits, &x, sizeof(bits));
  const auto low = bits & 0xffff;
  return (bits >> 16) + (low > 32768 || (low == 32768 && (bits & 65536)));
}

template<class T> struct Storage {
  std::vector<T> host;
  std::unique_ptr<void, decltype(&mcFree)> memory{nullptr, mcFree};

  explicit Storage(size_t n) : host(n + 2, T(0x5555)) {
    void *raw{};
    check(mcMalloc(&raw, bytes()));
    memory.reset(raw);
  }
  size_t bytes() const { return host.size() * sizeof(T); }
  T *ptr(size_t shift = 1) const { return static_cast<T *>(memory.get()) + shift; }
  void upload() const { check(mcMemcpy(ptr(0), host.data(), bytes(), mcMemcpyHostToDevice)); }
  std::vector<T> read() const {
    auto values = host;
    check(mcMemcpy(values.data(), ptr(0), bytes(), mcMemcpyDeviceToHost));
    return values;
  }
};

} // namespace
